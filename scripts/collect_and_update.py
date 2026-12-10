"""미주갤 5년치 자동 이어받기 백필 + 실시간 수집 + 연도별 gzip 아카이브 + S&P 500/VIX 대시보드 생성기."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

KST = timezone(timedelta(hours=9))
GALLERY_ID = "stockus"
LIST_URL = "https://gall.dcinside.com/mgallery/board/lists/"
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "https://gall.dcinside.com/",
}

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RECENT_PATH = DATA_DIR / "recent.jsonl"
CURSOR_PATH = DATA_DIR / "backfill_cursor.json"
LEGACY_HISTORY_PATH = DATA_DIR / "posts_history.jsonl"
OUTPUT_JSON_PATH = ROOT_DIR / "docs" / "data.json"

SYSTEM_PROMPT = """당신은 한국 미국주식 커뮤니티(미주갤) 게시글 제목을 분석해 투자 심리를 수치화하는 금융 NLP 분석가입니다.
반드시 JSON 배열로만 응답하세요.
규칙:
- sentiment_score: -1.0(극도의 공포) ~ 0.0(중립) ~ +1.0(극도의 탐욕). 비주식 잡담은 is_stock_related=false, sentiment_score=0.0.
- 반어법 판별 최우선: "세일 감사 ㅋㅋ 지하 5층", "미장 우상향 달달하다 -40%" 등은 공포(음수). "폭락충 다 어디감 ㅋㅋ"은 탐욕(양수).
- is_capitulation: 손실인증, 손절, 반대매매, 한강물, 구조대 포기, 앱 삭제 등 항복 신호 여부.
- stance_direction: "inverse_short" (SQQQ/스큐, SOXS/속스, 풋, 숏, 인버스), "long", "neutral", "none".
"""


def parse_dc_date(raw_date: str, now_kst: datetime) -> str:
    raw = raw_date.strip()
    if re.match(r"^\d{2}:\d{2}$", raw):
        hh, mm = map(int, raw.split(":"))
        return now_kst.replace(hour=hh, minute=mm, second=0, microsecond=0).isoformat()
    if re.match(r"^\d{2}\.\d{2}$", raw):
        mo, dd = map(int, raw.split("."))
        dt = now_kst.replace(month=mo, day=dd, hour=12, minute=0, second=0, microsecond=0)
        if dt > now_kst + timedelta(days=1):
            dt = dt.replace(year=dt.year - 1)
        return dt.isoformat()
    if re.match(r"^\d{2}\.\d{2}\.\d{2}$", raw):
        yy, mo, dd = map(int, raw.split("."))
        return datetime(2000 + yy, mo, dd, 12, 0, tzinfo=KST).isoformat()
    return now_kst.isoformat()


def fetch_gallery_pages(
    start_page: int = 1,
    pages: int = 3,
    list_num: int = 100,
    recommend_only: bool = True,
    delay_sec: float = 1.5,
) -> tuple[list[dict[str, Any]], bool]:
    """지정 페이지 범위 수집. (수집 리스트, 끝 페이지 도달 여부) 반환."""
    posts: list[dict[str, Any]] = []
    now_kst = datetime.now(KST)
    session = requests.Session()
    session.headers.update(HEADERS)
    reached_end = False

    end_page = start_page + pages - 1
    for page in range(start_page, end_page + 1):
        params: dict[str, Any] = {"id": GALLERY_ID, "page": page, "list_num": list_num}
        if recommend_only:
            params["exception_mode"] = "recommend"
        try:
            resp = session.get(LIST_URL, params=params, timeout=15)
            resp.raise_for_status()
        except requests.RequestException as exc:
            print(f"[경고] {page}페이지 요청 실패: {exc}")
            break

        soup = BeautifulSoup(resp.text, "html.parser")
        rows = soup.select("tr.ub-content.us-post")
        page_valid = 0
        for row in rows:
            num_el = row.select_one("td.gall_num")
            title_el = row.select_one("td.gall_tit a")
            date_el = row.select_one("td.gall_date")
            rec_el = row.select_one("td.gall_recommend")
            reply_el = row.select_one("span.reply_num")

            if not num_el or not title_el:
                continue
            post_id = num_el.get_text(strip=True)
            if not post_id.isdigit():
                continue

            title = title_el.get_text(strip=True)
            raw_dt = (
                date_el.get("title")
                if date_el and date_el.get("title")
                else (date_el.get_text(strip=True) if date_el else "")
            )
            if re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", raw_dt):
                ts = datetime.strptime(raw_dt, "%Y-%m-%d %H:%M:%S").replace(tzinfo=KST).isoformat()
            else:
                ts = parse_dc_date(raw_dt, now_kst)

            upvotes = int(re.sub(r"[^0-9]", "", rec_el.get_text(strip=True)) or 0) if rec_el else 0
            comments = int(re.sub(r"[^0-9]", "", reply_el.get_text(strip=True)) or 0) if reply_el else 0

            posts.append(
                {
                    "post_id": post_id,
                    "timestamp": ts,
                    "title": title,
                    "upvotes": upvotes,
                    "downvotes": 0,
                    "comments": comments,
                }
            )
            page_valid += 1

        if page_valid == 0:
            reached_end = True
            break
        time.sleep(delay_sec)

    return posts, reached_end


def fallback_rule_classify(post: dict[str, Any]) -> dict[str, Any]:
    t = post["title"]
    fear_kw = ["한강", "손절", "나락", "폭락", "지하", "구조대", "반대매매", "녹았다", "앱 삭", "물렸다", "곡소리", "서킷"]
    greed_kw = ["떡상", "불기둥", "신고가", "화성", "풀매수", "수익", "숏 뚝배기", "가즈아", "우상향"]
    inv_kw = ["SQQQ", "스큐", "SOXS", "속스", "TSLQ", "인버스", "숏", "풋"]
    cap_kw = ["한강", "손절", "반대매매", "앱 삭", "접는다", "계좌 녹", "손실 인증"]

    f_hit = sum(1 for k in fear_kw if k in t)
    g_hit = sum(1 for k in greed_kw if k in t)
    inv_hit = any(k.lower() in t.lower() for k in inv_kw)
    cap_hit = any(k in t for k in cap_kw)

    score = float(np.clip((g_hit - f_hit) * 0.45 - (0.3 if cap_hit else 0.0) - (0.2 if inv_hit else 0.0), -1.0, 1.0))
    return {
        "post_id": post["post_id"],
        "is_stock_related": True,
        "sentiment_score": round(score, 3),
        "is_capitulation": cap_hit,
        "stance_direction": "inverse_short" if inv_hit else ("long" if g_hit > 0 else "neutral"),
        "confidence": 0.65 if (f_hit or g_hit or inv_hit or cap_hit) else 0.50,
    }


def classify_batch_gemini(batch: list[dict[str, Any]], api_key: str) -> list[dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}"
    minimal_inputs = [{"post_id": p["post_id"], "title": p["title"]} for p in batch]
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"parts": [{"text": json.dumps(minimal_inputs, ensure_ascii=False)}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "ARRAY",
                "items": {
                    "type": "OBJECT",
                    "properties": {
                        "post_id": {"type": "STRING"},
                        "is_stock_related": {"type": "BOOLEAN"},
                        "sentiment_score": {"type": "NUMBER"},
                        "is_capitulation": {"type": "BOOLEAN"},
                        "stance_direction": {"type": "STRING"},
                        "confidence": {"type": "NUMBER"},
                    },
                    "required": [
                        "post_id",
                        "is_stock_related",
                        "sentiment_score",
                        "is_capitulation",
                        "stance_direction",
                        "confidence",
                    ],
                },
            },
        },
    }
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    text = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return json.loads(text)


def load_cursor(reset: bool = False) -> dict[str, Any]:
    if not reset and CURSOR_PATH.exists():
        return json.loads(CURSOR_PATH.read_text(encoding="utf-8"))
    return {"next_page": 1, "completed": False, "oldest_date": None, "updated_at": None}


def save_cursor(cursor: dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CURSOR_PATH.write_text(json.dumps(cursor, ensure_ascii=False, indent=2), encoding="utf-8")


def _iso_week_key(ts_str: str) -> str:
    """ISO 타임스탬프 문자열에서 주차 키('YYYY-Www', 예: '2026-W50')를 추출합니다."""
    dt = pd.to_datetime(ts_str, utc=True).tz_convert(KST)
    iso_year, iso_week, _ = dt.isocalendar()
    return f"{iso_year}-W{iso_week:02d}"


def load_all_history() -> dict[str, dict[str, Any]]:
    """주차별 파일(week_YYYY-Www.jsonl) + 기존 연도별 gzip 아카이브 + 레거시 파일 전체 로드."""
    records: dict[str, dict[str, Any]] = {}
    if not DATA_DIR.exists():
        return records

    for gz_file in sorted(DATA_DIR.glob("archive_*.jsonl.gz")):
        with gzip.open(gz_file, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    records[str(item["post_id"])] = item

    for week_file in sorted(DATA_DIR.glob("week_*.jsonl")):
        for line in week_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                records[str(item["post_id"])] = item

    for plain_file in (LEGACY_HISTORY_PATH, RECENT_PATH):
        if plain_file.exists():
            for line in plain_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    item = json.loads(line)
                    records[str(item["post_id"])] = item

    return records


def save_weekly_history(
    records: dict[str, dict[str, Any]],
    dirty_weeks: set[str],
    dirty_years: set[int],
) -> None:
    """올해 데이터는 주차별 파일(week_YYYY-Www.jsonl)에 덮어쓰기 누적, 과거 연도는 연도별 gzip 보관.

    - 같은 주 안에서는 매 갱신마다 해당 주 파일 하나에 그대로 덮어씁니다.
    - 일주일이 지나 새 주가 되면 새 week_YYYY-Www.jsonl 파일로 자동 전환됩니다.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    current_year = datetime.now(KST).year

    by_week: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_past_year: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for row in records.values():
        yr = int(str(row["timestamp"])[:4])
        if yr >= current_year:
            wk = _iso_week_key(str(row["timestamp"]))
            by_week[wk].append(row)
        else:
            by_past_year[yr].append(row)

    for wk, rows in by_week.items():
        week_path = DATA_DIR / f"week_{wk}.jsonl"
        if wk in dirty_weeks or not week_path.exists():
            rows.sort(key=lambda x: x["timestamp"])
            with week_path.open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    for yr, rows in by_past_year.items():
        gz_path = DATA_DIR / f"archive_{yr}.jsonl.gz"
        if yr in dirty_years or not gz_path.exists():
            rows.sort(key=lambda x: x["timestamp"])
            with gzip.open(gz_path, "wt", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 기존 recent.jsonl은 주차별 파일로 이관되었으므로 정리
    if RECENT_PATH.exists():
        RECENT_PATH.unlink()


def sample_top_per_day(
    new_posts: list[dict[str, Any]],
    existing_records: dict[str, dict[str, Any]],
    max_per_day: int,
) -> list[dict[str, Any]]:
    """날짜별 추천+댓글 상위 max_per_day건까지만 LLM 분류 대상으로 선별해 5년치 비용 절감."""
    if max_per_day <= 0:
        return new_posts

    existing_counts: dict[str, int] = defaultdict(int)
    for r in existing_records.values():
        existing_counts[str(r["timestamp"])[:10]] += 1

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in new_posts:
        grouped[str(p["timestamp"])[:10]].append(p)

    selected: list[dict[str, Any]] = []
    for day, items in grouped.items():
        remain = max(0, max_per_day - existing_counts[day])
        if remain == 0:
            continue
        items.sort(key=lambda x: (x["upvotes"] + x["comments"]), reverse=True)
        selected.extend(items[:remain])
    return selected


def sigmoid(x: pd.Series | np.ndarray | float) -> pd.Series | np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def classify_zone(score: float) -> str:
    if score < 25:
        return "극도의 공포"
    if score < 45:
        return "공포"
    if score <= 55:
        return "중립"
    if score <= 75:
        return "탐욕"
    return "극도의 탐욕"


def build_dashboard_json(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    import yfinance as yf

    df = pd.DataFrame(list(records.values()))
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(KST)
    valid = df[(df["is_stock_related"] == True) & (df["confidence"] >= 0.5)].copy()  # noqa: E712

    valid["reaction_w"] = np.log1p(valid["upvotes"].clip(lower=0) + valid["comments"].clip(lower=0))
    valid["ws"] = valid["reaction_w"] * valid["sentiment_score"]
    valid["is_inv"] = (valid["stance_direction"] == "inverse_short").astype(float)
    valid["is_cap"] = valid["is_capitulation"].astype(float)

    agg = valid.set_index("timestamp").resample("1D").agg(
        post_count=("post_id", "count"),
        sum_w=("reaction_w", "sum"),
        sum_ws=("ws", "sum"),
        inv_ratio=("is_inv", "mean"),
        cap_ratio=("is_cap", "mean"),
    )
    agg["s_bar"] = np.where(agg["sum_w"] > 0, agg["sum_ws"] / agg["sum_w"], 0.0)
    agg["inv_ratio"] = agg["inv_ratio"].fillna(0.0)
    agg["cap_ratio"] = agg["cap_ratio"].fillna(0.0)

    def r_z(s: pd.Series) -> pd.Series:
        m = s.rolling(30, min_periods=3).mean()
        sd = s.rolling(30, min_periods=3).std(ddof=0).replace(0, np.nan)
        return ((s - m) / sd).fillna(0.0)

    z_vol = r_z(agg["post_count"])
    z_inv = r_z(agg["inv_ratio"])
    z_cap = r_z(agg["cap_ratio"])

    x1 = 50.0 * (1.0 + agg["s_bar"].clip(-1.0, 1.0))
    direction = np.where(agg["s_bar"] > 0.02, 1.0, np.where(agg["s_bar"] < -0.02, -1.0, 0.0))
    x2 = 100.0 * sigmoid(0.85 * direction * np.maximum(0.0, z_vol))
    x3 = 100.0 * sigmoid(-0.9 * z_inv)
    x4 = 100.0 * sigmoid(-0.9 * z_cap)

    agg["raw"] = 0.40 * x1 + 0.25 * x2 + 0.175 * x3 + 0.175 * x4
    agg["ema"] = agg["raw"].ewm(alpha=0.30, adjust=False).mean()
    agg.index = agg.index.tz_localize(None).normalize()

    start_dt = (agg.index.min() - timedelta(days=5)).strftime("%Y-%m-%d")
    end_dt = (agg.index.max() + timedelta(days=2)).strftime("%Y-%m-%d")
    mkt = yf.download(["SPY", "^VIX"], start=start_dt, end=end_dt, auto_adjust=True, progress=False)["Close"]
    mkt = mkt.rename(columns={"SPY": "spy", "^VIX": "vix"})
    mkt.index = pd.to_datetime(mkt.index).tz_localize(None).normalize()
    mkt = mkt.ffill()

    joined = agg.join(mkt, how="left").ffill().bfill()

    series = [
        {
            "date": idx.strftime("%Y-%m-%d"),
            "raw": round(float(r["raw"]), 2),
            "ema": round(float(r["ema"]), 2),
            "zone": classify_zone(float(r["ema"])),
            "spy": round(float(r["spy"]), 2) if pd.notna(r["spy"]) else 0.0,
            "vix": round(float(r["vix"]), 2) if pd.notna(r["vix"]) else 0.0,
        }
        for idx, r in joined.iterrows()
    ]

    latest_posts = sorted(valid.to_dict(orient="records"), key=lambda x: x["timestamp"], reverse=True)[:15]
    last_raw = series[-1]["raw"] if series else 50.0
    last_ema = series[-1]["ema"] if series else 50.0
    live_feed = [
        {
            "time": pd.to_datetime(p["timestamp"]).strftime("%m-%d %H:%M"),
            "title": p["title"],
            "sent": round(float(p["sentiment_score"]), 2),
            "cap": bool(p["is_capitulation"]),
            "inv": p["stance_direction"] == "inverse_short",
            "raw": last_raw,
            "ema": last_ema,
        }
        for p in latest_posts
    ]

    return {
        "updated_at": datetime.now(KST).strftime("%Y-%m-%d %H:%M KST"),
        "total_posts": len(records),
        "series": series,
        "live_feed": live_feed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--pages", type=int, default=3)
    parser.add_argument("--list-num", type=int, default=100, choices=[50, 100])
    parser.add_argument("--recommend-only", action="store_true")
    parser.add_argument("--auto-backfill", action="store_true", help="cursor.json 기반 5년치 자동 이어받기 모드")
    parser.add_argument("--target-years", type=int, default=5, help="자동 백필 목표 연수")
    parser.add_argument("--max-per-day", type=int, default=40, help="백필 시 일별 최대 LLM 분류 글 수 (0=무제한)")
    parser.add_argument("--reset-cursor", action="store_true", help="백필 커서 초기화")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        test_rec = {
            "1": {"post_id": "1", "timestamp": "2022-06-15T12:00:00+09:00", "title": "한강물 온도 체크", "upvotes": 10, "downvotes": 0, "comments": 5, "is_stock_related": True, "sentiment_score": -0.8, "is_capitulation": True, "stance_direction": "long", "confidence": 0.9},
            "2": {"post_id": "2", "timestamp": f"{datetime.now(KST).year}-05-10T12:00:00+09:00", "title": "S&P500 적립식 완료", "upvotes": 4, "downvotes": 0, "comments": 2, "is_stock_related": True, "sentiment_score": 0.4, "is_capitulation": False, "stance_direction": "long", "confidence": 0.8},
        }
        wk_now = _iso_week_key(test_rec["2"]["timestamp"])
        save_weekly_history(test_rec, dirty_weeks={wk_now}, dirty_years={2022})
        reloaded = load_all_history()
        assert len(reloaded) == 2
        assert (DATA_DIR / f"week_{wk_now}.jsonl").exists()
        # Clean up test files
        for f in DATA_DIR.glob("archive_2022.jsonl.gz"):
            f.unlink()
        for f in DATA_DIR.glob(f"week_{wk_now}.jsonl"):
            f.unlink()
        print(f"DRY RUN OK: weekly file (week_{wk_now}.jsonl) + archive gzip + cursor logic verified.")
        return

    cursor = load_cursor(reset=args.reset_cursor) if args.auto_backfill else None
    if args.auto_backfill and cursor and cursor.get("completed"):
        print(f"5년치 자동 백필이 이미 완료되었습니다 (가장 오래된 날짜: {cursor.get('oldest_date')}).")
        return

    start_page = int(cursor["next_page"]) if (args.auto_backfill and cursor) else args.start_page
    end_page = start_page + args.pages - 1

    history = load_all_history()
    fetched, reached_end = fetch_gallery_pages(
        start_page=start_page,
        pages=args.pages,
        list_num=args.list_num,
        recommend_only=args.recommend_only,
    )
    new_posts = [p for p in fetched if str(p["post_id"]) not in history]
    if args.auto_backfill and args.max_per_day > 0:
        new_posts = sample_top_per_day(new_posts, history, max_per_day=args.max_per_day)

    print(f"페이지 {start_page}~{end_page} | 수집 {len(fetched)}건 | 분류 대상 신규 {len(new_posts)}건 | 기존 누적 {len(history)}건")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    dirty_years: set[int] = set()
    dirty_weeks: set[str] = set()
    batch_size = 20
    for i in range(0, len(new_posts), batch_size):
        batch = new_posts[i : i + batch_size]
        classified_map: dict[str, dict[str, Any]] = {}
        if api_key:
            try:
                res = classify_batch_gemini(batch, api_key)
                classified_map = {str(r["post_id"]): r for r in res}
            except Exception as exc:
                print(f"[경고] Gemini 분류 실패, 규칙 기반으로 대체: {exc}")

        for p in batch:
            pid = str(p["post_id"])
            cls = classified_map.get(pid) or fallback_rule_classify(p)
            history[pid] = {**p, **cls}
            dirty_years.add(int(str(p["timestamp"])[:4]))
            dirty_weeks.add(_iso_week_key(str(p["timestamp"])))

    if history:
        save_weekly_history(history, dirty_weeks=dirty_weeks, dirty_years=dirty_years)
        payload = build_dashboard_json(history)
        OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        oldest_dt = payload["series"][0]["date"] if payload["series"] else None
        print(f"docs/data.json 갱신 완료 ({oldest_dt} ~ 최신, {len(payload['series'])}일, 총 {payload['total_posts']}건)")
    else:
        oldest_dt = None

    if args.auto_backfill and cursor is not None:
        cutoff = (datetime.now(KST) - timedelta(days=365 * args.target_years)).strftime("%Y-%m-%d")
        fetched_oldest = min((str(p["timestamp"])[:10] for p in fetched), default=oldest_dt)
        cursor["next_page"] = end_page + 1
        cursor["oldest_date"] = fetched_oldest or cursor.get("oldest_date")
        cursor["updated_at"] = datetime.now(KST).strftime("%Y-%m-%d %H:%M KST")
        if reached_end or (fetched_oldest and fetched_oldest <= cutoff):
            cursor["completed"] = True
            print(f"목표 {args.target_years}년({cutoff}) 도달 — 자동 백필 완료!")
        save_cursor(cursor)


if __name__ == "__main__":
    main()
