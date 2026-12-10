"""미주갤 게시글 수집(실시간/과거 백필) + LLM 감성 분류 + S&P 500/VIX 연동 + docs/data.json 생성기.

GitHub Actions에서 주기적으로 실행되어 docs/data.json을 갱신하며,
태블릿/모바일에서 GitHub Pages URL로 접속하면 최신 차트와 표가 자동 표시됩니다.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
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
HISTORY_PATH = ROOT_DIR / "data" / "posts_history.jsonl"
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
    """디시인사이드 목록 날짜 문자열('HH:MM', 'MM.DD', 'YY.MM.DD')을 ISO 타임스탬프로 변환."""
    raw = raw_date.strip()
    if re.match(r"^\d{2}:\d{2}$", raw):
        hh, mm = map(int, raw.split(":"))
        dt = now_kst.replace(hour=hh, minute=mm, second=0, microsecond=0)
        return dt.isoformat()
    if re.match(r"^\d{2}\.\d{2}$", raw):
        mo, dd = map(int, raw.split("."))
        dt = now_kst.replace(month=mo, day=dd, hour=12, minute=0, second=0, microsecond=0)
        if dt > now_kst + timedelta(days=1):
            dt = dt.replace(year=dt.year - 1)
        return dt.isoformat()
    if re.match(r"^\d{2}\.\d{2}\.\d{2}$", raw):
        yy, mo, dd = map(int, raw.split("."))
        dt = datetime(2000 + yy, mo, dd, 12, 0, tzinfo=KST)
        return dt.isoformat()
    return now_kst.isoformat()


def fetch_gallery_pages(pages: int = 3, recommend_only: bool = False, delay_sec: float = 1.5) -> list[dict[str, Any]]:
    """미주갤 목록 페이지를 순회해 게시글 메타데이터를 수집합니다."""
    posts: list[dict[str, Any]] = []
    now_kst = datetime.now(KST)
    session = requests.Session()
    session.headers.update(HEADERS)

    for page in range(1, pages + 1):
        params: dict[str, Any] = {"id": GALLERY_ID, "page": page}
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
                continue  # 공지·설문·광고 제외

            title = title_el.get_text(strip=True)
            raw_dt = date_el.get("title") if date_el and date_el.get("title") else (date_el.get_text(strip=True) if date_el else "")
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
        time.sleep(delay_sec)

    return posts


def fallback_rule_classify(post: dict[str, Any]) -> dict[str, Any]:
    """GEMINI_API_KEY가 없거나 API 실패 시 동작하는 경량 규칙 기반 분류기."""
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
    """Gemini REST API로 게시글 배치를 한 번에 감성 분류합니다."""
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


def load_history() -> dict[str, dict[str, Any]]:
    """기존 누적 게시글 JSONL 파일을 로드합니다."""
    records: dict[str, dict[str, Any]] = {}
    if HISTORY_PATH.exists():
        for line in HISTORY_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            records[str(item["post_id"])] = item
    return records


def save_history(records: dict[str, dict[str, Any]]) -> None:
    """누적 게시글 JSONL 파일을 시간순으로 저장합니다."""
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records.values(), key=lambda x: x["timestamp"])
    with HISTORY_PATH.open("w", encoding="utf-8") as f:
        for row in ordered:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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
    """누적 게시글과 S&P 500(SPY)·VIX 데이터를 결합해 docs/data.json 페이로드를 생성합니다."""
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

    # 비추 데이터가 없는 목록 수집 환경에서는 4개 지표 가중치 재정규화 (0.40 / 0.25 / 0.175 / 0.175)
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
    parser.add_argument("--pages", type=int, default=3, help="수집할 목록 페이지 수")
    parser.add_argument("--recommend-only", action="store_true", help="개념글만 수집")
    parser.add_argument("--dry-run", action="store_true", help="네트워크 없이 구문·로직만 점검")
    args = parser.parse_args()

    if args.dry_run:
        sample = {"post_id": "1", "title": "이야 빅테크 세일 감사 ㅋㅋ 한강물 체크", "upvotes": 5, "comments": 3}
        print("DRY RUN OK:", fallback_rule_classify(sample))
        return

    history = load_history()
    fetched = fetch_gallery_pages(pages=args.pages, recommend_only=args.recommend_only)
    new_posts = [p for p in fetched if str(p["post_id"]) not in history]
    print(f"수집: {len(fetched)}건 / 신규: {len(new_posts)}건 / 기존 누적: {len(history)}건")

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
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

    if not history:
        print("누적 게시글이 없어 종료합니다.")
        return

    save_history(history)
    payload = build_dashboard_json(history)
    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"docs/data.json 갱신 완료 ({len(payload['series'])}일, 총 {payload['total_posts']}건)")


if __name__ == "__main__":
    main()
