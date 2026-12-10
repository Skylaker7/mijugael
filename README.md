# 미주갤 공포·탐욕 지수 (S&P 500 듀얼축 · 5년치 자동 백필)

태블릿·스마트폰 브라우저에서 주소만 열어 24시간 자동 갱신되는 S&P 500 기준 공포·탐욕 지수 대시보드입니다.
**자동 이어받기 백필(`backfill_cursor.json`) + 연도별 gzip 압축 아카이브 + 일별 상위 40건 표본 필터**로 IP 차단이나 GitHub 용량 초과 없이 5년치 데이터를 자동으로 축적합니다.

## 5분 설치 순서 (무료)

1. **GitHub 저장소 생성**: 새 저장소를 만들고 압축을 푼 모든 파일(`.github/`, `scripts/`, `docs/`, `requirements.txt`)을 업로드합니다.
2. **Gemini API 키 등록 (권장)**: `Settings` → `Secrets and variables` → `Actions` → `New repository secret`에 `GEMINI_API_KEY` 등록 (미등록 시 내장 규칙 기반 분류기로 자동 동작).
3. **GitHub Pages 켜기**: `Settings` → `Pages` → Source: `Deploy from a branch`, Branch: `main`, 폴더: `/docs` 선택 후 저장.

## 5년치 자동 백필 동작 방식 (손댈 필요 없음)

- **`Auto Backfill 5-Year History` 워크플로**: 매시간 자동으로 개념글 35페이지(`list_num=100`, 3,500건)씩 과거로 거슬러 올라가며 `data/backfill_cursor.json`에 다음 페이지 번호를 기록합니다.
- **비용·용량 자동 최적화**: 날짜별 추천+댓글 상위 40건만 LLM 분류하고, 과거 연도는 `data/archive_2022.jsonl.gz` 등 연도별 gzip 파일로 압축 고정합니다.
- **자동 종료**: 5년 전 날짜에 도달하면 `completed: true`로 전환되어 추가 API 호출 없이 즉시 종료되며, 이후에는 `Live Update Mijugael Fear Index`가 30분마다 최신 글만 갱신합니다.
