# 미주갤 공포·탐욕 지수 (S&P 500 기준) — GitHub Pages 무료 자동 배포

태블릿(아이패드·갤럭시 탭)이나 스마트폰 브라우저에서 주소만 열어 24시간 자동 갱신되는 대시보드를 볼 수 있는 구성입니다.

## 5분 설치 순서 (무료)

1. **GitHub 저장소 생성**: GitHub에서 새 저장소(Public 권장, 무료 Pages 지원)를 만들고 이 압축 파일의 모든 파일(`.github/`, `scripts/`, `docs/`, `requirements.txt`)을 업로드합니다.
2. **Gemini API 키 등록 (선택이지만 권장)**:
   - 저장소의 `Settings` → `Secrets and variables` → `Actions` → `New repository secret`
   - 이름: `GEMINI_API_KEY`, 값: 발급받은 Gemini API 키 입력
   - (키를 등록하지 않으면 내장된 규칙 기반 분류기로 자동 동작합니다.)
3. **GitHub Pages 켜기**:
   - `Settings` → `Pages` → Source: `Deploy from a branch`
   - Branch: `main`, 폴더: `/docs` 선택 후 저장
   - 1~2분 뒤 표시되는 `https://<내아이디>.github.io/<저장소명>/` 주소를 태블릿 즐겨찾기에 추가하세요.
4. **첫 실행 및 과거 글 백필(Backfill)**:
   - 저장소 상단 `Actions` 탭 → `Update Mijugael Fear Index` → `Run workflow` 클릭
   - `backfill_pages`에 `20`~`50`, `recommend_only`에 `true`(개념글 위주 빠른 수집)를 입력해 실행하면 과거 게시글을 한 번에 가져와 초기 히스토리를 채울 수 있습니다.
   - 이후에는 30분마다 자동으로 새 글과 S&P 500(SPY)·VIX를 수집해 태블릿 대시보드가 갱신됩니다.
