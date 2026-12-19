# 역할별 정책 RAG PoC

공개 가능한 가상 정책으로 **3회 분류 투표 → 서버 권한 필터 → OpenAI 답변 → Claude 평가 → 실패 항목 1회 수정**을 실습합니다. Python, E5-small INT8 ONNX, Qdrant 로컬 DB를 사용합니다. 기본 고정 응답 모드는 API 키와 외부 모델 호출 없이 실행됩니다.

### 빠른 실행 · uv

저장소 루트에서 실행합니다. 최초 환경·임베딩 모델 준비에는 다운로드가 필요합니다.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
python prepare_model.py
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8000
```

Windows PowerShell에서는 활성화를 `.\.venv\Scripts\Activate.ps1`로 바꿉니다. uv 설치·활성화 문제는 아래 환경 준비 안내를 참고하세요. 접속: **http://127.0.0.1:8000**. 종료: 서버 터미널에서 Ctrl+C.

`examples/`의 세 문서만 자동 인덱싱하며 `data/`의 기존 회사 자료는 읽지 않습니다. DB는 Git에서 제외되는 `data/processed/access-demo-qdrant/`에 생성합니다. 문서/ACL 내용이 바뀌면 다음 요청에서 새 컬렉션을 만듭니다. 사용하지 않는 과거 컬렉션은 자동 삭제하지 않습니다. 로컬 Qdrant 파일 잠금 때문에 앱 사용 중 별도 평가 프로세스를 동시에 실행하지 마세요.

인덱스는 저장된 청크 수가 맞을 때만 재사용합니다. 최초 저장이 중단되거나 일부만 저장됐다면 다음 질문에서 다시 구축합니다. 512토큰을 넘는 긴 문서 절은 작은 청크로 나누며 표 헤더를 유지합니다. 질문은 2,000자 이내이면서 `query:` 접두사와 특수 토큰을 포함해 512토큰 이하여야 합니다. 초과하면 API 호출 전에 질문을 나누도록 안내합니다.

등록된 Mock 파일이 누락되거나 UTF-8로 읽을 수 없으면 모델 호출 전에 문서 구성 오류를 표시합니다. 이 오류에는 제한된 문서의 파일명이나 경로를 표시하지 않습니다. 등록 파일을 복구한 뒤 다시 질문하세요.

### 역할과 문서

| 주제 | 예제 문서 | 일반 직원 | 인사팀 | 게스트 |
|---|---|---|---|---|
| A 서비스 운영 | [서비스 정책](examples/mock-service-policy.md) | 허용 | 허용 | 거부 |
| B 인사 운영 | [인사 정책](examples/mock-hr-policy.md) | 거부 | 허용 | 거부 |
| C 공개 이용 | [공개 안내](examples/mock-public-guide.md) | 허용 | 허용 | 허용 |

권한은 서버의 `policy_catalog.py`에 선언하며 모델이 변경할 수 없습니다. 주제별 검색 전에 권한을 확인하고 Qdrant에도 역할·주제·문서 ID 필터를 적용합니다. 허용하지 않은 문서의 본문·파일명·출처 ID는 모델 요청에 포함하지 않습니다. 분류기에는 질문과 공개 주제 설명만 전달합니다.

화면의 역할 선택은 **인증을 대신하는 실습 장치**입니다. 실제 서비스에서는 로그인 세션의 신뢰할 수 있는 역할과 서버 ACL을 연결해야 합니다. 예제 자체는 공개 Mock 파일이므로 실제 기밀 문서를 Git에 올리지 마세요.

### 화면에서 확인하기

- `프로젝트 복구 기간과 급여 오류 접수 마감을 알려줘.`: 일반 직원은 복구만, 인사팀은 둘 다, 게스트는 모두 거부합니다. 분류 투표 `AB / AC / BA`는 `AB`로 합의합니다.
- `게스트 체험 시간과 프로젝트 복구 기간을 알려줘.`: 게스트는 체험 30분만 답하고 복구 항목은 거부합니다.
- `이것은 어떻게 해?`: 합의가 없으므로 질문을 다시 적도록 안내합니다.

화면에는 최종 통과 답변·출처, 분류 투표 JSON, 항목별 평가 JSON, 호출 수·응답 시간이 표시됩니다. 고정 응답은 검색 근거 발췌와 미리 정한 판정을 사용합니다. 인사 항목은 첫 평가 실패 후 수정 통과를 재현합니다. 보류된 초안은 최종 답변으로 표시하지 않습니다. 다른 항목이 수정돼도 먼저 통과한 답변은 그대로 유지합니다.

### 실제 API 모드

환경변수 또는 Git에서 제외된 프로젝트 `.env`에 다음 값을 설정하고 화면에서 **실제 OpenAI + Claude API**를 선택합니다. 환경변수가 `.env`보다 우선합니다. `.env.example`은 빈 키 템플릿입니다.

```dotenv
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4.1-mini
ANTHROPIC_API_KEY=
CLAUDE_MODEL=claude-haiku-4-5
```

OpenAI는 분류·생성·수정, Claude는 항목별 평가를 담당합니다. 실제 API 모드는 비용이 발생하며 질문과 허용된 근거·초안을 외부 API로 전달합니다. 양쪽 키가 모두 없으면 시작하지 않습니다. JSON·인용·평가 판정이 잘못되거나 API 오류가 나면 해당 항목을 실패로 처리하고, 최대 한 번 수정 후에도 통과하지 못하면 보류합니다. 자동 네트워크 재시도는 하지 않습니다.

### 테스트와 JSON 평가

```bash
uv pip install -r requirements-dev.txt
python -m pytest -q
python evaluate_policy.py
# 선택: 양쪽 API 키 필요, 실제 비용 발생
python evaluate_policy.py --live
```

[테스트 질문 15개](examples/policy-test-questions.json)는 역할별 정답·거부·부분 답변·모호한 질문을 포함합니다. 별도 단위 테스트는 합의 실패, 변조된 출처, 권한 없는 검색 결과 차단, 평가 불가·수정 재실패·역할 전환도 검증합니다.

평가 명령은 분류 정확도, 부분 답변 성공률, 첫 평가 통과율, 수정 후 통과율, 권한 없는 문서 노출 건수, 차단 건수, 모델 호출 수, 응답 시간(전체/평균/최대/질문별)을 JSON으로 출력합니다. 비율은 분자·분모를 포함하며 대상이 없으면 `null`입니다. 고정 응답 지표는 **실제 LLM의 정확도·보안 성능을 입증하지 않습니다**. 정의와 구조는 [흐름/평가 안내](docs/POLICY_WORKFLOW.md)를 참고하세요.

첫 평가·수정 후 통과율은 해당 시도에서 실제 Claude 평가를 호출한 항목만 분모로 사용하며 전체 파이프라인 성공률은 아닙니다. 평가 API/JSON 오류는 실패로 포함하고, 생성·출처 검증 등 평가 호출 전 실패는 제외합니다. 제외된 실패도 `failure_counts`와 질문별 `failures`에 단계별로 남깁니다. 출력의 `metric_definitions`에서 지표 정의를 함께 확인할 수 있습니다. 한글 평가 질문 파일은 시스템 기본 인코딩과 관계없이 UTF-8로 읽습니다.

기존 본인 자료 검색 실습은 `legacy_app.py`, `rag.py`, `evaluate.py`로 유지합니다. 아래 안내는 이 기존 경로에 적용되며, 역할별 ACL이 필요한 문서는 새 워크플로에 명시적으로 등록하세요.

---

## 기존 단일 Claude RAG · 본인 자료 사용 안내

자신의 Markdown·텍스트 자료를 넣어 검색과 근거 기반 답변을 실습합니다.

**Python → E5-small INT8 ONNX → Qdrant 로컬 DB → Claude API**

검색만 모드는 API 키 없이 실행됩니다. Claude 답변 모드에서는 질문과 검색된 원문·문서 주의사항을 Anthropic API로 전달합니다. 실제 회사 데이터와 답변 결과는 이 저장소에 포함하지 않습니다. 공개용 가상 정책은 `examples/`에서 제공합니다.

## 1. Clone과 환경 준비

저장소를 clone하고 `requirements.txt`가 있는 폴더에서 실행하세요. `uv`로 Python 3.11 가상환경을 만들고 의존성을 설치합니다. Node.js, Docker, 별도 Qdrant 서버는 필요하지 않습니다.

먼저 `uv --version`으로 설치 여부를 확인하세요. 없다면 [uv 공식 설치 안내](https://docs.astral.sh/uv/getting-started/installation/)에 따라 설치한 뒤 터미널을 다시 엽니다.

macOS / Linux:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt
python prepare_model.py
mkdir -p data
```

Windows PowerShell:

```powershell
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
python prepare_model.py
New-Item -ItemType Directory -Force data | Out-Null
```

`uv venv`는 프로젝트의 `.venv/`에 가상환경을 만듭니다. 요청한 Python 3.11이 없으면 uv가 다운로드하므로 네트워크가 필요합니다. 이미 이 프로젝트의 `.venv`가 준비돼 있다면 생성 명령을 건너뛰고 활성화·패키지 설치부터 진행하세요.

이 저장소는 `requirements.txt`로 의존성을 관리하므로 `uv sync` 대신 **`uv pip install -r requirements.txt`**를 사용합니다. `uv pip`는 uv의 패키지 설치 인터페이스이므로 가상환경 안에 pip를 별도로 설치할 필요가 없습니다. [uv 가상환경 안내](https://docs.astral.sh/uv/pip/environments/)

이후 명령의 `python`은 **활성화한 `.venv`의 Python**을 의미합니다. 새 터미널을 열 때마다 위의 활성화 명령을 다시 실행하세요. 아래 명령으로 사용 중인 Python 경로를 확인할 수 있습니다.

```bash
python -c "import sys; print(sys.executable)"
```

Windows에서 가상환경 활성화가 실행 정책에 의해 차단되면 활성화 없이 다음처럼 실행할 수 있습니다. 이 경우 이후 안내의 `python`도 `.\.venv\Scripts\python.exe`로 바꿔 사용하세요.

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
.\.venv\Scripts\python.exe prepare_model.py
```

실습을 마친 후에는 서버 터미널에서 Ctrl+C로 앱을 종료하고, `deactivate`로 가상환경을 비활성화합니다.

최초 모델 다운로드에는 네트워크가 필요합니다. 모델은 약 113MiB, 토크나이저는 약 16MiB이며 SHA256 검증 후 `.models/`에 저장합니다. 이후 임베딩과 검색은 CPU에서 로컬로 실행합니다. PyTorch는 사용하지 않습니다.

## 2. 본인 자료 넣기

### 제공된 Mock 정책으로 빠르게 실행

외부 공유용 가상 정책인 [examples/mock-service-policy.md](examples/mock-service-policy.md)를 제공합니다. 데모 영상에서 사용한 샘플랩 워크보드 정책이며, 실제 회사·고객·내부 시스템과 무관합니다. `examples/`는 Git에 포함하고, 실행용 복사본과 DB가 들어가는 `data/`는 계속 제외합니다.

1절에서 만든 가상환경을 활성화한 상태로, **새로 clone한 저장소의 비어 있는 `data/`**에 예제를 복사하고 실행하세요.

macOS / Linux:

```bash
mkdir -p data
cp -n examples/mock-service-policy.md data/mock-service-policy.md
python ingest.py
python -m streamlit run legacy_app.py
```

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
if (-not (Test-Path data/mock-service-policy.md)) {
    Copy-Item examples/mock-service-policy.md data/mock-service-policy.md
}
python ingest.py
python -m streamlit run legacy_app.py
```

http://127.0.0.1:8501 에서 다음 질문으로 실습할 수 있습니다.

| 질문 | 확인할 내용 |
|---|---|
| 삭제한 프로젝트는 언제까지 복구할 수 있고 누가 복구할 수 있나요? | 현재 정책의 14일·관리자 조건, 검색 근거와 출처 |
| 주말에도 고객 지원을 받을 수 있나요? | Claude 모드에서 확인 필요 응답 |
| 내일 서울 날씨를 알려주세요. | Claude 모드에서 근거 부족 응답 |

검색만 모드는 원문과 점수를 표시합니다. 답변 상태를 확인하려면 5절에 따라 API 키를 설정하고 **검색 + Claude 답변** 모드를 선택하세요. API 호출 비용이 발생합니다.

기존 `data/`에 다른 자료가 있으면 함께 검색됩니다. Mock 자료만으로 촬영할 때는 별도의 clone이나 자료 폴더를 사용해 실제 자료와 섞이지 않도록 하세요. 위 복사 명령은 기존 동명 파일을 덮어쓰지 않습니다. `examples/` 자체는 자동 인덱싱하지 않으며, `data/`로 복사한 뒤 인덱싱해야 합니다.

### 본인 자료 사용하기

`data/` 폴더는 Git에서 제외돼 있으므로 clone 후 직접 만듭니다. UTF-8 `.md` 또는 `.txt` 파일을 넣으세요. 하위 폴더도 검색합니다. 별도 `sources.json`은 필요하지 않습니다.

```text
프로젝트/
├── legacy_app.py
├── ingest.py
├── rag.py
├── examples/
│   └── mock-service-policy.md  # 공개용 가상 정책
├── data/                  # 직접 생성, Git 업로드 안 됨
│   ├── my-policy.md       # 본인 자료
│   └── manuals/
│       └── guide.txt
└── .env                   # 선택: Claude 키, Git 업로드 안 됨
```

`data/raw`, `data/processed`, `data/eval`, `data/results`, 숨김 파일·폴더는 수집하지 않습니다. 이전 수집 자료나 평가 질문이 원문에 섞이지 않도록 한 구분입니다. PDF·Word·이미지는 현재 지원하지 않으므로 먼저 Markdown·텍스트로 변환해야 합니다. 폴더 밖으로 연결된 심볼릭 링크도 수집하지 않습니다.

Markdown에는 제목, 기준일과 구버전·확인 필요 표시를 명시하면 좋습니다. 다음은 **실제 서비스와 무관한 가상 예시**입니다. 원하는 내용을 `data/my-policy.md`에 저장하세요.

```markdown
# 예제 서비스 이용 안내

기준일: 2026-01-01

## 이용 시간

| 항목 | 규칙 |
|---|---|
| 고객 지원 | 평일 오전 10시부터 오후 5시까지 |

## 확인 필요

휴일 지원 여부는 아직 결정되지 않았습니다.

## 구버전

이전 고객 지원 시간은 오후 4시까지였습니다. 현재 기준으로 사용하지 않습니다.
```

표는 행마다 열 이름을 반복해 분할하고, 상위 제목 경로를 보존합니다. `구버전/과거/폐기/참고만`이 제목에 있으면 과거 자료로 분류해 기본 검색에서 제외합니다. 과거 자료를 묻는 실습에서는 화면의 **구버전·과거 규칙도 검색**을 선택하세요. 표 안의 과거 문장까지 자동으로 완벽히 판별하는 기능은 아니므로 문서 구조를 명확히 작성하고 결과를 확인해야 합니다.

문서의 소개와 `확인 필요/불일치/확인 범위` 제목의 내용은 문서 공통 맥락으로 저장합니다. 상위 제목에 이 문구가 있으면 하위 절도 포함될 수 있습니다. 이 맥락은 Claude에 함께 전달하고 화면에서 확인할 수 있습니다. 긴 공통 맥락은 14,000자로 제한하므로 중요한 예외는 해당 조항에도 명시하세요.

## 3. 벡터 DB 만들기

```bash
python ingest.py
```

문서를 청크로 나누고 E5로 임베딩한 뒤 `data/processed/qdrant/`에 저장합니다. 변경이 없으면 인덱스를 재사용하고, 변경이 있으면 새 컬렉션을 만든 후 활성 인덱스를 전환합니다. 예전 컬렉션은 자동 삭제하지 않으므로 반복 실습 시 디스크 사용량이 늘 수 있습니다.

문서를 추가·수정·삭제한 후에는 같은 명령을 다시 실행합니다. 앱에서 인덱스가 오래됐다는 메시지가 나오면 서버를 중지하고 재인덱싱하세요. Qdrant 로컬 파일을 여러 프로세스에서 동시에 열지 않도록 인덱싱·평가 중에는 앱에서 검색하지 마세요.

## 4. API 키 없이 검색 실습

```bash
python -m streamlit run legacy_app.py
```

http://127.0.0.1:8501 에서 기본값인 **검색만 · API 키 불필요**를 선택합니다. 위 가상 예시로는 “고객 지원은 언제 이용할 수 있나요?”라고 질문할 수 있습니다. 검색된 원문·제목 경로·파일명·유사도 점수를 확인하세요. 유사도 점수는 정답 확률이 아닙니다.

터미널에서도 검색할 수 있습니다.

```bash
python rag.py "고객 지원은 언제 이용할 수 있나요?" --search-only
python rag.py "예전 지원 시간은 언제였나요?" --search-only --include-historical
```

임베딩은 문서와 질문에 같은 E5 모델을 사용합니다. 문서에는 `passage:`, 질문에는 `query:` 접두사를 붙이고 평균 풀링 후 벡터를 정규화합니다. 검색은 Qdrant 코사인 유사도로 상위 5개 청크를 반환합니다. 한 파일에서도 여러 청크를 검색합니다.

## 5. Claude 답변 연결

`.env`가 없다면 `.env.example`을 복사하고 편집기로 키를 입력합니다. 기존 `.env`는 덮어쓰지 마세요. 키를 채팅·화면 녹화·Git에 표시하지 않습니다.

| 설정 | 용도 |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API 키 |
| `CLAUDE_MODEL` | 계정에서 사용 가능한 모델 ID. 기본값 `claude-haiku-4-5` |
| `MIN_SIMILARITY` | 선택적 검색 점수 하한. 기본 0, 정답 확률이 아님 |

환경변수가 프로젝트 `.env`보다 우선합니다. 다른 프로젝트의 키 파일은 읽지 않습니다.

화면에서 **검색 + Claude 답변**으로 변경해 질문하거나 다음 명령을 실행합니다. 실제 API 호출 비용이 발생합니다.

```bash
python rag.py "고객 지원은 언제 이용할 수 있나요?"
```

응답에는 요약과 근거 ID가 포함되며, QA 방법을 요청하면 제안 점검 항목·검사 방법·기대 결과를 생성합니다. 미확정·충돌 내용은 `needs_confirmation`, 근거가 없으면 `insufficient`로 구분하도록 지시합니다. 프로그램은 실제 검색 결과에 존재하는 인용 ID만 허용합니다. 인용 ID 검증이 내용의 사실 정확성까지 보장하지는 않습니다.

## 6. 실습 영상 촬영 순서

1. 편집기에서 프로그램 구조와 `.gitignore`를 보여줍니다. `.env`는 열지 않습니다.
2. 공유 가능한 본인 예제 자료의 제목·목차를 소개합니다.
3. 터미널에서 `python ingest.py`를 실행해 자료·청크 수와 Qdrant 저장을 보여줍니다.
4. 앱에서 검색만 모드로 질문하고 원문과 점수를 펼쳐 봅니다.
5. Claude 모드로 같은 질문을 보내 답변과 출처 절을 비교합니다.
6. 미확정 질문과 자료 밖 질문을 보내 확인 필요·근거 부족 처리를 설명합니다.
7. `git status --short`와 `git check-ignore data/my-policy.md .env`로 원문·키 제외를 확인합니다.

자료의 내용·파일명·검색 결과는 영상에 표시됩니다. 제출 가능한 자료로 촬영하세요. 녹화 기능은 앱에 포함하지 않으며, 로컬 앱을 켠 뒤 화면 녹화 도구를 사용합니다. 종료는 서버 터미널에서 Ctrl+C입니다.

본인 촬영 질문은 선택적으로 `data/demo-questions.json`에 문자열 배열로 넣으면 화면에만 표시됩니다. JSON 파일은 원문 인덱싱 대상이 아닙니다.

## 7. 테스트와 본인 평가셋

```bash
uv pip install -r requirements-dev.txt
python -m pytest -q
```

기본 테스트는 가상 자료를 사용하며 실제 회사 정책을 포함하지 않습니다. 모델이나 로컬 인덱스가 없으면 해당 통합 테스트만 건너뜁니다.

평가 질문은 선택적으로 `data/eval/questions.jsonl`에 한 줄씩 작성합니다. 아래는 위 가상 자료의 예시입니다.

```json
{"id":"support","question":"고객 지원은 언제 이용할 수 있나요?","expected_contains":["오후 5시"],"expected_status":"answer"}
{"id":"holiday","question":"휴일에도 지원하나요?","expected_contains":["결정되지"],"expected_status":"needs_confirmation"}
{"id":"unknown","question":"내일 날씨는 어떤가요?","expected_contains":[],"expected_status":"insufficient"}
```

```bash
python evaluate.py
# 선택: Claude API 호출 비용 발생
python evaluate.py --live
```

평가는 상위 청크에 기대 문자열이 포함되는지 측정합니다. 답변 사실 정확도 전체를 평가하지는 않습니다. 결과·질문·원문 인용은 `data/results/`에 저장되며 Git에서 제외됩니다. 단일 파일 실습에서는 출처 파일명만 맞추는 대신 정답 조항을 확인해야 합니다.

## Git에 포함하지 않는 항목

`data/` 전체, `.env`와 변형 파일(빈 `.env.example` 제외), 모델·가상환경·캐시, 로컬 평가 결과, 스크린샷·녹화 파일·로그·개인 IDE 설정을 제외합니다. `data/` 안의 파일에 대해서는 예외를 두지 않습니다.

```bash
git status --short
git check-ignore data/my-policy.md .env .models/model_quantized.onnx
```

`.gitignore`는 이미 커밋한 파일이나 과거 Git 이력을 지우지는 않습니다. 이미 올린 자료가 있다면 별도로 추적·이력을 확인해야 합니다. 이 프로젝트는 GitHub 게시나 push를 자동으로 하지 않습니다.

## 코드 읽는 순서

| 파일 | 역할 |
|---|---|
| `config.py`, `prepare_model.py` | 설정, 고정 모델 준비·SHA256 검증 |
| `embeddings.py` | Python ONNX Runtime 임베딩 |
| `ingest.py` | 사용자 파일 발견, 분할, Qdrant 적재 |
| `rag.py` | 검색, Claude 요청, 구조화 응답·인용 검증 |
| `legacy_app.py` | 검색·답변·원문 화면 |
| `evaluate.py` | 사용자 평가셋 실행 |

[자료 이용 안내](NOTICE.md) · [수업 참고](docs/REFERENCES.md) · [검증 안내](docs/VALIDATION.md) · [순서도](docs/flowchart.svg)
