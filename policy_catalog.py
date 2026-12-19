"""서버 소유 ACL. 사용자 입력/분류 모델은 이 목록을 변경할 수 없습니다."""
from dataclasses import dataclass
from config import ROOT

ROLES = {"employee": "일반 직원", "hr": "인사팀", "guest": "게스트"}
# 분류기에는 아래 공개 주제 설명만 전달합니다. 파일명/본문/ACL은 전달하지 않습니다.
TOPICS = {"A": "서비스 운영: 팀원 초대, 업로드, 프로젝트 복구, 고객 지원, 번역",
          "B": "인사 운영: 연차 정정, 급여 오류, 인사 기록",
          "C": "공개 이용: 게스트 체험, 공개 문의"}

@dataclass(frozen=True)
class Document:
    id: str
    topic: str
    file: str
    roles: tuple[str, ...]

DOCUMENTS = (
    Document("service", "A", "mock-service-policy.md", ("employee", "hr")),
    Document("hr", "B", "mock-hr-policy.md", ("hr",)),
    Document("public", "C", "mock-public-guide.md", ("employee", "hr", "guest")),
)

def allowed_documents(role: str, topic: str):
    if role not in ROLES or topic not in TOPICS:
        raise ValueError("허용되지 않은 역할 또는 주제입니다.")
    return tuple(d for d in DOCUMENTS if d.topic == topic and role in d.roles)

def document_path(document):
    return ROOT / "examples" / document.file
