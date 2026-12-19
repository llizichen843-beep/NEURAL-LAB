from typing import Annotated, Optional

from pydantic import BaseModel, Field, StringConstraints


ChatMessage = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=12000)
]
SessionId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
]
DocumentTitle = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)
]
DocumentText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100000)
]
SearchQuery = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]
AgentTask = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]


class ChatRequest(BaseModel):
    message: ChatMessage
    session_id: SessionId = "default"


class ChatResponse(BaseModel):
    answer: str
    session_id: str
    provider: str


class DocumentRequest(BaseModel):
    title: DocumentTitle
    text: DocumentText


class RetrieveRequest(BaseModel):
    query: SearchQuery
    top_k: int = Field(default=3, ge=1, le=10)


class AgentRequest(BaseModel):
    task: AgentTask


AnswerText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]


class EvaluationCase(BaseModel):
    query: SearchQuery
    expected_titles: list[DocumentTitle] = Field(min_length=1, max_length=20)
    prediction: Optional[AnswerText] = None
    reference: Optional[AnswerText] = None


class EvaluateRequest(BaseModel):
    cases: list[EvaluationCase] = Field(min_length=1, max_length=50)
    top_k: int = Field(default=3, ge=1, le=10)
