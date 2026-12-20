from typing import Annotated, Literal, Optional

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
    # Opt-in SSE streaming; omitted/false keeps the original JSON
    # response shape exactly.
    stream: bool = False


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


StepId = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
]


class AgentStepRequest(BaseModel):
    """One explicit step of a multi-step agent plan.

    ``depends_on`` may only name earlier steps; an earlier result is
    consumed by referencing ``{{step-id.result}}`` in ``argument``
    (the reference must also be declared in ``depends_on``). Full
    validation happens in agents/planner.py before execution.
    """

    step_id: Optional[StepId] = None
    kind: Literal["tool", "model"]
    tool: Optional[StepId] = None
    argument: AgentTask
    depends_on: list[StepId] = Field(default_factory=list, max_length=20)
    explanation: Optional[
        Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]
    ] = None


class AgentRequest(BaseModel):
    task: AgentTask
    # Optional explicit multi-step plan. Omitted (the original
    # contract) means the rule-based planner plans ``task`` -- one
    # step, or a chain when segments are joined by " -> ". The
    # effective step limit is AGENT_MAX_STEPS (hard ceiling 20),
    # enforced again during plan validation.
    steps: Optional[list[AgentStepRequest]] = Field(
        default=None, min_length=1, max_length=20
    )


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
