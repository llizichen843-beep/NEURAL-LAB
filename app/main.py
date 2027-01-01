import json

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from app.config import get_settings
from app.security import ApiSecurityMiddleware, FixedWindowRateLimiter
from app.schemas import (
    AgentRequest, ChatRequest, ChatResponse, DocumentRequest,
    EvaluateRequest, RetrieveRequest
)
from core.budget import BudgetExceededError
from core.memory import ConversationMemory
from core.model_router import build_model_router
from rag.embeddings import EmbeddingError
from rag.retriever import KnowledgeBase
from agents.tools import ToolRegistry
from agents.executor import AgentExecutor, AgentTimeoutError
from evaluation.runner import evaluate_cases

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="A modular learning lab for LLM, RAG, memory, and safe tool-use experiments.",
)

# Exposed on app.state so tests/ops can reset counters; the middleware
# reads settings live on each request.
rate_limiter = FixedWindowRateLimiter()
app.state.rate_limiter = rate_limiter
app.add_middleware(
    ApiSecurityMiddleware, settings=settings, rate_limiter=rate_limiter
)

memory = ConversationMemory(settings.database_path)
knowledge_base = KnowledgeBase(
    database_path=settings.database_path,
    embedding_provider=settings.embedding_provider,
    embedding_weight=settings.embedding_weight,
    embedding_dimension=settings.embedding_dimension,
    embedding_base_url=settings.embedding_base_url or settings.llm_base_url,
    embedding_api_key=settings.embedding_api_key or settings.llm_api_key,
    embedding_model=settings.embedding_model,
    embedding_timeout_seconds=settings.embedding_timeout_seconds,
)
try:
    model_router = build_model_router(settings)
except ValueError as exc:
    # Fail clearly during startup rather than silently pretending a real model is active.
    raise RuntimeError(f"模型配置错误：{exc}") from exc

app.state.model_router = model_router
app.state.usage_recorder = model_router.usage_recorder
app.state.budget_guard = model_router.budget_guard


def _budget_http_error(exc: BudgetExceededError) -> HTTPException:
    """429 with a structured, distinguishable budget detail.

    Distinct from the per-IP rate-limit 429 (plain string detail):
    budget errors carry ``code="budget_exceeded"`` plus scope and
    resource, and window-scope errors carry ``Retry-After``.
    """
    headers = {}
    if exc.retry_after_seconds is not None:
        headers["Retry-After"] = str(exc.retry_after_seconds)
    return HTTPException(
        status_code=429, detail=exc.to_detail(), headers=headers
    )

tool_registry = ToolRegistry(knowledge_base)
agent = AgentExecutor(
    tool_registry,
    model_router,
    tool_timeout_seconds=settings.agent_tool_timeout_seconds,
    model_timeout_seconds=settings.agent_model_timeout_seconds,
    max_steps=settings.agent_max_steps,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "provider": model_router.provider.name,
        "version": "0.1.0",
    }


def _chat_prompt(request: ChatRequest) -> str:
    history = memory.get_recent(request.session_id, limit=8)
    if history:
        context = "\n".join(
            f"{item['role']}: {item['content']}" for item in history
        )
        return f"对话历史：\n{context}\n\n当前用户问题：{request.message}"
    return request.message


@app.post("/chat", response_model=None)
async def chat(request: ChatRequest, http_request: Request):
    """Chat; ``stream=true`` returns SSE, otherwise the original JSON.

    SSE events: ``start`` (streaming=native|simulated, provider,
    model), ``delta`` ({delta}), then exactly one of ``done``
    ({answer, session_id, provider}) or ``error`` ({code, ...}).
    Auth/rate-limit middleware runs before this handler either way.
    The exchange is persisted only on ``done`` -- provider errors,
    budget aborts and client disconnects leave no orphan messages.
    """
    user_id = getattr(http_request.state, "user_id", "local")
    prompt = _chat_prompt(request)
    if request.stream:
        async def events():
            async for event in model_router.generate_stream(
                prompt,
                system="你是 NEURAL-LAB 的 AI 研究助理。回答准确、清楚；不知道时明确说明。",
                user_id=user_id,
            ):
                if event["type"] == "done":
                    memory.add_many(
                        request.session_id,
                        [("user", request.message),
                         ("assistant", event["answer"])],
                    )
                    event = {**event, "session_id": request.session_id}
                yield (f"event: {event['type']}\n"
                       f"data: {json.dumps(event, ensure_ascii=False)}\n\n")
        return StreamingResponse(
            events(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache",
                     "X-Accel-Buffering": "no"})
    try:
        answer = await model_router.generate(
            prompt,
            system="你是 NEURAL-LAB 的 AI 研究助理。回答准确、清楚；不知道时明确说明。",
            user_id=user_id,
        )
    except BudgetExceededError as exc:
        raise _budget_http_error(exc) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"模型服务调用失败：{type(exc).__name__}") from exc
    # Persist the pair only after a successful response, so a failed request
    # does not leave an orphan user message in the next prompt.
    memory.add_many(
        request.session_id,
        [("user", request.message), ("assistant", answer)],
    )
    return ChatResponse(answer=answer, session_id=request.session_id, provider=model_router.provider.name)


def _upsert_document(request: DocumentRequest):
    try:
        result = knowledge_base.upsert_document(request.title, request.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # Keep the original "added" wording for a brand-new document;
    # "unchanged" means the identical submission was deduplicated and
    # "updated" means it replaced the previous version of the title.
    status = "added" if result["status"] == "created" else result["status"]
    return {
        "status": status,
        "first_chunk_id": result["first_chunk_id"],
        "chunk_count": len(result["chunk_ids"]),
        "removed_chunks": result["removed_chunks"],
        "title": result["title"],
    }


@app.post("/documents")
async def add_document(request: DocumentRequest):
    return _upsert_document(request)


@app.put("/documents")
async def update_document(request: DocumentRequest):
    return _upsert_document(request)


@app.delete("/documents")
async def delete_document(title: str):
    try:
        removed = knowledge_base.delete_document(title)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if removed == 0:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"status": "deleted", "title": title.strip(), "removed_chunks": removed}


@app.post("/retrieve")
async def retrieve(request: RetrieveRequest):
    try:
        results = knowledge_base.search(request.query, request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingError as exc:
        # Explicit failure, no silent TF-IDF fallback; the message
        # carries no key or upstream body (see rag/embeddings.py).
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"query": request.query, "results": results}


@app.post("/agent")
async def run_agent(request: AgentRequest, http_request: Request):
    try:
        steps = (
            [step.model_dump() for step in request.steps]
            if request.steps is not None
            else None
        )
        return await agent.run(
            request.task, steps=steps,
            user_id=getattr(http_request.state, "user_id", "local"),
        )
    except BudgetExceededError as exc:
        raise _budget_http_error(exc) from exc
    except AgentTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"模型服务调用失败：{type(exc).__name__}",
        ) from exc


@app.get("/usage")
async def usage(http_request: Request):
    """Provider call latency/token/cost summary (see core/usage.py).

    Content-free aggregates only: no prompt/response text, no keys.
    Cost fields are null/unknown unless LLM_PRICING_JSON configured
    real prices and the provider reported token counts. The
    ``budget`` section reports configured per-run/window limits and
    current window usage, including unknown token/cost call counts.
    Records and window state persist in ``DATABASE_PATH`` across
    restarts (``persistent`` flags say so explicitly).
    """
    # Per-user isolation: each caller sees only their own usage and
    # budget window (local mode: the single local user).
    return model_router.usage_summary(
        user_id=getattr(http_request.state, "user_id", "local")
    )


@app.get("/tools")
async def list_tools():
    return {"allowed_tools": tool_registry.names()}



@app.post("/evaluate")
async def evaluate(request: EvaluateRequest):
    """Run a repeatable retrieval benchmark over caller-supplied cases."""
    cases = [case.model_dump() for case in request.cases]
    try:
        return evaluate_cases(knowledge_base.search, cases, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except EmbeddingError as exc:
        # Same contract as /retrieve: an embedding provider failure is
        # a 502, not an unhandled 500.
        raise HTTPException(status_code=502, detail=str(exc)) from exc
