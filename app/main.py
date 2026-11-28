from fastapi import FastAPI, HTTPException
from app.config import get_settings
from app.schemas import (
    AgentRequest, ChatRequest, ChatResponse, DocumentRequest, RetrieveRequest
)
from core.memory import ConversationMemory
from core.model_router import build_model_router
from rag.retriever import KnowledgeBase
from agents.tools import ToolRegistry
from agents.executor import AgentExecutor

settings = get_settings()
app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="A modular learning lab for LLM, RAG, memory, and safe tool-use experiments.",
)

memory = ConversationMemory(settings.database_path)
knowledge_base = KnowledgeBase()
try:
    model_router = build_model_router(settings)
except ValueError as exc:
    # Fail clearly during startup rather than silently pretending a real model is active.
    raise RuntimeError(f"模型配置错误：{exc}") from exc

tool_registry = ToolRegistry(knowledge_base)
agent = AgentExecutor(tool_registry, model_router)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "app": settings.app_name,
        "provider": model_router.provider.name,
        "version": "0.1.0",
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    memory.add(request.session_id, "user", request.message)
    history = memory.get_recent(request.session_id)
    context = "\n".join(f"{item['role']}: {item['content']}" for item in history[-8:])
    prompt = f"对话历史：\n{context}\n\n当前用户问题：{request.message}"
    try:
        answer = await model_router.generate(
            prompt,
            system="你是 NEURAL-LAB 的 AI 研究助理。回答准确、清楚；不知道时明确说明。",
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"模型服务调用失败：{type(exc).__name__}") from exc
    memory.add(request.session_id, "assistant", answer)
    return ChatResponse(answer=answer, session_id=request.session_id, provider=model_router.provider.name)


@app.post("/documents")
async def add_document(request: DocumentRequest):
    chunk_id = knowledge_base.add_document(request.title, request.text)
    return {"status": "added", "first_chunk_id": chunk_id, "title": request.title}


@app.post("/retrieve")
async def retrieve(request: RetrieveRequest):
    return {"query": request.query, "results": knowledge_base.search(request.query, request.top_k)}


@app.post("/agent")
async def run_agent(request: AgentRequest):
    try:
        return await agent.run(request.task)
    except (ValueError, SyntaxError, ZeroDivisionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/tools")
async def list_tools():
    return {"allowed_tools": tool_registry.names()}
