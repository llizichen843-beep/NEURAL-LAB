# NEURAL-LAB

一个面向学习与实验的模块化 AI 研究平台。项目采用 Python + FastAPI，提供统一模型接口、可选 OpenAI-compatible API、对话记忆、轻量 RAG、受限 Agent 工具和基础评测。

> 当前版本是可运行的教学型 MVP，不是训练大模型的框架，也不声称具备前沿模型能力。默认使用 Mock Provider，无需 API Key 即可启动和测试。

## 功能

- **LLM Provider 抽象层**：Mock 模式开箱即用；可选接入 OpenAI-compatible Chat Completions API。
- **模型路由**：按配置选择模型提供方。
- **对话记忆**：基于 SQLite 保存会话消息。
- **RAG**：文档切块、TF-IDF 检索、引用来源返回；知识 chunks 与对话记忆共用 `DATABASE_PATH` 指向的 SQLite 数据库，重启后可恢复。TF-IDF 是轻量基线，不是神经向量数据库。
- **Agent**：简单规划与工具调用；工具采用显式白名单，不执行任意 Shell 命令。
- **评测**：文本指标（token precision/recall/F1、exact match）与检索指标（recall@k、MRR、hit rate）；`POST /evaluate` 对调用方给定的固定用例集跑可重复的检索基准，同一知识库重跑结果一致。
- **API**：FastAPI + 自动生成 OpenAPI 文档。
- **测试**：pytest 单元测试。

## 项目结构

```text
NEURAL-LAB/
├── app/
│   ├── main.py
│   ├── config.py
│   └── schemas.py
├── core/
│   ├── llm_engine.py
│   ├── model_router.py
│   └── memory.py
├── rag/
│   ├── chunking.py
│   ├── vector_store.py
│   └── retriever.py
├── agents/
│   ├── tools.py
│   ├── planner.py
│   └── executor.py
├── evaluation/
│   ├── metrics.py
│   └── runner.py
├── polyglot-lab/          # 五语言 BM25 一致性实验
├── docs/
│   └── GITHUB_PORTFOLIO_PLAN.md
├── tests/
│   ├── conftest.py
│   ├── test_rag.py
│   ├── test_api.py
│   └── test_regressions.py
├── .github/workflows/ci.yml
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── requirements.txt
└── README.md
```

## 1. 本地运行

建议 Python 3.11 或更高版本。

```bash
python -m venv .venv
```

Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:
```bash
source .venv/bin/activate
```

安装依赖并启动：

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

打开：
- API 状态：<http://127.0.0.1:8000/health>
- 交互式 API 文档：<http://127.0.0.1:8000/docs>

## 2. 配置真实模型（可选）

复制 `.env.example` 为 `.env`，设置：

```env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=替换为你自己的密钥
LLM_MODEL=gpt-4o-mini
```

也可以使用兼容 OpenAI Chat Completions API 的服务。不同服务的模型名、接口地址和兼容程度可能不同。

**安全要求：**
- 不要把 `.env`、API Key、密码或访问令牌提交到 GitHub。
- `.gitignore` 已忽略 `.env` 和本地数据库，`.dockerignore` 也会阻止它们进入 Docker 镜像。
- 如果密钥意外公开，应立即在服务商控制台撤销并重新生成。
- 不要把 API Key 写进前端代码或公开仓库。

## 3. API 示例

### 健康检查

```bash
curl http://127.0.0.1:8000/health
```

### 对话

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"解释什么是 Transformer","session_id":"demo"}'
```

### 添加、更新与删除知识文档

文档以标题为标识：重复提交相同标题和内容会被去重（返回
`"status":"unchanged"`，不产生副本）；同标题提交新内容会原子替换
旧版本的全部块（返回 `"status":"updated"`）；新标题返回
`"status":"added"`。

```bash
curl -X POST http://127.0.0.1:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title":"Transformer 笔记","text":"Transformer 使用自注意力机制处理序列信息。"}'

# 更新同一文档（PUT 与 POST 语义相同，PUT 更明确表达替换意图）
curl -X PUT http://127.0.0.1:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"title":"Transformer 笔记","text":"更新后的笔记内容。"}'

# 删除文档（不存在时返回 404）
curl -X DELETE "http://127.0.0.1:8000/documents?title=Transformer%20%E7%AC%94%E8%AE%B0"
```

### 检索知识

```bash
curl -X POST http://127.0.0.1:8000/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query":"自注意力机制是什么","top_k":3}'
```

### 评测基准

对固定用例集跑检索评测，返回每例与宏平均的 recall@k、MRR、hit rate；用例可附带 `prediction`/`reference` 一并计算文本指标。`expected_titles` 写文档标题即可，chunk 标题（`<标题> · <n>`）会自动映射回文档。

```bash
curl -X POST http://127.0.0.1:8000/evaluate \
  -H "Content-Type: application/json" \
  -d '{"top_k":3,"cases":[{"query":"自注意力机制是什么","expected_titles":["Transformer 笔记"]}]}'
```

### Agent

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"task":"计算 12 * 8"}'
```

Agent 当前只开放 `calculator` 和 `knowledge_search` 两个受限工具，不会执行任意系统命令。

## 4. 运行测试

```bash
pytest -q
```

## 5. 下一阶段建议

1. 用真实 Embedding 模型替换 TF-IDF 检索基线。
2. 文档更新/删除与重复提交去重已完成（标题为文档标识）；规模需要时再评估专用向量数据库。
3. 为 Agent 增加结构化计划、超时、调用预算和审计日志。
4. 增加流式输出、用户认证、速率限制和部署配置。
5. 设计离线评测集，比较检索命中率、答案相关性与延迟。

## License

MIT，详见 `LICENSE`。
