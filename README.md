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
- **API**：FastAPI + 自动生成 OpenAPI 文档；可选 API Key 认证与按客户端 IP 的限流（见第 3 节）。
- **调用记录**：每次模型调用（`/chat` 与 Agent 模型步）记录 provider、模型、耗时与服务商上报的 token 用量，`GET /usage` 按 provider/模型汇总；成本仅在配置了真实价格表（`LLM_PRICING_JSON`）时估算，否则明确标为未知，绝不编造价格。记录只含长度与计数，不含 prompt/响应原文或密钥。
- **测试**：pytest 单元测试。

## 项目结构

```text
NEURAL-LAB/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── security.py
│   └── schemas.py
├── core/
│   ├── llm_engine.py
│   ├── model_router.py
│   ├── usage.py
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

### 调用用量与成本汇总

```bash
curl http://127.0.0.1:8000/usage
```

每次模型调用（`/chat` 与 Agent 模型步）都会记录 provider、模型、耗时（毫秒）、
成败与服务商上报的 token 用量（prompt/completion/total）；服务商未上报时记为未知，
不做本地估算（Mock 模式恒为未知）。汇总按 provider/模型给出调用次数、成功/失败、
总/平均耗时、token 合计（含未上报次数）与成本。记录只保存 prompt/响应的字符长度
与失败的异常类型，不保存原文或密钥。记录保存在进程内有界缓冲
（`USAGE_MAX_RECORDS`，默认 1000 条），重启清零，不是计费账本；多实例部署需另接
共享存储。

成本估算默认关闭：未配置价格时 `known_cost_total` 为 `null`、
`cost_unknown_calls` 计入未知次数，系统不会编造价格。需要估算时在 `.env` 配置
真实价格（每 1000 token 的输入/输出价，键为 `provider/model` 或裸模型名，币种必填；下面数值只是格式示例，请按服务商现价填写）：

```env
LLM_PRICING_JSON={"openai_compatible/gpt-4o-mini": {"input_per_1k_tokens": 0.00015, "output_per_1k_tokens": 0.0006, "currency": "USD"}}
```

只有价格已配置且服务商同时上报了 prompt 与 completion token 时才计算该次成本
（仅上报 total 无法诚实拆分输入/输出价，仍标未知）；价格 JSON 写错会在启动时
明确报错，而不是悄悄算错。

### Agent

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"task":"计算 12 * 8"}'
```

Agent 当前只开放 `calculator` 和 `knowledge_search` 两个受限工具，不会执行任意系统命令。

每次运行先生成结构化计划（步骤列表，含类型、工具、参数、状态、结果、错误与耗时），
校验通过（工具在白名单内、参数非空、步骤 id 不重复等）后才逐步执行；响应在原有
`task`/`plan`/`tool`/`result` 之外附带 `steps` 明细。每步有独立超时：工具步默认
10 秒（`AGENT_TOOL_TIMEOUT_SECONDS`）、模型步默认 60 秒
（`AGENT_MODEL_TIMEOUT_SECONDS`），超时返回 `504`。若希望模型超时先以 `504`
呈现而非服务商 HTTP 错误，把 `AGENT_MODEL_TIMEOUT_SECONDS` 设得小于
`LLM_TIMEOUT_SECONDS`。执行过程写结构化审计日志（logger
`neural_lab.agent.audit`，单行 JSON）：参数经脱敏（掩盖 API key、Bearer token、
`password=` 等）并截断，结果只记长度，不记录密钥或完整敏感参数。

## 4. API 认证、限流与部署

### API Key 认证（可选，部署时强烈建议开启）

`API_KEY` 未设置或为空时不启用认证，保持本地开发的开箱即用；一旦设置，
除 `GET /health` 外的所有端点（包括 `/docs` 与 `/openapi.json`）都必须
携带该密钥，缺失或错误返回 `401`：

```bash
curl http://127.0.0.1:8000/tools -H "X-API-Key: <你的密钥>"
# 或：-H "Authorization: Bearer <你的密钥>"
```

注意 `API_KEY`（入站，保护本服务）与 `LLM_API_KEY`（出站，调用模型
服务商）是两个不同的密钥。密钥只通过环境变量/`.env` 注入，不要提交
到仓库或写进镜像。

### 限流

按客户端直连 IP 的固定窗口限流，默认每 60 秒 120 次
（`RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` 可调，
`RATE_LIMIT_ENABLED=false` 可关闭）。超限返回 `429` 并带
`Retry-After` 头。`/health` 不计入限流；未认证请求同样计入，
以抑制密钥猜测。限流状态保存在进程内，适用于单实例部署；
多实例部署应在网关层限流或改用共享存储。`X-Forwarded-For`
默认不采信（可伪造），反向代理后部署时请在代理层处理。

### Docker 部署

```bash
docker build -t neural-lab .
docker run --rm -p 8000:8000 -e API_KEY=<长随机密钥> neural-lab
```

镜像以非 root 用户（uid 10001）运行，内置基于 `/health` 的
`HEALTHCHECK`，SQLite 数据写在容器内 `/app/data/`（需要持久化时
挂载 volume 到该目录）。`.env` 已被 `.dockerignore` 排除，
密钥只能在运行时通过环境变量传入。

## 5. 运行测试

```bash
pytest -q
```

## 6. 下一阶段建议

1. 用真实 Embedding 模型替换 TF-IDF 检索基线。
2. 文档更新/删除与重复提交去重已完成（标题为文档标识）；规模需要时再评估专用向量数据库。
3. 为 Agent 增加结构化计划、超时、调用预算和审计日志。
4. API Key 认证、速率限制与 Docker 非 root/healthcheck 部署配置已完成；后续可增加流式输出与多用户认证。
5. 设计离线评测集，比较检索命中率、答案相关性与延迟。
6. Provider 成本/延迟记录已完成（`GET /usage`，成本需配置 `LLM_PRICING_JSON` 真实价格）；后续可做持久化与按会话/用户维度汇总。

## License

MIT，详见 `LICENSE`。
