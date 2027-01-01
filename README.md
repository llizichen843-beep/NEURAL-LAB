# NEURAL-LAB

一个面向学习与实验的模块化 AI 研究平台。项目采用 Python + FastAPI，提供统一模型接口、可选 OpenAI-compatible API、对话记忆、轻量 RAG、受限 Agent 工具和基础评测。

> 当前版本是可运行的教学型 MVP，不是训练大模型的框架，也不声称具备前沿模型能力。默认使用 Mock Provider，无需 API Key 即可启动和测试。

## 功能

- **LLM Provider 抽象层**：Mock 模式开箱即用；可选接入 OpenAI-compatible Chat Completions API。
- **模型路由**：按配置选择模型提供方。
- **对话记忆**：基于 SQLite 保存会话消息。
- **RAG**：文档切块、TF-IDF + Embedding 融合检索、引用来源返回；知识 chunks 与对话记忆共用 `DATABASE_PATH` 指向的 SQLite 数据库，重启后可恢复。默认 Embedding 是确定性离线哈希子词向量（`EMBEDDING_PROVIDER=hashing`，零新依赖，能匹配 retrieval/retriever 这类词形变体，但不是神经语义模型）；可切换到 OpenAI-compatible 真实 Embedding 模型（`openai_compatible`，需配模型与 key），或设 `none` 精确恢复纯 TF-IDF 基线。结果含 `score`（融合分）、`tfidf_score`、`embedding_score` 与 `retrieval`（`hybrid`/`tfidf`）；provider 失败明确报错（`/retrieve` 返回 502），不静默回退。
- **Agent**：结构化计划与多步工具链（步骤依赖、中间结果传递、并行组、条件分支、失败中止、步数上限）；工具采用显式白名单，不执行任意 Shell 命令。
- **评测**：文本指标（token precision/recall/F1、exact match）与检索指标（recall@k、MRR、hit rate）；`POST /evaluate` 对调用方给定的固定用例集跑可重复的检索基准，同一知识库重跑结果一致。
- **API**：FastAPI + 自动生成 OpenAPI 文档；可选 API Key 认证与按客户端 IP 的限流（见第 3 节）。
- **调用记录**：每次模型调用（`/chat` 与 Agent 模型步）记录 provider、模型、耗时与服务商上报的 token 用量，`GET /usage` 按 provider/模型汇总；成本仅在配置了真实价格表（`LLM_PRICING_JSON`）时估算，否则明确标为未知，绝不编造价格。记录只含长度与计数，不含 prompt/响应原文或密钥。
- **调用预算**：可为单次运行（一次 Agent 运行的全部模型步，或一次 `/chat`）与可配置固定窗口分别设置调用次数 / token / 成本上限，超限返回可区分的 `429`（`detail.code="budget_exceeded"`）；用量未知时默认 fail-closed，绝不把未知当作零成本计入预算（见「调用预算」一节）。
- **测试**：pytest 单元测试。

## 演示

真实终端输出捕获（Embedding 对照 + Polyglot BM25 黄金查询 +
WASM 打分器校验，非浏览器截图）见
[`docs/demo/`](docs/demo/README.md)，可由
`python scripts/capture_demo.py` 离线复现。版本标签/Release
准备（建议 `v0.1.0`，尚未打标签）见
[`docs/RELEASE_PREP.md`](docs/RELEASE_PREP.md)。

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
│   ├── budget.py
│   ├── db.py
│   └── memory.py
├── rag/
│   ├── chunking.py
│   ├── vector_store.py
│   ├── embeddings.py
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

流式输出（SSE）：请求体加 `"stream": true`，响应为 `text/event-stream`，
事件依次为 `start`（含 `streaming`：`native` 为服务商真流式，`simulated`
为无原生流式的 provider 先生成完整回答再分块、如实标注，不冒充真流式）、
若干 `delta`（`{"delta": "..."}`），最后恰好一个 `done`
（`{"answer", "session_id", "provider"}`）或 `error`
（`{"code": "provider_error"|"budget_exceeded", ...}`，只含错误类型/预算
明细，不含上游响应原文或密钥）。认证与限流在流开始前执行；预算在联系
服务商前预留、流结束后按上报用量结算，未知用量 fail-closed 语义与非流式
一致（结算超限时已发出的 delta 无法撤回，但会发 `error` 而非 `done`，
且不落对话记忆）。服务商在流中途以 SSE `error` 事件报告失败、或流结束
时没有任何文本（与非流式空内容拒绝一致），同样发 `error` 而非 `done`，
按失败调用记录与结算、不落对话记忆，上游错误原文不透传。客户端中途
断开按失败调用记录用量（只记长度与错误类型）。不带 `stream` 时响应
形状与此前完全一致。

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

融合公式为 `(1-w) * 归一化 TF-IDF + w * 余弦相似度`（`EMBEDDING_WEIGHT` 默认 0.5）；仅靠向量命中的 chunk 需余弦不低于 0.08，避免哈希碰撞带出无关结果。小型合成对照（6 篇文档、4 条查询，含 2 条词形变体查询）：纯 TF-IDF recall@3/MRR/hit 均为 0.5，融合后均为 1.0。样本极小且为合成数据，只验证机制、不能推广为质量结论；真实语料与真实 Embedding 模型的对照仍待做（provider 接口已用 mock transport 测试，未对真实服务验证）。对照脚手架已就绪：`python -m evaluation.embedding_benchmark --dataset evaluation/data/embedding_synthetic.json --providers tfidf,hashing` 可离线复跑合成对照（8 篇/6 条，同样只验证机制）；真实语料格式、标注建议与三路对照（含 `openai_compatible`，缺配置明确报错不静默回退）见 [docs/EMBEDDING_BENCHMARK.md](docs/EMBEDDING_BENCHMARK.md)。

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
与失败的异常类型，不保存原文或密钥。记录持久化在 `DATABASE_PATH` 指向的
SQLite 数据库（与对话记忆、知识 chunks 同一文件），重启后恢复；保留有界
（`USAGE_MAX_RECORDS`，默认 1000 条，超限时清理最旧记录，调小上限会在启动时
清理），不是计费账本。未知 token/成本以 NULL 存储，恢复后仍是未知，不会变成
零。共享同一数据库文件的多个实例能看到彼此的记录（汇总时从库中重读保留
尾部，写入+清理在单个 `BEGIN IMMEDIATE` 事务内完成，WAL 模式）；不同数据库
文件之间不共享。`GET /usage` 顶层 `persistent` 字段标明是否落库。

成本估算默认关闭：未配置价格时 `known_cost_total` 为 `null`、
`cost_unknown_calls` 计入未知次数，系统不会编造价格。需要估算时在 `.env` 配置
真实价格（每 1000 token 的输入/输出价，键为 `provider/model` 或裸模型名，币种必填；下面数值只是格式示例，请按服务商现价填写）：

```env
LLM_PRICING_JSON={"openai_compatible/gpt-4o-mini": {"input_per_1k_tokens": 0.00015, "output_per_1k_tokens": 0.0006, "currency": "USD"}}
```

只有价格已配置且服务商同时上报了 prompt 与 completion token 时才计算该次成本
（仅上报 total 无法诚实拆分输入/输出价，仍标未知）；价格 JSON 写错会在启动时
明确报错，而不是悄悄算错。

### 调用预算

在调用记录之上可设置模型调用预算（`core/budget.py`），两个作用域、
三类资源，全部为可选（`0` 表示不限，默认全部不限、行为不变）：

```env
# 单次运行：一次 Agent 运行的全部模型步共享，或一次 /chat
BUDGET_RUN_MAX_CALLS=0
BUDGET_RUN_MAX_TOKENS=0
BUDGET_RUN_MAX_COST=0
# 固定窗口：窗口内全部模型调用（状态持久化在 DATABASE_PATH，重启不重置）
BUDGET_WINDOW_SECONDS=3600
BUDGET_WINDOW_MAX_CALLS=0
BUDGET_WINDOW_MAX_TOKENS=0
BUDGET_WINDOW_MAX_COST=0
# 成本上限的币种；留空则从 LLM_PRICING_JSON 推导（价格表只有一种
# 币种时）。价格表含多种币种又设置了成本上限时，启动会明确报错，
# 必须用 BUDGET_CURRENCY 指定币种；其他币种的成本对预算按未知处理，
# 不会跨币种直接相加。
BUDGET_CURRENCY=
BUDGET_UNKNOWN_TOKEN_POLICY=reject
BUDGET_UNKNOWN_COST_POLICY=reject
```

执行语义（token/成本只能在服务商响应后才知道，因此在调用边界执行）：

- **次数**在联系服务商之前预留：超限的调用根本不会发给服务商，
  也不记入 `GET /usage` 的服务商调用统计，只计入预算的
  `rejected_calls`。
- **token/成本**调用前先查累计是否已达上限（已达则拒绝），调用后
  按服务商上报用量结算；结算后超过上限则中止该调用、丢弃结果并
  返回超限错误（该调用真实发生过，仍记入用量统计）。上限为包含
  边界：恰好等于上限允许，下一次调用被拒绝。单次大调用或并发
  调用同时结算可能使累计超出上限至多一次调用的用量，守卫无法
  中断 已发出的服务商请求。
- **未知用量不假装计入**：设置了 token 上限但服务商未上报用量，
  或设置了成本上限但成本算不出（未配置价格、未上报 token 明细、
  币种不一致）时，该调用仍计入次数上限，并在预算状态中计入
  `unknown_token_calls` / `unknown_cost_calls`。处理方式由
  `BUDGET_UNKNOWN_TOKEN_POLICY` / `BUDGET_UNKNOWN_COST_POLICY`
  明确配置：`reject`（默认）fail-closed——未配置价格这种可提前
  知道的情形在调用前就拒绝，其余在调用后中止；`allow` 则放行，
  此时上限只约束**已知**部分，不是实际支出的硬上限。Mock 模式
  不上报 token，因此给 Mock 设置 token/成本上限且保持 `reject`
  会拒绝所有模型调用，这是预期行为而非故障。
- 服务商调用失败/超时同样计入次数，其 token/成本按未知计数
  （失败调用上游仍可能计费），原始错误照常返回，不被预算错误掩盖。
- 超限返回 `429`，与限流的 `429` 可区分：响应体为
  `{"detail": {"code": "budget_exceeded", "scope": "run|window",
  "resource": "calls|tokens|cost|unknown_tokens|unknown_cost",
  "limit": ..., "used": ..., "message": ...}}`，窗口超限另带
  `Retry-After` 头。非法预算配置（负数、非有限成本、未知策略值、
  窗口秒数非正等）在启动时明确报错。
- 审计事件写 logger `neural_lab.budget.audit`（Agent 内另有
  `budget_exceeded` 事件），单行 JSON，只含作用域、资源、限额、
  已用量、provider/模型与 prompt 长度，不含 prompt/响应原文或密钥。
  当前限额与窗口用量（含未知计数）见 `GET /usage` 的 `budget` 段。
- **窗口状态持久化**：窗口起始时间、次数/token/已知成本计数、未知计数与
  `rejected_calls` 存入 `DATABASE_PATH` 的 SQLite（单行表），重启后恢复，
  窗口在停机期间到期则启动时滚动清零；单次运行作用域是瞬态的，不持久化。
  持久化模式下窗口按墙钟锚定（墙钟回拨只会延长窗口、不会提前重置），重启
  时改 `BUDGET_WINDOW_SECONDS` 会按新长度对已存起始时间判定到期。共享同一
  数据库文件的实例共享同一窗口：每次预留/结算/查询都在
  `BEGIN IMMEDIATE` 事务内重读并写回状态（WAL + 30 秒 busy timeout），
  次数预留的检查与自增对其他实例/进程原子，不会并发超限；不同数据库
  文件（或 `:memory:`）不共享，这不是分布式预算服务。落库失败会明确报错
  而不是静默放行（预留无法持久化时调用不会发给服务商）。`budget.persistent`
  标明是否落库。旧数据库升级只是新增两张表，不动已有记忆/知识数据。

### Agent

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"task":"计算 12 * 8"}'
```

Agent 当前开放五个受限工具，全部无副作用、确定性执行，不会执行任意系统命令，
工具参数上限 10000 字符，超时/审计脱敏/预算语义对所有工具一致：

- `calculator`：受限算术表达式（任务写法 `计算 12 * 8`）。
- `knowledge_search`：知识库检索（`搜索知识库 ...`）。
- `text_stats`：文本字符/词/行/CJK 字符计数，返回 JSON 且不回显原文
  （`统计文本：...` / `text stats: ...`）。
- `unit_convert`：长度（mm/cm/m/km/in/ft/yd/mi）、质量（g/kg/oz/lb）与
  温度（C/F/K，拒绝低于绝对零度）换算，跨量纲与未知单位拒绝
  （`换算 12 km to m` / `convert 100 C to F`；链式任务中请用 `to`/`转`，
  `->` 是链分隔符）。
- `date_diff`：`YYYY-MM-DD to YYYY-MM-DD` 返回相差天数，或
  `YYYY-MM-DD + N days` 返回偏移后日期（N 上限 36600）
  （`日期差 ...` / `date diff: ...`）。

每次运行先生成结构化计划（步骤列表，含类型、工具、参数、依赖、状态、结果、错误与耗时），
校验通过（工具在白名单内、参数非空、步骤 id 不重复、依赖只指向更早的步骤等）后才逐步执行；
响应在原有 `task`/`plan`/`tool`/`result` 之外附带 `steps` 明细（`plan`/`tool` 仍为第一步的
说明与工具，`result` 为最后一步的结果，单步请求与响应形状不变）。

多步工具链有两种写法。其一，在 `task` 中用 ` -> `（两侧带空格，或 ` → `）连接多个子任务，
每段按原有规则规划为 `step-1`、`step-2`……，用 `{{step-N.result}}` 把前一步结果代入后一步
参数（引用即声明依赖）：

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"task":"计算 12 * 8 -> 计算 {{step-1.result}} + 4"}'
# result 为 "100"；第二步 resolved_argument 为 "96 + 4"
```

其二，在请求体中显式给出 `steps`（每步含 `kind`、`argument`，可选 `step_id`、`tool`、
`depends_on`、`depends_on_any`、`condition`、`parallel_group`、`explanation`；`task` 仍为
计划标签）。引用了某步结果就必须在 `depends_on` 或 `depends_on_any` 中声明该步，
未知/向前/自依赖、重复依赖与格式错误的结果引用都在执行前被拒绝（`400`）。

并行与条件分支（仅显式 `steps`）：连续步骤共享同一 `parallel_group` 时并发执行，
不带组的步骤保持原有顺序执行，旧计划行为不变；组内步骤不能互相依赖或以组内结果为
条件，组名重复出现必须连续排列。`condition`（`{step_id, operator, value}`，条件步
必须在 `depends_on` 中声明）按固定运算符集（`equals`/`not_equals`/`contains`/
`not_contains`/`gt`/`gte`/`lt`/`lte`/`is_empty`/`is_not_empty`，不求值任意表达式）
决定分支：不匹配的步骤标为 `skipped`（`skip_reason="condition_not_met"`）但不中止
运行；依赖被跳过步骤的后续步同样跳过（`dependency_skipped`），而 `depends_on_any`
汇合步只要所列步骤至少一个成功即执行，引用未走分支的结果代入为空字符串。运行
`result` 为按列出顺序最后一个成功步骤的结果（全部成功时与原来「最后一步」一致）。

```bash
curl -X POST http://127.0.0.1:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"task":"并行加分支","steps":[
    {"step_id":"a","kind":"tool","tool":"calculator","argument":"12 * 8","parallel_group":"g"},
    {"step_id":"b","kind":"tool","tool":"calculator","argument":"1 + 1","parallel_group":"g"},
    {"step_id":"big","kind":"tool","tool":"calculator","argument":"{{a.result}} + 4",
     "depends_on":["a"],"condition":{"step_id":"a","operator":"gt","value":"50"}},
    {"step_id":"small","kind":"tool","tool":"calculator","argument":"{{a.result}} + 1",
     "depends_on":["a"],"condition":{"step_id":"a","operator":"lte","value":"50"}}]}'
# a、b 并发；big 执行（result 为 "100"），small 跳过（condition_not_met）
```

步骤默认按顺序执行；任一步失败、超时或超预算即中止整次运行，后续步骤标为 `skipped`
且不执行，并行组内首个失败会取消仍在运行的兄弟步（模型调用可取消，工具线程无法
强杀、可能后台完成，与超时语义一致），已完成的兄弟步保留真实状态，抛出的异常由
列出顺序中第一个失败步决定。原有错误契约不变（超时 `504`、预算 `429`、校验/工具
错误 `400`）。单次计划步数上限由
`AGENT_MAX_STEPS` 配置（默认 20，硬上限 20），超限在任何工具/模型调用前拒绝。全部模型步
共享同一次运行的调用预算，未知 token/成本仍按预算的 fail-closed 语义处理，绝不按零计入。

每步有独立超时：工具步默认 10 秒（`AGENT_TOOL_TIMEOUT_SECONDS`）、模型步默认 60 秒
（`AGENT_MODEL_TIMEOUT_SECONDS`），超时返回 `504`。若希望模型超时先以 `504`
呈现而非服务商 HTTP 错误，把 `AGENT_MODEL_TIMEOUT_SECONDS` 设得小于
`LLM_TIMEOUT_SECONDS`。执行过程写结构化审计日志（logger
`neural_lab.agent.audit`，单行 JSON）：参数（代入上一步结果后的实际参数同样处理）经脱敏并截断，
结果只记长度，中止时另记 `run_aborted`（失败步骤与被跳过步骤 id），不记录密钥或完整敏感参数。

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

### 多用户认证（可选）

`API_USERS_JSON` 给每个用户一把独立密钥（JSON 对象：用户名 -> 密钥），
单密钥 `API_KEY` 继续可用、对应用户 `default`；两者都未配置时为本地
模式（用户 `local`，不启用认证）：

```bash
API_USERS_JSON='{"alice": "<alice 的长随机密钥>", "bob": "<bob 的长随机密钥>"}'
# 不想在配置里放明文密钥时可用预哈希形式（sha256 十六进制摘要）：
API_USERS_JSON='{"alice": {"sha256": "<密钥的 sha256 摘要>"}}'
```

服务只保存密钥的 SHA-256 摘要并以常量时间比较，明文密钥不落库、
不进日志、不出现在任何 API 响应中；配置不合法（重复密钥、非法
用户名、与 `default` 冲突等）在启动时报错。每个用户的用量记录
（`GET /usage` 只返回本人数据）与预算固定窗口相互隔离，审计日志
带 `user_id` 归属。旧数据库自动迁移：既有记录与窗口归 `local` 用户。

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

1. Embedding 融合已完成（离线哈希子词向量默认开启、OpenAI-compatible 真实模型可选接入、纯 TF-IDF 可恢复）；下一步用真实语料与真实 Embedding 模型做对照评测。
2. 文档更新/删除与重复提交去重已完成（标题为文档标识）；规模需要时再评估专用向量数据库。
3. Agent 结构化计划、超时、审计日志、调用预算（单次运行 + 固定窗口的次数/token/成本上限）、多步规划与并行组/条件分支已完成；预算窗口已持久化到 SQLite 且同库多实例共享；多用户认证已完成（独立密钥、用量/预算按用户隔离）；Embedding 融合已完成（见 RAG 一节）。
4. API Key 认证、速率限制与 Docker 非 root/healthcheck 部署配置已完成；流式输出与多用户认证已完成。
5. 设计离线评测集，比较检索命中率、答案相关性与延迟。
6. Provider 成本/延迟记录已完成（`GET /usage`，成本需配置 `LLM_PRICING_JSON` 真实价格）；记录已持久化到 SQLite（有界保留）；已按用户隔离汇总；后续可做按会话维度。

## License

MIT，详见 `LICENSE`。
