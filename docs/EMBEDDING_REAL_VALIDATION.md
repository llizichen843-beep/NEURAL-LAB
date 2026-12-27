# 真实 Embedding 验证记录（2026-12-27）

此前状态：`openai_compatible` provider 只有 mock-transport 测试，
未对真实模型/服务验证。本次用真实神经模型实跑，结论与边界如下。

## 方法

- 模型：`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
  （384 维，多语言），经 fastembed（ONNX）本地推理，包装为本地
  OpenAI 兼容 `POST /v1/embeddings` 端点（127.0.0.1）。
- 走仓库自己的代码路径：`evaluation.embedding_benchmark
  --providers tfidf,hashing,openai_compatible`，`EMBEDDING_BASE_URL`
  指向本地端点。不是绕过 provider 直接算向量。
- 冒烟：中英同义句「向量检索排序」/「vector search ranking」
  余弦相似度 0.4877，维度 384/384。
- 数据集一：仓库自带合成集 `evaluation/data/embedding_synthetic.json`
  （8 文档 / 6 用例）。
- 数据集二：本次新增改写探针 `evaluation/data/embedding_paraphrase.json`
  （同 8 文档，6 条刻意避开词面重叠的改写查询，中英混合）。

## 结果（top_k=3，embedding_weight=0.5）

合成集：

| provider | recall@3 | MRR | hit_rate |
|---|---|---|---|
| tfidf | 0.3333 | 0.3333 | 0.3333 |
| hashing | 1.0000 | 1.0000 | 1.0000 |
| openai_compatible（真实模型） | 1.0000 | 1.0000 | 1.0000 |

改写探针（无词面重叠）：

| provider | recall@3 | MRR | hit_rate |
|---|---|---|---|
| tfidf | 0.3333 | 0.3333 | 0.3333 |
| hashing | 0.6667 | 0.6667 | 0.6667 |
| openai_compatible（真实模型） | 1.0000 | 0.9167 | 1.0000 |

## 结论与边界

- provider 代码路径对真实模型端点可用：请求、鉴权头、index 排序、
  维度校验均实跑通过。
- 改写探针上真实语义模型明显优于哈希子词向量（recall 1.0 对
  0.667），与「hashing 不是语义模型」的既有标注一致。
- 样本极小（8 文档 / 6 查询），只证明机制与方向，不能推广为
  检索质量结论；真实语料结论仍须以真实数据集复跑为准。
- 本次是本地模型端点，未验证任何商业 API 服务的配额、限流与
  计费行为。

## 验证中发现并修复的 bug

环境代理变量畸形时，httpx 在构造 Client 阶段抛
`httpx.InvalidURL`，它不是 `httpx.HTTPError` 子类，原代码只捕获
后者，导致原始 traceback 逃逸。已改为同时捕获并转
`EmbeddingError`（不泄漏 key），含回归测试
`test_openai_compatible_embedder_invalid_url_is_embedding_error`。
