# Embedding 对照脚手架：真实语料接入说明

`evaluation/embedding_benchmark.py` 把 TF-IDF、离线哈希子词向量
（`hashing`）与真实 Embedding 模型（`openai_compatible`）放在
**同一语料、同一用例、同一 top_k** 下并排跑，输出
recall@k / MRR / hit_rate 及相对 TF-IDF 基线的增量。

## 先说清没验证什么

- 仓库自带数据集 `evaluation/data/embedding_synthetic.json`
  （8 篇文档、6 条查询）是**合成小样本**，只证明脚手架与
  词形变体（retrieval↔retriever）机制可运行，数字不能推广为
  检索质量结论。
- `hashing` 是确定性离线子词向量，不是神经语义模型；它赢过
  TF-IDF 不等于真实语义检索赢过 TF-IDF。
- `openai_compatible` 接口已用 mock transport 测试，
  **未对真实服务验证**。真实结论必须用真实语料 + 真实模型
  按下文复跑后才成立。

## 跑合成对照（离线、零配置）

```bash
python -m evaluation.embedding_benchmark \
  --dataset evaluation/data/embedding_synthetic.json \
  --providers tfidf,hashing --top-k 3 \
  --output /tmp/embedding-report.json \
  --markdown-output /tmp/embedding-report.md
```

## 接入真实语料

### 数据格式（二选一）

JSON：

```json
{
  "source": "real: <语料出处与日期，例如内部笔记导出 2026-12-20>",
  "documents": [{"title": "唯一标题", "text": "正文……"}],
  "cases": [{"query": "真实提问", "expected_titles": ["唯一标题"]}]
}
```

JSONL：每行一条，`{"kind":"document","title":…,"text":…}` 或
`{"kind":"case","query":…,"expected_titles":[…]}`。

校验会拒绝：重复标题、空标题/正文/查询、重复 expected、
expected 指向不存在的文档（拼写错误会让所有 variant 在该例
静默得 0、污染增量，所以直接报错而不是跳过）。

### 标注建议（决定结论可不可信）

1. **查询来自真实提问**，不要照着文档原文改写——照抄原文会让
   TF-IDF 虚高，测不出语义/词形差距。
2. 每条查询标注**全部**相关文档，不只标一篇；漏标会把正确
   命中算成错误、压低 recall。
3. 规模上先做到几十篇文档、几十条查询再谈增量；个位数样本
   的 ±0.1 可能只是一条查询的抖动。报告里始终带文档/用例数。
4. 调参（`--embedding-weight`、top_k）用一组用例，汇报结论用
   另一组未参与调参的用例，避免对着测试集调参。
5. 语料含私人内容时只在本地跑，不要把数据集或报告提交进仓库；
   `source` 字段写出处即可，不写正文。

### 跑真实模型三路对照

```bash
export EMBEDDING_BASE_URL="https://<provider>/v1"   # 或复用 LLM_BASE_URL
export EMBEDDING_API_KEY="<key>"                    # 或复用 LLM_API_KEY
export EMBEDDING_MODEL="<embedding-model>"
python -m evaluation.embedding_benchmark \
  --dataset /path/to/real-corpus.json \
  --providers tfidf,hashing,openai_compatible --top-k 3 \
  --output /tmp/embedding-real.json \
  --markdown-output /tmp/embedding-real.md
```

- 缺 `EMBEDDING_MODEL` / key / base_url 时命令以退出码 2 明确
  报错，**不静默回退**到 hashing 或 TF-IDF，报告里不会混入
  冒充真实模型的结果。key 不会出现在报告或错误信息里。
- 真实模型会对每条查询把全部 chunk 重新 embedding（当前
  `TfidfStore` 无向量缓存），语料大时注意调用量与费用；先用
  小子集冒烟，再跑全量。
- 解读增量时同时看三项：recall@k 升但 MRR 降，说明找得到
  但排不靠前；只看 hit_rate 会掩盖多相关文档的漏检。

## 程序化调用

```python
from evaluation.embedding_benchmark import load_dataset, run_comparison, format_markdown

dataset = load_dataset("evaluation/data/embedding_synthetic.json")
report = run_comparison(
    dataset["documents"], dataset["cases"],
    providers=["tfidf", "hashing"], top_k=3, source=dataset["source"],
)
print(format_markdown(report))
```
