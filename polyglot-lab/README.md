# Polyglot Lab：五种语言，同一个检索引擎

这是 NEURAL-LAB 的炫技实验场。主线项目“知索”保持 Python 零依赖、干净可维护；
这里反过来：**同一份 BM25 规格，用 Python、TypeScript、C++（含 WebAssembly）、
Go、Rust 各实现一遍**，再用跨语言一致性测试证明它们给出完全相同的排名。

复杂度不是乱堆的。每个语言都有明确角色，一致性测试是把它们绑在一起的契约：

```mermaid
flowchart TB
    SPEC[spec/SPEC.md<br/>唯一规格：分词 · BM25 · 输出格式]
    SPEC --> PY[Python<br/>参考实现]
    SPEC --> TS[TypeScript<br/>Bun / Node]
    SPEC --> CPP[C++17<br/>原生 + WASM]
    SPEC --> GO[Go<br/>并发友好]
    SPEC --> RS[Rust<br/>所有权与性能]
    PY & TS & CPP & GO & RS --> CONF[tools/conformance.py<br/>排名与分数交叉验证]
    CONF --> BENCH[tools/benchmark.py<br/>端到端延迟对比]
```

## 为什么这样炫技

- **规格先行**：先写 [SPEC.md](spec/SPEC.md)，再写五份实现。分词规则、BM25
  公式、平局处理、输出格式全部钉死，任何一份实现偏离都会被一致性测试抓住。
- **中文分词五次**：汉字单字 + 双字词组，在 C++ 里要手写 UTF-8 解码，
  在 Rust 里用 `char` 迭代，在 Go 里用 `rune`，在 TypeScript 里用展开运算符。
  同一个问题，五种语言的性格一览无余。
- **C++ 双栖**：同一份源码既编译原生 CLI，也编译成 WebAssembly，
  `wasm_test.mjs` 在 Node 里加载并验证导出函数。
- **零第三方依赖**：五份实现全部只用标准库，Rust 不用 serde，
  语料格式因此设计成 TSV 而不是 JSON。

## 运行

```bash
# 跨语言一致性测试（缺工具链的语言会 SKIP，CI 中要求全部通过）
python3 tools/conformance.py

# 性能基准：5000 篇生成文档，端到端 CLI 延迟
python3 tools/benchmark.py

# 单个引擎
python3 python/engine.py data/corpus.tsv "检索增强生成为什么能减少幻觉"
bun run typescript/engine.ts data/corpus.tsv "Rust 内存安全"
make -C cpp engine && ./cpp/engine data/corpus.tsv "浏览器中运行 C++"
make -C cpp wasm && node cpp/wasm_test.mjs
# 浏览器演示（WASM 打分 + JS 分词/索引，见 web/README.md）
python3 -m http.server 8000 --directory .  # 打开 http://localhost:8000/web/
(cd go && go run . ../data/corpus.tsv "goroutine 并发")
# Go 并发索引：与串行构建逐项一致性 + 竞态检测 + 构建基准
(cd go && go test -race ./... && go test -run '^$' -bench BuildIndex -benchmem ./...)
(cd rust && cargo run --release -- ../data/corpus.tsv "静态类型前端")
```

没有本地工具链时可以用 Docker Compose（每个服务一个语言）：

```bash
docker compose run --rm python
docker compose run --rm rust
```

## 目录

```
spec/SPEC.md          唯一规格
data/                 共享语料与黄金查询集
python/ typescript/   各语言实现与测试
cpp/ go/ rust/
web/                  WASM 浏览器搜索演示（search.js 与页面共用逻辑）
tools/conformance.py  跨语言一致性验证
tools/benchmark.py    性能基准
docs/WORK_REPORT.md   工作报告与实测结果
```

## 与主线项目的关系

主线“知索”（my-first-rag 仓库）解决真实问题：本地知识库、引用、拒答、评估。
这里解决另一个问题：**同一算法在不同语言中如何保持行为一致，以及性能差多少**。
两边共享 BM25 与中文分词的核心思想，但代码互不依赖。

## Go 并发索引构建

Go 引擎把语料切成连续分块，worker 池并发分词建索引（每 worker 独立的
docs 与 df，无共享可变状态），再按分块顺序合并，因此结果与串行构建
**逐项一致**（文档顺序、df、平均长度、搜索排名与分数），由
`go/index_test.go` 对 1/2/3/4/8/64/1000 个 worker 锁定，CI 中以
`go test -race` 运行（Python 套件 `tests/test_go_concurrent_index.py`
调用，缺 Go 工具链时跳过）。

基准（`go/index_bench_test.go`，5000 篇合成文档）**机器相关**，只应在
同一台机器上串行/并发对照。2026-12-20 在 4 vCPU 共享机（Go 1.23.4）
实测：串行约 71–73 ms/op、4 worker 并发约 78–85 ms/op，默认 GC 下
**没有测出加速**——每轮约 48 万次分配，瓶颈在分配/GC 而非 CPU；
`GOGC=off` 对照下串行约 101 ms/op、并发约 45 ms/op，说明 CPU 侧可
并行扩展。换机器、语料规模或先做分配优化后应重测，不要把这组数字
当作普遍结论。
