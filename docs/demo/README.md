# 演示产物（真实输出，非浏览器截图）

![NEURAL-LAB 演示终端输出](demo-output.svg)

上图是 [`demo-transcript.txt`](demo-transcript.txt) 的终端式渲染，
内容是脚本真实运行现有演示后捕获的输出，不是浏览器/GUI 截图，
也不冒充截图。生成环境没有可用浏览器，因此 WASM 演示页
（`polyglot-lab/web/`）未做页面渲染截图；这一点在 transcript 里
同样如实标注。

## 捕获了什么

`scripts/capture_demo.py` 离线运行（无 API Key、无网络）：

1. Embedding 对照脚手架在内置合成数据集上的真实报告
   （`python -m evaluation.embedding_benchmark --dataset
   evaluation/data/embedding_synthetic.json`）。合成小样本只验证
   机制，数字不能推广为检索质量结论；`hashing` 是离线子词向量，
   不是神经语义模型。
2. Polyglot BM25 Python 参考引擎对黄金查询
   （`polyglot-lab/data/queries.tsv`，与浏览器演示页同一语料/查询）
   的真实排名与分数，并核对 top-1。
3. 若本地已构建 `polyglot-lab/cpp/engine.wasm`，再跑
   `node polyglot-lab/cpp/wasm_test.mjs` 并记录其真实输出；
   未构建时 transcript 明确写「未 exercised」，不暗示跑过 WASM。

## 复现

```bash
pip install -r requirements.txt
# 可选：构建 WASM 打分器（需要 clang++ 的 wasm32 目标）
make -C polyglot-lab/cpp wasm
python scripts/capture_demo.py --date <YYYY-MM-DD> --commit <base-sha>
```

产物为 UTF-8 文本（`.txt` + `.svg`），可提交、可 diff；重跑后
除日期/commit 行与 WASM 是否构建外，输出应一致。

## 真浏览器截图（待人工补）

在有浏览器的机器上：

```bash
make -C polyglot-lab/cpp wasm
node polyglot-lab/cpp/wasm_test.mjs
python3 -m http.server 8000 --directory polyglot-lab
# 浏览器打开 http://localhost:8000/web/ ，确认顶部标明
# “C++ WebAssembly（cpp/engine.wasm）”后再截图；
# 若显示 JavaScript fallback，截图说明必须如实标注 fallback。
```

截图文件（二进制 PNG）不经文本快照通道提交；补图时请直接在
GitHub 网页或本地 git 中添加，并注明构建与页面标注状态。
