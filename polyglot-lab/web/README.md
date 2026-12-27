# WASM 浏览器搜索演示

在浏览器里跑 Polyglot BM25：分词、索引与排名在 JavaScript
（[`search.js`](search.js)，与 `spec/SPEC.md` 完全一致），每词打分调用
C++ 编译的 WebAssembly 导出函数 `bm25_term_score`（`../cpp/engine.wasm`）。
语料直接读取共享的 `../data/corpus.tsv`，没有第二份语料副本。

## 构建与运行

```bash
# 1. 构建 WASM（需要 clang++ 的 wasm32 目标；CXX_WASM 可指向具体路径）
make -C polyglot-lab/cpp wasm
node polyglot-lab/cpp/wasm_test.mjs   # 先验证导出函数

# 2. 通过 HTTP 打开演示页（fetch 读语料与 wasm，file:// 不行）
python3 -m http.server 8000 --directory polyglot-lab
# 浏览器打开 http://localhost:8000/web/
```

页面顶部会标明实际打分器：加载成功显示
“C++ WebAssembly（cpp/engine.wasm）”；加载失败则明确显示
“JavaScript fallback”及原因，公式相同但不冒充 WASM。

## 一致性验证

`tests/test_wasm_demo.py`（仓库根目录 pytest 套件的一部分）：

- Node 运行 `search.js` 对 `data/queries.tsv` 全部黄金查询，
  与 Python 参考实现 `python/engine.py` 比对完整排名与分数（容差 1e-9），
  并断言每条查询的 top-1 与黄金集一致；
- 若 `cpp/engine.wasm` 已构建，再用 WASM 打分器重跑同一组查询，
  与 JS 打分器逐项比对；未构建时该项跳过（CI 不构建 wasm，
  构建与验证命令如上，需本地 clang++）。

2026-12-27 已在真实浏览器（headless Chromium 161）自动验证页面
渲染与交互：状态行显示「C++ WebAssembly（cpp/engine.wasm）」，
4 条黄金查询 top-1 全对、无页面错误。细节见
`docs/WASM_BROWSER_VALIDATION.md`。注意 `engine.wasm` 是本地构建
产物、不在仓库内，克隆后需先按上文构建。
