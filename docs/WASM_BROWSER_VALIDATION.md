# WASM 真实浏览器验证记录（2026-12-27）

此前状态：WASM 演示页只验证了共享 `search.js` 逻辑与 WASM
导出函数（Node），未在真实浏览器中自动验证渲染与交互。
本次补齐。

## 方法

- 浏览器：headless Chromium 161.0.8219.4（Playwright
  chromium-headless-shell），真实浏览器引擎，非 Node 模拟。
- 服务：`python3 -m http.server --directory polyglot-lab`，
  打开 `/web/`，等待状态行出现「打分器」，再逐条填入查询、
  点击搜索按钮、读取结果列表；同时收集 pageerror 与
  console error。
- `cpp/engine.wasm` 为本地构建产物（421 字节），不在仓库内；
  本次验证的是页面 + 本地构建 wasm 的组合。克隆仓库后需先
  `make -C polyglot-lab/cpp wasm` 构建。

## 结果

- 状态行：`打分器：C++ WebAssembly（cpp/engine.wasm）`
  ——确认走的是 WASM 打分器，不是 JS fallback。
- 页面错误：无（pageerror 与 console error 均为空）。
- 黄金查询 top-1 全部正确：

| 查询 | top-1 | 分数 |
|---|---|---|
| 浏览器中运行 C++ | wasm · WebAssembly | 26.072023 |
| BM25 如何排序 | bm25 · BM25 排序 | 13.933121 |
| 检索增强生成为什么能减少幻觉 | rag · 检索增强生成 | 40.542349 |
| Rust 内存安全 | rust · Rust 性能 | 17.768258 |

## 边界

- headless Chromium 是真实浏览器引擎，但不等同于桌面版
  Chrome/Firefox/Safari 的人工体验验证；其他浏览器未测。
- wasm 构建工具链（clang++ wasm32）本次未重跑，用的既有
  本地构建产物；CI 仍不构建 wasm。
