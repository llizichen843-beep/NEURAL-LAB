# CI 工作流

`polyglot-lab.yml` 是 GitHub Actions 工作流文件，内容已完整写好并随本分支上传。

由于当前 GitHub App 集成没有 `workflows` 权限，直接写入
`.github/workflows/` 会被 GitHub 以 403 拒绝（2026-12-13 实测）。
因此文件暂放在这里。启用方法（二选一）：

1. 仓库所有者在 GitHub 网页上把本文件移动/复制到
   `.github/workflows/polyglot-lab.yml`；或
2. 给 Muse 的 GitHub App 授予 workflows 权限后，由 Muse 补推。

工作流内容：push / PR 时在 Ubuntu 上安装 Python、TypeScript(Bun)、
C++、Go、Rust 五套工具链，运行各语言测试与
`python3 tools/conformance.py --require-all` 跨语言一致性检查，
并验证 C++ WebAssembly 构建。
