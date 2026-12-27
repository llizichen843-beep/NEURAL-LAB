# 版本标签 / Release 准备（未打标签，待拍板）

状态（2026-12-25 核查）：仓库尚无任何 tag、无任何 Release，
也没有既定的标签命名规范。本文只做准备，不擅自打标签或发
Release；版本号与是否发布由仓库所有者拍板。当前自动化通道
（GitHub MCP 工具目录）只有 `list_tags` / `list_releases` 等
读取工具，没有创建 tag/Release 的工具，因此即使拍板也要走
下面的本地 git / GitHub 网页步骤。

## 建议版本号：v0.1.0

理由：

- `app/main.py` 中 FastAPI 应用版本与 `/health` 返回的
  `version` 已经是 `0.1.0`，首个标签与之对齐最少歧义。
- 项目定位是「可运行的教学型 MVP」（见 README），`0.x` 如实
  表达 API 仍可变，不冒充 1.0 稳定承诺。
- 命名规范建议自此固定：`vMAJOR.MINOR.PATCH`（SemVer）；
  破坏性 API 变更升 MINOR（0.x 阶段），新功能升 MINOR，
  修复升 PATCH；预发布用 `v0.2.0-rc.1` 这类后缀。

若所有者更想把首版定为 `v1.0.0` 或先发 `v0.1.0-rc.1`，
只需改下面命令中的版本号，其余步骤不变。

## 建议的 Release 说明草稿

标题：`NEURAL-LAB v0.1.0 — 教学型 AI 研究平台 MVP`

包含（截至 main `a4dc81b`，PR #1–#20）：

- FastAPI 服务：Mock Provider 开箱即用，可选 OpenAI-compatible
  Chat Completions；对话记忆（SQLite）。
- RAG：切块、TF-IDF + Embedding 融合检索（默认离线哈希子词
  向量，可切真实 Embedding 或纯 TF-IDF）、引用来源、文档
  更新/删除/去重、知识库持久化。
- Agent：结构化计划、多步工具链（依赖、并行组、条件分支、
  超时、审计）、白名单工具（含文本统计、单位换算、日期差）。
- 认证与治理：API Key、多用户隔离、限流、调用记录、调用预算
  （单次运行 + 固定窗口，持久化）。
- 评测：文本/检索指标、`POST /evaluate`、Embedding 对照脚手架
  （合成数据集 + 真实语料指南）。
- Polyglot Lab：五语言 BM25 一致性实验、Go 并发索引、WASM
  浏览器搜索演示页（JS/WASM/Python 一致性测试）。
- 演示产物：`docs/demo/` 真实终端输出捕获（非浏览器截图）。

已知限制（如实写进 Release，避免过度承诺）：

- 默认 Mock Provider；真实 Embedding 已于 2026-12-27 对本地真实
  神经模型端点验证（见 `docs/EMBEDDING_REAL_VALIDATION.md`），
  商业 API 服务的配额/限流/计费仍未验证。
- Embedding 对照的内置数据是合成小样本，数字不构成检索质量
  结论；`hashing` 不是神经语义模型。
- WASM 演示页已于 2026-12-27 在真实浏览器（headless Chromium）
  自动验证渲染与交互（见 `docs/WASM_BROWSER_VALIDATION.md`）；
  `engine.wasm` 为本地构建产物、不在仓库内。
- 限流状态在进程内，适用于单实例部署。

## 打标签与发 Release 的步骤（拍板后执行）

前置：确认要打标签的 commit（建议当时最新 `main`，且 CI 为
success、全套 `pytest -q` 通过）。

本地 git（需要对仓库的 push 权限与已配置的凭据）：

```bash
git fetch origin
git checkout main
git pull --ff-only
git tag -a v0.1.0 -m "NEURAL-LAB v0.1.0"
git push origin v0.1.0
```

然后在 GitHub 网页：仓库 → Releases → Draft a new release →
Choose a tag 选 `v0.1.0` → 标题与说明粘贴上节草稿（按最终
commit 更新）→ 确认不是 draft/prerelease（或按拍板勾选）→
Publish release。

若本地装有 GitHub CLI 且已登录，也可：

```bash
gh release create v0.1.0 --title "NEURAL-LAB v0.1.0 — 教学型 AI 研究平台 MVP" \
  --notes-file <release-notes.md>
```

发布后回读验证：Releases 页出现 `v0.1.0`、tag 指向预期
commit、说明中的限制条款完整，再把链接记回工作日志。

## 待拍板项

1. 版本号：`v0.1.0`（建议）/ `v0.1.0-rc.1` / `v1.0.0` / 其他。
2. 打标签的 commit：当前 `main`，还是等下一批功能合并后。
3. 是否同时补真浏览器截图（见 `docs/demo/README.md`）再发。
