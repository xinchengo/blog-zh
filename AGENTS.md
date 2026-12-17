# AGENTS.md — blog-zh (`feat/astro-ai`)

## 项目概览

`blog-zh` 是 Astro 6 + astro-pure 1.4.9 博客。本分支 `feat/astro-ai` 集成同源 Cloudflare Worker AI 能力（TL;DR、问作者、问博客、分享文案、原地翻译、划词解释、代码解释、测一测、接下来阅读、首页读者方向推荐、frontmatter `ai` 开关与 `takeaways`、写作脚本 `ai:meta`/`ai:alt`），前端/Worker 逻辑与插件仓库 `astro-pure-ai` 保持同步；生产 `main` 保持基线不动，只推 `feat/astro-ai` 部署 staging。当前包含模型选择（`defaultModel: deepseek-flash`，`models` 收敛为 `deepseek-flash`/`qwen-flash`/`glm-5.3-flash`，配合 `AI_ALLOWED_MODELS` 白名单与 `localStorage ai:model`、跨标签页 `storage` 同步）、统一 localStorage 缓存（`pai:cache:v1:`）、12000 字符且每批 ≤60 块的翻译批次、翻译有限并发（`translateConcurrency` 默认 2，可配置夹取 1..4）、SVG/媒体占位符遮罩、`finish_reason: length`→`upstream_truncated`、可重试错误二分与瞬断同批重试、ReadNext/ReaderFit/Quiz 布局修复与 TOC 滚动高亮修复。

## 关键目录

- `src/ai.config.ts`、`src/scripts/ai.ts`、`src/components/ai/*.astro`：与插件仓库同名文件保持一致（除站点名/作者、`defaultModel`/`models` 等站点默认值外）；含模型下拉、统一缓存、逐块快照/`refreshToc`、`rewriteBlocks` 遮罩/60 块上限/有限并发（默认 2）/二分与瞬断重试。
- `src/content.config.ts`：blog schema 的 `ai`（tldr/askAuthor/translate/quiz/readNext）与 `takeaways`。
- `src/layouts/BlogPost.astro`：挂载 `PostAiTools`（header）、`takeaways`、`Quiz`/`ReadNext`/`CodeExplain`/`ExplainSelection`（bottom slot）。
- `src/pages/index.astro`：首页 `<Section title='AI 推荐'><ReaderFit /></Section>`。
- `worker/index.ts`：同源 Worker；`wrangler.jsonc`（生产 `blog-zh`）、`wrangler.staging.jsonc`（`blog-zh-ai-staging`，`the-llm-api` VPC Service，`deepseek-flash`）。
- `scripts/`：`lib.mjs`、`ai-meta.mjs`、`ai-alt.mjs`、单测与浏览器冒烟脚本。
- `AI_INTEGRATION.md`、`docs/AI_GO_LIVE.md`：集成说明与上线手册；更新功能/限制/run 号时同步。

## 安全红线

- 绝不读取/打印/提交 secret 值（`.env`/`.dev.vars`、`OPENAI_API_KEY`、Forgejo/Cloudflare token）。真实 key 只放未提交 `.dev.vars`/`.env` 或 Worker secret；文档/证据/日志不得含 key 或上游错误 body。
- 浏览器只访问同源 `/api/ai/chat`；Worker 返回固定错误码/文案，不转发上游 body/key/Authorization。
- `.gitignore` 保持忽略 `.dev.vars`、`.dev.vars.*`（保留 `!.dev.vars.example`）、`.env`、`.ai-cache/`。
- 模型输出用安全 DOM API 渲染；翻译写回前经 `sanitizeHtml`，失败/切回原文时 `restoreBlocks` 恢复并派发 `ai:content-restored`；推荐链接只保留同源 path。
- 前端缓存只存成功且校验通过的结果到 `localStorage` `pai:cache:v1:`（版本化信封/TTL 7 天/最多 80 条），键含 task/version/有效模型/选项 hash/内容 hash+长度，不含原文；错误/中止/对话/空推荐不缓存，不保存密钥；模型由 `AI_ALLOWED_MODELS` 白名单校验，非法回退 `OPENAI_MODEL`。
- 写作脚本手动运行，缓存 `.ai-cache/` 不含 key；`ai:alt` 会把本地图片 data URL 发给配置上游，确认端点可信。

## 工作流与约定

- 不修改/推送 `main`，不强推；推送 `feat/astro-ai` 触发 `.forgejo/workflows/deploy-staging.yml`。
- 保持中文 UI、astro-pure 主题样式变量、现有 DOM 选择器与 data 属性（见插件 AGENTS.md / README）。
- 修改共享文件后与 `astro-pure-ai` 副本同步并 `diff -q`；站点特异文件（`content.config.ts`/`BlogPost.astro`/`index.astro`）仅在本仓库更新。
- 构建验证：`npx --yes pnpm@10 build`（astro-pure check + astro check + astro build，需 0 error/0 warning；hints 可忽略）。
- 单测（无 key，共 84 项：config 5 + worker 35 + client 34 + scripts 10）：
  ```bash
  node --experimental-strip-types scripts/config-unit-test.mjs
  node --experimental-strip-types scripts/worker-unit-test.mjs
  node --experimental-strip-types scripts/ai-client-unit-test.mjs
  node scripts/ai-scripts-unit-test.mjs
  ```
- Worker 限制：body 96KB、prompt 2000、input 48000、system 4000、history 8×4000、`maxTokens` 64..16384（默认 400）；`finish_reason` 为 `length`/`max_tokens`/`max_output_tokens` 时返回 `upstream_truncated`（SSE 不发 `done`，非流式 502），不把空/截断内容当成功；翻译批次 `translateBatchChars` 默认 12000（夹取 500..20000）且每批最多 60 块，`translateConcurrency` 默认 2（组件 `data-translate-concurrency` 透传，前端夹取 1..4），`maxTokens.translate` 默认 8000；SVG/媒体 HTML 用 `<span data-pai-keep="N"></span>` 遮罩（丢失占位符保留原块），可重试错误递归二分，`upstream_unreachable`/`upstream_error` 同批最多 3 次尝试（500ms），翻译缓存 version=3。
- 翻译并发：worker pool 有限并发调度各批，结果按原 block 引用写回保持 DOM 顺序，进度 `done/total` 单调递增；任一 batch 致命错误时中止 in-flight、停止调度并保留原块；外部 abort（切回原文/切换语言）取消全部在途批次；瞬断重试、二分重试与逐批缓存均在并发批次内独立生效。
- 重试覆盖：`ask()` 与 Worker 不做自动重试（Worker 429 带 `Retry-After: 60`）；翻译 `rewriteBlocks` 有瞬断同批 3 次 + 可重试错误多块二分，失败由 UI 恢复原文并显示错误（重新选择语言可再试）；TLDR/问作者/分享/问博客失败或停止后显示「重试」按钮且不重复用户消息；代码解释失败后按钮变「重试」重跑同一代码；划词解释需重新选中文案/点解释；Quiz/ReadNext/ReaderFit 失败后按钮重新启用可再次提交；模型输出缓存只写成功结果。
- staging 验证用 `https://blog-zh-ai-staging.x7o.workers.dev`（沙箱可 `curl --resolve ...:80:104.21.3.150 http://...`）；证据放仓库外的 evidence 目录（按 run 编号归档），确保无 key。整篇翻译验证要点：`/blog/storage-protocols/` 应为 4 批（60/60/60/7 块）、全部 200 且 `done` 非空、最多 2 批并发重叠、TOC 15 项全部 connected、滚动高亮在翻译/恢复后均匹配、二次翻译 0 请求；模型下拉/`ai:model` 持久化/跨标签页同步/非法回退与直接 API 白名单回退（仅 3 个模型，`glm-5.3-flash` 可选中，已移除模型回退 `deepseek-flash`）。
