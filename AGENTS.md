# AGENTS.md — blog-zh (`feat/astro-ai`)

## 项目概览

`blog-zh` 是 Astro 6 + astro-pure 1.4.9 博客。本分支 `feat/astro-ai` 集成同源 Cloudflare Worker AI 能力（TL;DR、问作者、问博客、分享文案、原地翻译、划词解释、代码解释、测一测、接下来阅读、首页读者方向推荐、frontmatter `ai` 开关与 `takeaways`、写作脚本 `ai:meta`/`ai:alt`），前端/Worker 逻辑与插件仓库 `astro-pure-ai` 保持同步；生产 `main` 保持基线不动，只推 `feat/astro-ai` 部署 staging。

## 关键目录

- `src/ai.config.ts`、`src/scripts/ai.ts`、`src/components/ai/*.astro`：与插件仓库同名文件保持一致（除站点名/作者等站点默认值外）。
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
- 写作脚本手动运行，缓存 `.ai-cache/` 不含 key；`ai:alt` 会把本地图片 data URL 发给配置上游，确认端点可信。

## 工作流与约定

- 不修改/推送 `main`，不强推；推送 `feat/astro-ai` 触发 `.forgejo/workflows/deploy-staging.yml`。
- 保持中文 UI、astro-pure 主题样式变量、现有 DOM 选择器与 data 属性（见插件 AGENTS.md / README）。
- 修改共享文件后与 `astro-pure-ai` 副本同步并 `diff -q`；站点特异文件（`content.config.ts`/`BlogPost.astro`/`index.astro`）仅在本仓库更新。
- 构建验证：`npx --yes pnpm@10 build`（astro-pure check + astro check + astro build，需 0 error/0 warning；hints 可忽略）。
- 单测（无 key）：
  ```bash
  node --experimental-strip-types scripts/config-unit-test.mjs
  node --experimental-strip-types scripts/worker-unit-test.mjs
  node --experimental-strip-types scripts/ai-client-unit-test.mjs
  node scripts/ai-scripts-unit-test.mjs
  ```
- staging 验证用 `https://blog-zh-ai-staging.x7o.workers.dev`（沙箱可 `curl --resolve ...:80:104.21.3.150 http://...`）；证据放仓库外的 evidence 目录（按 run 编号归档），确保无 key。
