# AGENTS.md — blog-zh (`feat/astro-ai`)

## 项目概览

`blog-zh` 是 Astro 6 + astro-pure 1.4.9 博客。本分支 `feat/astro-ai` 集成同源 Cloudflare Worker AI 能力（TL;DR、问作者、问博客、分享文案、划词解释（支持 MathJax 公式）、代码解释、测一测、接下来阅读、首页读者方向推荐、frontmatter `ai` 开关与 `takeaways`、写作脚本 `ai:meta`/`ai:alt`），前端/Worker 逻辑与插件仓库 `astro-pure-ai` 保持同步；生产 `main` 保持基线不动，只推 `feat/astro-ai` 部署 staging。不包含原地语言重写功能。当前包含模型选择（`defaultModel: deepseek-flash`，`models` 为 `deepseek-flash`/`qwen-flash`/`glm-5.3-flash`，配合 `AI_ALLOWED_MODELS` 白名单与 `localStorage ai:model`、跨标签页 `storage` 同步；下拉旁有「此设置全局生效」可访问 tooltip）、统一 localStorage 缓存（`pai:cache:v1:`）、`ask()` 统一有限自动重试与各组件错误态/手动重试、MathJax 公式划词解释、Worker 审计加固（body ≤512KB、默认超时 120s 且区分非流式总超时与 SSE 空闲超时、JSON/SSE 解析加固、VPC binding、限流）。

## 关键目录

- `src/ai.config.ts`、`src/scripts/ai.ts`、`src/components/ai/*.astro`：与插件仓库同名文件保持一致（除站点名/作者、`defaultModel`/`models` 等站点默认值外）；含模型下拉与 tooltip、统一缓存、`ask()` 自动重试、组件错误态/手动重试、MathJax 公式选择提取。
- `src/content.config.ts`：blog schema 的 `ai`（`tldr`/`askAuthor`/`quiz`/`readNext`）与 `takeaways`。
- `src/layouts/BlogPost.astro`：挂载 `PostAiTools`（header）、`takeaways`、`Quiz`/`ReadNext`/`CodeExplain`/`ExplainSelection`（bottom slot）。
- `src/pages/index.astro`：首页 `<Section title='AI 推荐'><ReaderFit /></Section>`。
- `worker/index.ts`：同源 Worker；`wrangler.jsonc`（生产 `blog-zh`）、`wrangler.staging.jsonc`（`blog-zh-ai-staging`，`the-llm-api` VPC Service，`deepseek-flash`）。
- `scripts/`：`lib.mjs`、`ai-meta.mjs`、`ai-alt.mjs`、单测与浏览器脚本。
- `AI_INTEGRATION.md`、`docs/AI_GO_LIVE.md`：集成说明与上线手册；更新功能/限制/run 号时同步。
- `docs/THEME_DIFFERENCES.md`：与上游 astro-pure 的功能差异清单（AI、封面、字体、Math、Mermaid、写作预览、排版、部署等）；功能变更时同步更新。

## 安全红线

- 绝不读取/打印/提交 secret 值（`.env`/`.dev.vars`、`OPENAI_API_KEY`、Forgejo/Cloudflare token）。真实 key 只放未提交 `.dev.vars`/`.env` 或 Worker secret；文档/证据/日志不得含 key 或上游错误 body。
- 浏览器只访问同源 `/api/ai/chat`；Worker 返回固定错误码/文案，不转发上游 body/key/Authorization。
- `.gitignore` 保持忽略 `.dev.vars`、`.dev.vars.*`（保留 `!.dev.vars.example`）、`.env`、`.ai-cache/`。
- 模型输出用安全 DOM API 渲染；推荐链接只保留同源 path。
- 前端缓存只存成功且校验通过的结果到 `localStorage` `pai:cache:v1:`（版本化信封/TTL 7 天/最多 80 条），键含 task/version/有效模型/选项 hash/内容 hash+长度，不含原文；错误/中止/对话/空推荐不缓存，不保存密钥；模型由 `AI_ALLOWED_MODELS` 白名单校验，非法回退 `OPENAI_MODEL`。
- 写作脚本手动运行，缓存 `.ai-cache/` 不含 key；`ai:alt` 会把本地图片 data URL 发给配置上游，确认端点可信。

## 工作流与约定

- 不修改/推送 `main`，不强推；推送 `feat/astro-ai` 触发 `.forgejo/workflows/deploy-staging.yml`。
- 保持中文 UI、astro-pure 主题样式变量、现有 DOM 选择器与 data 属性（见插件 AGENTS.md / README）。
- 修改共享文件后与 `astro-pure-ai` 副本同步并 `diff -q`；站点特异文件（`content.config.ts`/`BlogPost.astro`/`index.astro`）仅在本仓库更新。
- 新增/修改/移除与上游 astro-pure 有差异的功能（AI、封面、字体、Math、Mermaid、写作预览、排版、部署等）时，同步更新 `docs/THEME_DIFFERENCES.md`。
- 构建验证：`npx --yes pnpm@10 build`（astro-pure check + astro check + astro build，需 0 error/0 warning；hints 可忽略）。
- 单测（无 key，共 74 项：config 4 + worker 37 + client 23 + scripts 10）：
  ```bash
  node --experimental-strip-types scripts/config-unit-test.mjs
  node --experimental-strip-types scripts/worker-unit-test.mjs
  node --experimental-strip-types scripts/ai-client-unit-test.mjs
  node scripts/ai-scripts-unit-test.mjs
  ```
- Worker 限制：body ≤512KB（流式读取，超限 413）、prompt 2000、input 48000、system 4000、history 8×4000、`maxTokens` 64..16384（默认 400）；`UPSTREAM_TIMEOUT_MS` 默认 120000（夹取 50..300000），非流式覆盖连接+响应头+响应体，SSE 建流后清总计时器、按 chunk/keepalive 重置空闲超时；限流 20 次/60 秒/IP（近似，429 带 `Retry-After: 60`）；`finish_reason` 为 `length`/`max_tokens`/`max_output_tokens` 时归一化为 `upstream_truncated`（SSE 不发 `done`，非流式 502），不把空/截断内容当成功；`extractUpstreamError` 忽略 `error: null` 并取 `errors` 首个非空；SSE/错误读取各自独立 `TextDecoder`；`content-type` 判断转小写；存在 `AI_UPSTREAM` 时走 `env.AI_UPSTREAM.fetch`，无 binding 回退全局 `fetch`。
- 统一重试：`src/scripts/ai.ts` 的 `ask()` 默认 `retries: 2`（最多 3 次尝试），基础 600ms 指数退避、单次上限 5000ms；可重试 `network`/`upstream_unreachable`/`upstream_error`/`upstream_timeout`/`stream_interrupted`/`stream_error`/`empty_response`/`bad_json`/`upstream_truncated`；不重试 `aborted`/`rate_limited`/4xx/鉴权类错误；`waitForRetry` 响应 abort 立即中止。`AskOptions` 支持 `retries`/`retryDelayMs`/`onRetry`；组件 `onRetry` 清空 partial 并显示 `请求未成功，正在重试（x/y）…`，失败显示错误与手动重试入口；问作者/问博客手动重试移除失败占位、不重复追加 user 消息、历史只在成功后写入。Worker 对上游 POST 不自动重试（避免重复计费/副作用），由客户端统一重试覆盖。
- 模型下拉 tooltip：`#pai-model-tip`/`#ask-model-tip` 为 `role="tooltip"`，对应 `select` 通过 `aria-describedby` 关联；`:hover`/`:focus-within` 显示，文案「此设置全局生效」，亮/暗主题使用前景/背景反色，`prefers-reduced-motion` 关闭过渡。
- 划词解释与 MathJax：从 `data-latex`、`g[data-mml-node="math"][data-latex]`、`annotation[encoding*="tex"]`、`script[type^="math/tex"]` 提取 TeX 并规范化为 `$...$`/`$$...$$`；选区克隆替换公式为 TeX，拖拽几何与双击公式兜底，选区/公式 rect 并集定位按钮；缓存 version=3。
- staging 验证用 `https://blog-zh-ai-staging.x7o.workers.dev`（沙箱可 `curl --resolve ...:80:104.21.3.150 http://...`）；证据放仓库外的 evidence 目录（按 run 编号归档），确保无 key。验证要点：health 为 live/configured、`deepseek-flash`、3 个 models、`vpc:true`；页面无原地语言重写 UI；模型下拉/`ai:model` 持久化/跨标签页同步/非法回退与直接 API 白名单回退；tooltip 的 hover/focus/aria 与亮暗主题配色；拦截 `/api/ai/chat` 验证自动重试状态、不重试 4xx/429、手动重试不重复 user 消息；`/blog/quantum-physics-review/` 实测 MathJax 公式可选中并解释。
