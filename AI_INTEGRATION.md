# AI 集成说明（blog-zh · `feat/astro-ai`）

本分支在 Astro 6 + astro-pure 1.4.9 博客上集成同源 Cloudflare Worker AI 能力，浏览器只访问同源 `/api/ai/chat`，密钥只存在于 Worker secret。前端/Worker 共享文件与插件仓库 `astro-pure-ai` 保持一致；站点默认值与站点特异文件（`src/content.config.ts`、`src/layouts/BlogPost.astro`、`src/pages/index.astro`）只在本仓库维护。生产 `main` 保持基线 `5979052` 不变，仅推送 `feat/astro-ai` 部署 staging。

## 功能

- 三句话摘要（TL;DR）：文章工具条，流式输出，统一缓存。
- 问作者：基于当前文章、以作者口吻多轮回答；手动重试不重复用户消息，对话历史只在成功后写入。
- 问博客：右下角浮层（Ctrl+/），Pagefind 检索 + `llms-full.txt` 回退，列出参考来源。
- 分享文案草稿：一次生成 X / Thread / LinkedIn 三种格式，可切换复制。
- 解释选中内容：选中段落或 MathJax 公式后浮出「解释」按钮，流式弹层，含手动重试。
- 解释代码：为 `.astro-code` / `<pre>` 代码块提供解释 / 收起 / 重试。
- 测一测（Quiz）：`ai.quiz: true` 时渲染三道中文单选题，即时判分并显示解释。
- 接下来阅读（ReadNext）：读取 `/llms.txt`，结合当前文章推荐三篇。
- 读者方向推荐（ReaderFit）：首页按读者输入推荐三篇有帮助的文章。
- 模型选择：`src/ai.config.ts` 的 `defaultModel` 与 `models` 驱动文章工具条和问博客弹窗的模型下拉，选择保存在 `localStorage` 的 `ai:model`，跨组件/刷新/跨标签页同步；`model` 下拉旁有可访问的「此设置全局生效」提示。
- 写作脚本：`ai:meta` 补全缺失的 `description`/`tags`（可选 `--takeaways`）；`ai:alt` 补本地图片空 alt；均支持 `--dry`、`--dir` 与 `.ai-cache/` 内容哈希缓存，不打印密钥。

## 关键文件

- `src/ai.config.ts`：站点默认配置（`siteName: 铝行车空间`、作者 `铝行者1号`、`defaultModel: 'deepseek-flash'`、`models: deepseek-flash/qwen-flash/glm-5.3-flash`、`maxTokens` 9 项）与 `defineAiConfig`、`aiModelChoices`。
- `src/scripts/ai.ts`：同源 `ask()`（SSE + JSON fallback、统一有限自动重试）、`cached`/`cacheKey`（localStorage 统一缓存）、模型选择（`ai:model`、`getEffectiveModel`、`bindModelSelect`）、`errorText`、`parseJsonLoose`、`getArticleRoot`、`getArticleText`、`copyText`、`hashText`。
- `src/components/ai/{PostAiTools,AskBlog,ExplainSelection,CodeExplain,Quiz,ReadNext,ReaderFit}.astro`：原生 Custom Element，统一错误态、自动重试状态提示与手动重试入口。
- `src/content.config.ts`：blog schema 的 `ai` 开关（`tldr`/`askAuthor`/`quiz`/`readNext`，默认 `true/true/false/true`）与 `takeaways?: string[]`。
- `src/layouts/BlogPost.astro`：挂载 `PostAiTools`、`takeaways`、`Quiz`/`ReadNext`/`CodeExplain`/`ExplainSelection`；`src/pages/index.astro` 挂载 `ReaderFit`。
- `worker/index.ts`：同源 Worker，托管 `dist/` 静态资产与 `/api/ai/chat`、`/api/ai/health`；`wrangler.jsonc`（生产）、`wrangler.staging.jsonc`（staging，`the-llm-api` VPC binding）。
- `scripts/`：`lib.mjs`、`ai-meta.mjs`、`ai-alt.mjs`、单测与浏览器脚本。

## 配置与 frontmatter

`src/ai.config.ts` 默认 `maxTokens`：

| 任务 | 默认值 |
| --- | --- |
| `tldr` | 2048 |
| `author` | 700 |
| `askBlog` | 700 |
| `share` | 4000 |
| `explainSelection` | 1000 |
| `explainCode` | 1000 |
| `quiz` | 4000 |
| `readNext` | 4000 |
| `readerFit` | 4000 |

文章 frontmatter 可写 `ai: { tldr, askAuthor, quiz, readNext }`（默认 `tldr/askAuthor/readNext=true`、`quiz=false`）与 `takeaways: string[]`；`takeaways` 渲染为「要点速览」。代码解释与划词解释始终启用。

## 模型选择与提示

- 两个下拉（`PostAiTools` 与 `AskBlog`）选项为「站点默认（defaultModel）」+ 其余白名单模型；`bindModelSelect` 写入 `localStorage ai:model`、监听 `ai:model-changed` 与 `storage` 事件实现跨标签页同步，非法值回退默认且不回写存储。
- Worker 以 `OPENAI_MODEL` 为默认模型，`AI_ALLOWED_MODELS` 为允许切换的白名单；请求 `model` 未指定/非法/非字符串时回退默认。
- 模型下拉外层 `pai-model-wrap`/`ask-model-wrap` 内含 `span role="tooltip"`（`此设置全局生效`），`select` 通过 `aria-describedby` 关联；`:hover` 与 `:focus-within` 时显示，亮/暗主题使用 `foreground`/`background` 反向配色，`prefers-reduced-motion` 下关闭过渡。

## 统一缓存

- `localStorage` 前缀 `pai:cache:v1:`，值信封 `{t,e,v}`，TTL 7 天，最多 80 条/约 200 万字符，超出按最旧剪枝；读写/配额异常安全回退为未命中。
- 键 `${task}:v${version}:${model}:${hash(opts)}:${hash(content)}:${len36}`，含有效模型、选项与内容 hash，不含原文；任务版本：TL;DR/分享/代码解释/Quiz/ReadNext/ReaderFit 为 2，划词解释（含公式上下文）为 3。
- 只缓存成功且校验通过的结果（非空、结构合法、空推荐不缓存）；错误/中止/对话不缓存。

## 统一有限自动重试

`ask()` 默认最多 3 次尝试（`retries: 2`），基础间隔 600ms、指数退避，单次上限 5000ms：

- 可重试错误码：`network`、`upstream_unreachable`、`upstream_error`、`upstream_timeout`、`stream_interrupted`、`stream_error`、`empty_response`、`bad_json`、`upstream_truncated`。
- 不重试：`aborted`、`rate_limited`、`bad_request`、`payload_too_large`、`forbidden_origin`、`no_key`、`upstream_auth`、`upstream_rate_limited`、`quota_exceeded` 等 4xx/限流/鉴权类错误。
- `waitForRetry` 监听 `AbortSignal`：用户停止或组件卸载/切换时立即中止等待并抛出 `aborted`，不会发出下一次请求。
- `AskOptions` 支持 `retries`、`retryDelayMs`、`onRetry`（参数 `{attempt, maxAttempts, delayMs, error}`）。
- 所有调用 `ask()` 的组件（TL;DR、问作者、分享、问博客、代码解释、划词解释、Quiz、ReadNext、ReaderFit）共享该重试；`onRetry` 时清空未完成的流式片段并显示 `请求未成功，正在重试（x/y）…`。
- 组件错误态与手动重试：TL;DR/问作者/分享/问博客显示「重试」，问作者/问博客手动重试先移除失败占位气泡、复用原问题、不重复追加用户消息且只在成功后写历史；代码解释按钮变为「重试」重跑同一代码；划词解释有「重试」按钮；Quiz/ReadNext/ReaderFit 按钮重新启用并可重试。

## 解释选中内容与 MathJax 公式

`ExplainSelection.astro` 支持普通文字与 MathJax 公式（`.arithmatex`、`mjx-container`）：

- 从 `data-latex`、`g[data-mml-node="math"][data-latex]`、`annotation[encoding*="tex"]`、`script[type^="math/tex"]` 提取 TeX，去除定界符后按行内 `$...$` 或块级 `$$...$$` 规范化。
- 选区克隆内容会把公式节点替换为 TeX 文本；MathJax 4 的 SVG 没有可读 `textContent`、选区 rect 可能为零宽，额外用拖拽起止点命中（几何包围盒 + 起止目标公式）与双击公式兜底，并用选区 rect 与公式 `getBoundingClientRect()` 并集定位按钮。
- 选区文本含公式时最小长度放宽为 1 字符；上下文段落同样替换公式为 TeX；提示词按公式/段落区分并要求用中文纯文本解释；缓存版本为 3。

## Worker 审计与设计结论

限制：body ≤512KB（流式读取，超限 413；`Content-Length` 提前拒绝）、`prompt` ≤2000 字符、`input` ≤48000 字符、`system` ≤4000 字符、`history` ≤8 条 ×4000 字符、`maxTokens` 夹在 64..16384（默认 400）；站点限流 20 次/60 秒/IP（近似），超限返回 `429 rate_limited` 且 `Retry-After: 60`。

已修复问题：

- 超时：默认值由 45s 提高到 120s（`UPSTREAM_TIMEOUT_MS` 夹取 50..300000）。非流式请求的总超时覆盖连接 + 响应头 + 读取完整响应体；SSE 流在建立成功后清除总计时器，改为每次收到 chunk（含 keepalive 注释）重置空闲超时，长时间活跃的慢流不会被固定总时长误杀。
- 请求体：此前较小的上限会拒绝合法中文长输入（如 4 万汉字约 120KB），提高到 512KB 并在读取中按真实字节数限制。
- JSON/SSE 解析：上游 `{"error":null}` 不再误判为错误（`extractUpstreamError` 忽略 `null` 并取 `errors` 中首个非空项）；SSE 解析与错误详情读取使用各自独立的 `TextDecoder`，避免并发流共享 decoder 导致多字节 UTF-8 跨块乱码；`content-type` 判断统一转小写；`finish_reason: length/max_tokens/max_output_tokens` 继续归一化为 `upstream_truncated`。
- VPC binding：存在 `AI_UPSTREAM` 时使用 `env.AI_UPSTREAM.fetch(targetUrl, init)` 并保留与全局 `fetch` 相同的超时/abort/错误映射；无 binding 时回退全局 `fetch`；`/api/ai/health` 的 `vpc` 字段反映是否启用。
- 限流：`AI_RATE_LIMITER` 失败时吞掉 binding 异常并继续（保持可用性），客户端不自动重试 `rate_limited`。
- 上游不隐式重试：Worker 对上游 `POST /chat/completions` 不自动重试，避免重复计费/重复副作用；瞬态失败由客户端统一退避重试并显示重试状态；429 限流带 `Retry-After: 60`。
- 偶发 `upstream_unreachable` 502：来自 VPC/上游连接失败或 SSE 在收到终止标记前断开；Worker 仍返回固定 `502 upstream_unreachable`（不泄露上游 body/key/Authorization），由前端自动重试覆盖；客户端在流内缺少 `done`/`[DONE]` 时归一化为 `stream_interrupted`/`empty_response` 并参与重试。

错误映射不返回上游 body/key/Authorization；客户端按错误码显示固定中文文案（`upstream_truncated` → 「AI 返回内容过长被截断，请重试。」）。

## 环境变量与绑定（staging）

| 名称 | 位置 | 说明 |
| --- | --- | --- |
| `OPENAI_API_KEY` | Worker secret | 上游密钥，绝不写入仓库/日志；`OPENAI_AUTH_MODE=none` 时不需要且不发送 |
| `OPENAI_AUTH_MODE` | vars | 默认 `bearer`；`none` 仅用于本地/匿名无鉴权端点 |
| `OPENAI_BASE_URL` | vars | 上游 OpenAI-compatible base（staging：`https://api.llm.ustc.edu.cn/v1`） |
| `OPENAI_MODEL` | vars | 默认模型（staging：`deepseek-flash`） |
| `AI_ALLOWED_MODELS` | vars | 白名单（staging：`deepseek-flash,qwen-flash,glm-5.3-flash`），默认模型始终允许 |
| `OPENAI_JSON_MODE` | vars | `response_format` / `prompt` / `off` |
| `UPSTREAM_TIMEOUT_MS` | vars（可选） | 默认 `120000`，夹取 `50..300000`；非流式总超时、SSE 空闲超时 |
| `AI_UPSTREAM` | `vpc_services` binding | staging 绑定 `the-llm-api` VPC Service；不存在时回退公网 `fetch` |
| `AI_RATE_LIMITER` | `ratelimits` binding | 每 IP 20 次/60 秒 |
| `AI_MOCK` | 仅本地 | `"1"` 无 Key Mock；staging/生产不设置 |

## 本地验证

```bash
node --experimental-strip-types scripts/config-unit-test.mjs      # 4 项
node --experimental-strip-types scripts/worker-unit-test.mjs      # 37 项
node --experimental-strip-types scripts/ai-client-unit-test.mjs   # 23 项
node scripts/ai-scripts-unit-test.mjs                             # 10 项（共 74 项）
npx --yes pnpm@10 build                                           # astro-pure check + astro check + astro build
```

单测覆盖：配置默认值与覆写/模型选择、Worker 校验/限流/Origin/转发/SSE/超时/abort/body 上限/鉴权/VPC/maxTokens/模型白名单/截断识别/JSON mode/`error:null`/并发 SSE decoder、客户端 keepalive/错误/截断/abort/JSON fallback/缓存 TTL 与剪枝/模型跨标签页同步/围栏 JSON/自动重试与退避/不重试分类/abort 中断退避、写作脚本等。`astro check` 0 error / 0 warning。

## 部署与 staging

- 推送 `feat/astro-ai` 触发 `.forgejo/workflows/deploy-staging.yml`，只部署 `wrangler.staging.jsonc` 到 `blog-zh-ai-staging`；不触发生产部署，不修改 `main`。
- staging：`http://blog-zh-ai-staging.x7o.workers.dev`（健康检查 `/api/ai/health` 应返回 `mode: "live"`、`configured: true`、`model: "deepseek-flash"`、`models` 3 项、`rateLimit: true`、`vpc: true`）。
- 本轮验证命令、证据与结果记录见 `docs/AI_GO_LIVE.md` 第 8 节；所有日志与证据均不含密钥。
