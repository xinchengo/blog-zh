# blog-zh AI 集成说明（`feat/astro-ai` 分支）

本目录是 blog-zh 的最终集成改动（本地 `feat/astro-ai` 分支，基于公开镜像 commit `597905297c4bf55cc6df5a4b21be8784a1363aab`），已推送到 Forgejo `feat/astro-ai` 并部署 staging（最新验证代码 commit `7ff1371` / run 87；真实 USTC LLM API via `the-llm-api` VPC Service，已通过 live/SSE 与浏览器端到端验证）；尚未合并/部署线上 `main`。配置与代码对应独立插件仓库 `astro-pure-ai`（`main` 代码 commit `f2ad7dc`，已同步实测示例配置、3 模型白名单、翻译有限并发、模型选择、统一缓存、12000 字符翻译批次、SVG 占位符遮罩、截断识别与二分/瞬断重试、TOC/ReadNext 修复）。完整上线步骤见 `docs/AI_GO_LIVE.md`。

## 改动概览

- 前端：文章内「三句话摘要 / 问作者 / 分享文案草稿 / 原地翻译」（`PostAiTools`，props `tldr`/`translate`/`askAuthor` 可关闭）与全站「问博客」浮层（`AskBlog`，Ctrl+/，Pagefind + `llms-full.txt` 回退）；站点名「铝行车空间」、作者「铝行者1号」、`languages`（默认 en/zh-Hans/es/ja/de/fr/pt-BR）、`defaultModel`（`deepseek-flash`）、`models`（3 个：`deepseek-flash`/`qwen-flash`/`glm-5.3-flash`）、`translateBatchChars`（12000）、`translateConcurrency`（2）与全部 `maxTokens.*` 在 `src/ai.config.ts` 中。文章工具条与问博客弹窗均有模型下拉（站点默认 + 白名单模型，`localStorage` `ai:model` 记忆，跨组件/刷新/跨标签页同步，无效值回退默认）；请求成功后按任务缓存到 `localStorage` `pai:cache:v1:`（见下「模型选择与统一缓存」）。支持流式 **停止生成** 与失败/停止后的 **重试**（不重复用户消息、保留部分输出提示），缺失终止标记时显示「连接中断，回答可能不完整，请重试。」。可访问性与边界健壮性：原生 `<dialog>` 焦点陷阱/Esc 关闭/焦点归还、`aria-live`/`aria-busy` 流式状态、停止/重试禁用态与键盘可达、亮/暗对比度 ≥4.5:1、`prefers-reduced-motion` 降级、移动端安全区适配；错误文案、模型输出与 Pagefind 来源链接仅用安全 DOM API 渲染。
- 新增文章组件：`ExplainSelection`（选中 3–600 字符划词解释浮层）、`CodeExplain`（`.astro-code`/`pre` 代码块下方解释/收起/重试）、`Quiz`（frontmatter `ai.quiz: true` 才显示，三道中文单选题即时判分）、`ReadNext`（文章底部读 `/llms.txt` 推荐三篇）；首页 `ReaderFit`（「AI 推荐」按读者近期方向推荐三篇）；`BlogPost` header 渲染 frontmatter `takeaways` 为「要点速览」。`ReadNext`/`ReaderFit`/`Quiz` 的 `.pai-aside`/`.pai-fit`/`.pai-quiz` 设为 `display:block;width:100%;box-sizing:border-box`，修复自定义元素默认 inline 导致布局损坏。翻译默认按 ≤12000 HTML 字符且每批 ≤60 个块（`translateBatchChars` 夹取 500..20000）调用 `rewriteBlocks`；跳过无字母的纯符号/空块，`svg/math/video/audio/canvas/img` 等不透明 HTML 以 `<span data-pai-keep="N"></span>` 占位符遮罩（不发送 SVG path 等内容），返回后还原、模型丢失占位符则保留原块；`bad_json`/`empty_response`/`upstream_truncated`/`upstream_timeout`/`stream_interrupted`/`payload_too_large` 对多块批次自动递归二分重试，`upstream_unreachable`/`upstream_error` 同批最多 3 次尝试（间隔 500ms），单块仍失败才报错并恢复原文。`rewriteBlocks` 使用有限并发 worker pool（`translateConcurrency` 默认 2，组件 `data-translate-concurrency` 透传，夹取 1..4，建议 2–3）：各批结果按原 block 引用写回保持 DOM 顺序、进度 `done/total` 单调递增；任一 batch 致命错误会中止 in-flight 并停止调度后续批次（保留原块并抛原错误），切回原文/切换语言等外部 abort 会取消全部在途批次；每批独立缓存键与重试互不影响，Worker 限流 20 次/60 秒在默认并发 2 下仍留有充足余量。翻译逐块保存 WeakMap 快照与 `data-original` 可切回原文；标题保留原 id 与 `a.anchor`，翻译/恢复后 `refreshToc()` 重建 `toc.headings`、清理过时 `headingProgress` 并重算 TOC 滚动高亮；模型返回 HTML 经 `sanitizeHtml` 清洗；失败自动恢复原文并派发 `ai:content-restored`。
- 写作脚本：`npm run ai:meta`（补缺失 `description`/`tags`，`--takeaways` 同时补要点；`--dry`/`--dir`）与 `npm run ai:alt`（为空 alt 的本地图片生成 alt，`--dry`/`--dir`）；共享 `scripts/lib.mjs`，读取同名 `OPENAI_*` 环境变量或根目录 `.env`，内容哈希缓存到 `.ai-cache/`（已 gitignore，只含 prompt 摘要与值、不含 key）；不参与 `astro build`。
- 后端：同一个 Cloudflare Worker 托管 `dist/` 静态资产与 `/api/ai/chat`、`/api/ai/health`，转发 OpenAI-compatible 上游；API Key 只存在 Worker secret（本地为未提交的 `.dev.vars`），浏览器只访问同源 `/api/ai/chat`。支持 `OPENAI_AUTH_MODE=bearer|none`（默认 `bearer`；`none` 仅本地/匿名测试或自托管无鉴权端点使用，完全不发送 `Authorization`，需同时配置 base/model；未知值回退 `bearer`；生产真实 provider 仍用 `bearer` + secret）。模型选择：`OPENAI_MODEL` 为默认模型，`AI_ALLOWED_MODELS`（逗号分隔）为白名单（默认模型自动包含；未配置时仅默认模型）；请求 `model` 去空格后必须命中白名单，否则回退默认；SSE `meta`/`done`、非流式响应与 health 的 `model`/`models` 反映解析结果。可选 Workers VPC binding `AI_UPSTREAM`（`vpc_services`/`vpc_networks`）：存在时用 `env.AI_UPSTREAM.fetch(...)` 访问上游，不存在时回退全局 `fetch()`；`/api/ai/health` 返回 `vpc` 布尔字段。流式加固：忽略 SSE keepalive 注释（如 OpenRouter `: OPENROUTER PROCESSING`）、跨 chunk 缓冲、`finish_reason`/`[DONE]` 终止、`finish_reason` 为 `length`/`max_tokens`/`max_output_tokens` 时识别为截断并归一化为 `upstream_truncated`（SSE 不发 `done`，非流式返回 502，避免把空/截断内容当成功）、流内 `error`/`finish_reason:"error"` 归一化且不泄露上游 body/Key、连接超时与 SSE idle timeout（`UPSTREAM_TIMEOUT_MS`，默认 45s，chunk/keepalive 重置）、请求体流式读取并限制 96KB（超限取消）、客户端中止/断开返回 499 并中止上游与取消 reader/清理计时器；`maxTokens` 夹取 64..16384（默认 400），输入上限 48000 字符；`json: true` 时非流式响应的 `json` 字段会解析普通或 Markdown 围栏 JSON，解析失败保留原文由前端 `parseJsonLoose` 兜底。
- 部署：`wrangler.jsonc`（生产 Worker `blog-zh`，保留原线上 Worker 名）+ `wrangler.staging.jsonc`（测试 Worker `blog-zh-ai-staging`，与生产隔离）。
- CI：`deploy.yml` 增加仅 main 可执行的生产保护和可选的 `OPENAI_API_KEY` secret 同步步骤；新增 `deploy-staging.yml` 在 `feat/astro-ai` push 或手动触发时只部署 staging Worker。

### 文件清单

- `src/ai.config.ts`：站点默认配置（`siteName`、`author`、`languages` 7 项、`defaultModel: 'deepseek-flash'`、`models` 3 项、`translateBatchChars: 12000`、`translateConcurrency: 2`、`maxTokens: { tldr:2048, author:700, askBlog:700, share:4000, translate:8000, explainSelection:1000, explainCode:1000, quiz:4000, readNext:4000, readerFit:4000 }`）+ `defineAiConfig(overrides)` 合并函数与 `aiModelChoices`（排除默认模型）；组件支持 `config` prop 覆盖；`languages`/`models` 克隆避免共享；组件通过 data 属性把对应 `maxTokens`、`data-default-model`、`data-batch-chars`、`data-translate-concurrency` 传给前端；缓存键包含 `maxTokens` 与有效模型。
- `src/scripts/ai.ts`：同源 `ask()`（携带 `model`，SSE 解析跳过 keepalive 注释、处理分片、缺失终止标记识别；`json: true` 自动走 SSE 并解析最终 JSON 以避开非流式超时）、`cacheKey`/`cached`（localStorage 统一缓存）、模型选择（`ai:model`、`getSelectedModel`/`setSelectedModel`/`getEffectiveModel`/`bindModelSelect`，跨标签页 `storage` 同步）、`parseJsonLoose`、错误文案（含 `upstream_truncated`）、`sanitizeHtml`、`getArticleRoot`/`getArticleText`、`proseBlocks`/`rewriteBlocks`（过滤无字母块、默认 12000 字符且 60 块批次、有限并发 worker pool 默认 2 夹取 1..4、结果按原 block 写回、SVG 等不透明 HTML 遮罩/还原、逐块 WeakMap 快照、可重试错误递归二分与瞬断同批重试、保留标题 id/恢复 `a.anchor`，rewrite 缓存 version=3）/`restoreBlocks`（逐块恢复保留节点并触发 `refreshToc`）、`refreshToc`、`copyText`。
- `src/components/ai/PostAiTools.astro`、`AskBlog.astro`、`ReadNext.astro`、`ReaderFit.astro`、`ExplainSelection.astro`、`CodeExplain.astro`、`Quiz.astro`：文章内工具条（TL;DR/问作者/分享/翻译 + 模型下拉）、站内问答浮层（含模型下拉）、推荐、划词/代码解释与测验；各组件统一使用 `cached`/`cacheKey`（任务 version=2），推荐/解释等对结果做归一化/非空校验，失败/空推荐不缓存。
- `src/content.config.ts`：blog schema 增加 `ai` 开关（默认 tldr/askAuthor/translate/readNext=true、quiz=false）与 `takeaways?: string[]`。
- `src/layouts/BaseLayout.astro` / `src/layouts/BlogPost.astro` / `src/pages/index.astro`：挂载 `<AskBlog />`、`PostAiTools`、`takeaways` 要点速览、`Quiz`/`ReadNext`/`CodeExplain`/`ExplainSelection` 与首页 `<ReaderFit />`。
- `src/pages/llms.txt.ts`、`src/pages/llms-full.txt.ts`：站点索引与全文（`AskBlog` 回退与 `ReadNext`/`ReaderFit` 索引数据；origin 用 `context.site` / 请求 URL，不硬编码域名）。
- `worker/index.ts`：Worker 代理（校验、限流、Mock、OpenAI SSE/JSON 转换、错误分类映射、`finish_reason: length|max_tokens|max_output_tokens` 截断识别→`upstream_truncated`、连接/空闲超时、abort 传播、可选 `AI_UPSTREAM` VPC binding 转发、`maxTokens` 64..16384、模型白名单回退、body 96KB/input 48000 上限、围栏 JSON 解析、health 返回 `model`/`models`）。
- `scripts/lib.mjs`、`scripts/ai-meta.mjs`、`scripts/ai-alt.mjs`：写作脚本（`npm run ai:meta` / `npm run ai:alt`）与 `.ai-cache/` 缓存。
- `AGENTS.md`：仓库内协作/验证约定（无密钥）。
- `wrangler.jsonc`：生产配置，`name: "blog-zh"`，`main`、`assets.binding: "ASSETS"`、`run_worker_first: ["/api/*"]`、`AI_RATE_LIMITER`（namespace_id `2001`，20 次/60 秒）、非敏感 vars（含 OpenRouter/CF Workers AI 示例注释）。
- `wrangler.staging.jsonc`：staging 配置，`name: "blog-zh-ai-staging"`，rate limiter namespace_id `2002`；已删除 `AI_MOCK`，含 `vpc_services` binding `AI_UPSTREAM`（指向 `the-llm-api` Service `01a2814e-002d-7351-ad7b-1abd5e721302`，`remote: true`）、`OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1`、`OPENAI_MODEL=deepseek-flash`、`AI_ALLOWED_MODELS=deepseek-flash,qwen-flash,glm-5.3-flash`、`OPENAI_JSON_MODE=response_format`。
- `.forgejo/workflows/deploy.yml`：原 push main 工作流 + `if: github.ref == 'refs/heads/main'` 保护 + 可选 secret 同步步骤（保持原明文 `CLOUDFLARE_ACCOUNT_ID` 与 `secrets.CLOUDFLARE_API_TOKEN`）。
- `.forgejo/workflows/deploy-staging.yml`：push `feat/astro-ai` 或 `workflow_dispatch` 时只部署 `wrangler.staging.jsonc` → `blog-zh-ai-staging`。
- `astro.config.ts`：仅新增开发期 `vite.server.proxy['/api'] -> http://127.0.0.1:8787`。
- `.gitignore`：已有 `.dev.vars` / `.wrangler/` 忽略，新增保留 `!.dev.vars.example`。
- `docs/AI_GO_LIVE.md`：上线手册（Forgejo token 权限、新建插件仓库、push feat 分支不碰 main、staging 部署与真实 LLM 流式验证、生产 gate/回滚、错误排查）。
- `.dev.vars.example`、`LICENSE-ASTRO-AI-STARTER`、`THIRD_PARTY_NOTICES.md`、`scripts/*`：本地样例、上游 MIT 许可与测试脚本（含 `worker-unit-test.mjs`、`ai-client-unit-test.mjs`、`config-unit-test.mjs`、`mock-upstream.mjs`、`browser-smoke.cjs`、`browser-states.cjs`、`browser-a11y.cjs`、`go-live-preflight.mjs`、`ts-extension-loader.mjs`）。

## 环境变量与绑定

| 名称 | 位置 | 说明 |
| --- | --- | --- |
| `OPENAI_API_KEY` | 生产：`wrangler secret put OPENAI_API_KEY --config wrangler.jsonc`；staging：`--config wrangler.staging.jsonc`；本地 `.dev.vars` | 唯一私钥，绝不提交到仓库或放进 vars（`OPENAI_AUTH_MODE=none` 时不需要且不会发送） |
| `OPENAI_AUTH_MODE` | `wrangler.jsonc` / `wrangler.staging.jsonc` vars 或本地 `.dev.vars`（默认 `bearer`） | `bearer` 需 `OPENAI_API_KEY` 并发送 `Authorization: Bearer`；`none` 仅用于无 key 本地/匿名测试端点或自托管无鉴权端点，完全不发送 `Authorization`（即使有 key），且需 base+model；未知值回退 `bearer`；**生产保持 `bearer` + secret，勿在生产/staging `wrangler*.jsonc` 设 `none`** |
| `OPENAI_BASE_URL` | `wrangler.jsonc` / `wrangler.staging.jsonc` vars | OpenAI-compatible 上游 base（如 `https://api.openai.com/v1`、`https://openrouter.ai/api/v1`、`https://api.cloudflare.com/client/v4/accounts/<id>/ai/v1`）；自动补 `/chat/completions`，也可填完整地址 |
| `OPENAI_MODEL` | vars | 默认上游模型 ID（staging 为 `deepseek-flash`）；始终在允许列表内，未指定/非法 `model` 回退该值 |
| `AI_ALLOWED_MODELS` | vars（可选） | 逗号分隔的可切换模型白名单（staging 为 `deepseek-flash,qwen-flash,glm-5.3-flash`）；默认模型自动加入，不配置时仅允许默认；非法/空/非字符串回退默认 |
| `OPENAI_JSON_MODE` | vars | `response_format`（默认）/`prompt`/`off`，上游不支持 JSON mode 时用 `prompt` 或 `off` |
| `UPSTREAM_TIMEOUT_MS` | vars（可选） | 上游连接超时与 SSE 空闲超时（毫秒），默认 `45000`，夹取 `50..300000`；每收到 chunk/keepalive 重置空闲计时 |
| `AI_MOCK` | 仅 staging / 本地 | `"1"` 无 Key 返回内置中文 Mock；**生产 `wrangler.jsonc` 不设置** |
| `ALLOWED_ORIGINS` | 仅开发/预览 | 逗号分隔额外 Origin（如 `http://localhost:4321,http://127.0.0.1:4321`） |
| `AI_UPSTREAM` | `wrangler*.jsonc` 的 `vpc_services` / `vpc_networks` binding | 可选 Workers VPC binding（如 `the-llm-api` 私有服务）。存在时 Worker 用 `env.AI_UPSTREAM.fetch(...)` 发上游请求；不存在时回退全局 `fetch()`，Mock/公网 provider 照常可用；`/api/ai/health` 的 `vpc` 字段反映是否启用 |
| `ASSETS` | `assets.binding` | 同 Worker 托管 `dist/` |
| `AI_RATE_LIMITER` | `ratelimits` | 每 IP 20 次/60 秒（近似限流） |

请求限制：body ≤96KB、prompt ≤2000 字符、input ≤48000、system ≤4000、history ≤8 条 ×4000、maxTokens 64..16384（默认 400）、请求 `model` 须在 `AI_ALLOWED_MODELS`/默认模型内否则回退默认、上游连接/空闲超时默认 45 秒（可调，SSE 每 chunk/keepalive 重置空闲计时）；错误映射不返回上游 body/Key。前端错误码包含 `upstream_auth`、`upstream_rate_limited`、`upstream_timeout`、`upstream_unreachable`、`upstream_truncated`、`empty_response`、`stream_interrupted`、`stream_error` 等，均有固定中文提示（`upstream_truncated` → 「AI 返回内容过长被截断，请重试。」）。

流式/错误行为简述：Worker 忽略 SSE 注释/keepalive、跨 chunk 缓冲、`[DONE]`/`finish_reason` 终止；`finish_reason` 为 `length`/`max_tokens`/`max_output_tokens` 时发送 `upstream_truncated` 错误事件且不发 `done`（非流式 502）；流内 error/`finish_reason:"error"` 归一化为 `{type:"error",code}`；无终止标记 EOF 有文本→`upstream_unreachable`、无文本→`empty_response`；连接/空闲超时→`upstream_timeout`（504/SSE error）；客户端 abort/断开时返回 499、中止上游 fetch、取消 reader 并清理计时器。前端 `ask()` 在缺失 `done`/`[DONE]` 时有部分文本→`stream_interrupted`，否则 `empty_response`；预 abort 不发请求；流中 abort 保留部分输出；SSE 出错/异常会取消并释放 reader，`localStorage` 读取/解析/配额写入异常均安全回退。UI 停止/重试不重复用户消息、保留部分输出提示。

## 模型选择与统一缓存

- **模型选择设计（是否建议做用户设置）**：建议做「站点默认 + 白名单内用户下拉切换」，不做按任务拆默认模型。Worker 以 `OPENAI_MODEL` 为站点默认，`AI_ALLOWED_MODELS` 为允许切换的模型白名单（默认模型自动包含，未配置时仅默认模型）；请求 `model` 去空格后必须命中白名单，未指定/不合法/非字符串回退默认，避免任意模型 ID 绕过配额或调用不存在的模型。前端 `src/ai.config.ts` 的 `defaultModel` 与 `models` 驱动两个下拉（`PostAiTools` 工具条与 `AskBlog` 弹窗），选项为「站点默认（defaultModel）」+ 其余白名单模型；选择保存在 `localStorage` 的 `ai:model`，跨组件、刷新与跨标签页同步：同页派发 `ai:model-changed`；其他标签页监听 `storage`（`ai:model` 变更/移除或 `clear`/`key === null`）后按同一规则校验并派发 `ai:model-changed` 刷新全部已注册下拉，非法值回退默认，处理过程不写回 `localStorage` 以避免循环事件；不在 `models` 内的存储值忽略并回退默认。`ask()` 默认发送有效模型（显式 override → 已选模型 → `defaultModel`），翻译开始时固定整轮模型；缓存键包含有效模型，切换模型自然隔离缓存。模型列表按需求收敛为 3 个：`deepseek-flash`（默认）、`qwen-flash`、`glm-5.3-flash`（`glm-5.3-flash` 精确 ID 由既有 VPC `/v1/models` 实测确认，见 `evidence/vpc/run76/extracted/probe-82-attempt-1.log`）；`deepseek-flash-2`、`qwen3.8-flash-next`、`qwen3.8-flash-next-2`、`qwen-chat` 不再列入，Worker 白名单与前端 `models` 同步。只开放这一个下拉已覆盖需求，不按任务拆分默认模型（避免配置分散与缓存键/文档复杂化）。
- **统一缓存方案**：采用客户端 `localStorage` 统一缓存（前缀 `pai:cache:v1:`），不采用 Worker Cache API/边缘缓存（跨用户共享会泄露个性化输入/输出与文章内容，且流式响应与失效控制复杂）。缓存键 `${task}:v${version}:${model}:${hash(opts)}:${hash(content)}:${len36}`，包含任务名、版本号、有效模型、选项 hash（`stableSerialize`）与内容 hash/长度，不嵌入原文；任务 version 为 2，翻译（rewrite）version 为 3，逐批按遮罩后的批次 HTML 与 `{maxTokens, instruction}` + `model` 计算，模型/选项/内容或 version 变化即失效。值使用版本化信封 `{t: 写入时间, e: 过期时间, v: 结果}`，默认 TTL 7 天、最多 80 条/约 200 万字符，超出按最旧剪枝；读取校验结构/过期并清理畸形条目，localStorage 读写/配额异常静默回退为未命中。仅缓存成功且经校验的结果（翻译 `{blocks:string[]}` 数量匹配、Quiz 题目合法、推荐/解释非空等），错误/中止/空推荐（`shouldCache`）不缓存；`AskBlog` 等对话不缓存；不保存原文、密钥或凭据。覆盖翻译（逐批）、Quiz、ReadNext、ReaderFit、TLDR、Share、划词解释、代码解释。升级提示词或结果校验逻辑时提升任务 version 即可让旧缓存失效。

## 翻译整篇失败（`empty_response`/`bad_json`）根因与修复

- **用户报告**：staging 原地翻译 `blog-zh` 文章《外部存储协议》（`/blog/storage-protocols/`）总是失败，提示「AI 没有返回内容，请重试。」。
- **复现与根因（已实证）**：该文章正文共 215 个 prose blocks、约 11,799 HTML 字符；旧版 `translateBatchChars=12000` 使整篇作为单个批次（215 blocks）发送，其中 3 个 `p.aside-title` 块各含约 920 字符的内联 `<svg><path d="...">` 图标（共约 2.7KB）。`deepseek-flash` 的 reasoning + 翻译 JSON 输出超出 `maxTokens.translate=8000`，上游以 `finish_reason: "length"` 截断：无 content 时 worker 仍发送 `done` 空文本导致前端 `empty_response`（164.9s）；有部分 content 时 JSON 不完整导致 `bad_json`（浏览器 164.4s）。Worker 原先未识别 `finish_reason: length`。
- **修复**：Worker 将 `finish_reason` 为 `length`/`max_tokens`/`max_output_tokens` 的响应归一化为 `upstream_truncated`（SSE 发 error 不发 done；非流式 502），前端映射「AI 返回内容过长被截断，请重试。」；`rewriteBlocks` 过滤无字母块、遮罩内联 SVG/媒体 HTML（占位符不发送大段 path）、每批上限 60 块（保留 12000 字符上限）、对可重试错误递归二分重试、对 `upstream_unreachable`/`upstream_error` 瞬断同批最多 3 次尝试（500ms 间隔）、rewrite 缓存 version=3。文章分组后为 187 个有效块：4 批（60/60/60/7 块，2867/2561/3026/625 字符）。
- **staging 实测（run 87 / `7ff1371` 有限并发 + 3 模型；run 85 / `17c5a3f` 串行基线；证据 `evidence/vpc/run87/`、`evidence/vpc/run83/translate.json`）**：
  - 有限并发整篇翻译（run 87，`translate-parallel.json`/`timing-summary.json`）：4 批（60/60/60/7 块，2867/2561/3026/625 字符）均 200、`meta`/`done` 模型 `deepseek-flash`、无 error；batch 耗时 33.0/99.0/129.3/27.0s，UI 合计 162.4s（串行 run 85 为 187.4s，批耗时 64.6/76.7/29.3/16.8s；上游延迟方差大，未达理论约 94s）。页面 `data-translate-concurrency="2"`，应用级最大并发 2：批 1/2 起始差 3ms、重叠 32.995s；批 3 在批 1 槽释放后 6ms 启动、与批 2 重叠 66.034s；批 4 在批 2 槽释放后启动、与批 3 重叠 26.978s（fetch reader 尾部 <10ms 记录重叠为 SSE `done` 早于 reader EOF，非应用并发）。翻译后 14 个标题保留 id 与 `a.anchor`、TOC 15 项全部 connected 且链接指向文章内标题，滚动高亮（`storage-command-set`/`scsi`/`storage-in-linux`）翻译/恢复后均匹配，首段变英文、恢复中文正常；二次翻译命中 4 个 `pai:cache:v1:rewrite:v3:...` key（69ms/0 请求）。
  - 取消（run 87，`translate-cancel.json`）：切换 en 后 2 个请求在途，1.2s 后切回原文，两个请求均 `net::ERR_ABORTED`，正文首段恢复中文、`data-rewritten` 清除、`data-has-original` false、进度状态清空、无缓存写入。
  - 模型与白名单（run 87，`api-model/`）：health 返回 3 个 `models`（`deepseek-flash`/`qwen-flash`/`glm-5.3-flash`）；`glm-5.3-flash` 的 SSE `meta`/`done` 为 `glm-5.3-flash`；已移除模型 `qwen3.8-flash-next`/`deepseek-flash-2`、非法 `qwen-chat` 与省略 `model` 均回退 `deepseek-flash`。
  - 串行基线整篇翻译（run 85）：4 次 `/api/ai/chat` 均 200、`meta`/`done` 模型 `deepseek-flash`、无 error，分别耗时 64.6s/76.7s/29.3s/16.8s，UI 合计 187.4s；正文变英文、14 个标题保留 id 与 `a.anchor`、TOC 15 项全部 connected 且链接指向文章内标题；翻译后与恢复中文后滚动高亮检查均匹配；恢复原文为中文；再次翻译命中 localStorage 缓存（4 个 key），耗时 39ms、0 网络请求。
  - 模型选择（run 85）：下拉选 `qwen-flash` 后 `localStorage ai:model` 同步到工具条/问博客下拉并跨刷新保持；TL;DR 请求携带 `model:"qwen-flash"`、200、15.6s 输出 575 字符；再次点击命中缓存 25ms/0 请求且输出一致；清空后 `ai:model` 移除；存储非法值 `qwen-chat` 被忽略并回退默认 `deepseek-flash`。直接 API：`model:"qwen-flash"` 的 SSE `meta`/`done` 均为 `qwen-flash`；非法 `qwen-chat` 与省略 `model` 均回退 `deepseek-flash`（`done` 文本 `OK`，`[DONE]`）。
  - 部署：run 87 成功，`Current Version ID: 49bed40f-a517-48f1-919b-ec0b3254e490`，health 返回 `ok/live/configured`、`model:"deepseek-flash"`、3 个 `models`、`rateLimit:true`、`vpc:true`；历史 run 85 为 `Current Version ID: 9a138c92-ca3a-47f6-973f-3b8e4ae22d84`。
- **遗留**：单块本身过大/模型再次截断时仍会报错（多块会先二分）；SSE 只有连接/空闲超时（45s，chunk/keepalive 重置），无总时长硬上限；staging 上游偶发瞬时失败已由同批重试覆盖，上游批次延迟方差大，并发总时长受最慢批次制约；并发默认 2、可配置夹取 1..4（Worker 限流 20 次/60 秒，建议 2–3）；`quiz` 无文章开启 frontmatter 未渲染验证；ReaderFit/空推荐不缓存。

## 本地验证

```bash
cp .dev.vars.example .dev.vars    # 默认 AI_MOCK=1；如需 Astro dev 代理可取消 ALLOWED_ORIGINS 注释
npx --yes pnpm@10 install --frozen-lockfile
npx --yes pnpm@10 build           # astro-pure check + astro check + astro build

CI=1 WRANGLER_SEND_METRICS=false npx --yes wrangler@4 dev --config wrangler.jsonc --ip 127.0.0.1 --port 8787
# 打开 http://127.0.0.1:8787/blog/storage-protocols/

# 单测与浏览器冒烟（Chromium 路径可按环境调整）
node --experimental-strip-types scripts/config-unit-test.mjs      # 5 项（含站点 defaultModel/models/translateBatchChars/translateConcurrency/aiModelChoices）
node --experimental-strip-types scripts/worker-unit-test.mjs      # 35 项（含 maxTokens 夹取/模型白名单回退/finish_reason length→upstream_truncated/JSON mode/围栏 JSON）
node --experimental-strip-types scripts/ai-client-unit-test.mjs   # 34 项（含统一缓存/TTL/剪枝/模型选择（含跨标签页 storage 同步）/rewrite 60 块批次与 SVG 遮罩/二分与瞬断重试/有限并发默认 2 与保序/取消/并发批重试与缓存/逐块恢复/refreshToc）
node scripts/ai-scripts-unit-test.mjs                             # 10 项（ai:meta/ai:alt --dry 临时 mock 上游，无 key）
NODE_PATH="$(npm root -g)" CHROMIUM_PATH=/usr/bin/chromium \
  SCREENSHOT_DIR=/tmp/ai-smoke RESULT_FILE=/tmp/ai-smoke/result.json \
  node scripts/browser-smoke.cjs

# UI 失败重试 / 停止生成重试（需 mock 上游 + live 模式 worker，8788）
NODE_PATH="$(npm root -g)" CHROMIUM_PATH=/usr/bin/chromium \
  BASE_URL=http://127.0.0.1:8788 SCREENSHOT_DIR=/tmp/ai-smoke RESULT_FILE=/tmp/ai-smoke/states.json \
  node scripts/browser-states.cjs

# 可访问性/对比度/reduced-motion/移动端安全区（需 mock 上游 + live 模式 worker，8788；使用 __force_slow__/__force_500__）
NODE_PATH="$(npm root -g)" CHROMIUM_PATH=/usr/bin/chromium \
  BASE_URL=http://127.0.0.1:8788 SCREENSHOT_DIR=/tmp/ai-smoke RESULT_FILE=/tmp/ai-smoke/a11y.json \
  node scripts/browser-a11y.cjs

# 只读上线预检（不写文件/不 push/不打印 token；自动探测相邻插件目录）
node scripts/go-live-preflight.mjs
```

部署预检（不访问线上）：

```bash
npx --yes wrangler@4 deploy --dry-run --config wrangler.jsonc --outdir /tmp/wrangler-dry-run-prod
npx --yes wrangler@4 deploy --dry-run --config wrangler.staging.jsonc --outdir /tmp/wrangler-dry-run-staging
```

## 文章 frontmatter 与写作脚本

- 每篇文章可在 frontmatter 配置 `ai: { tldr, askAuthor, translate, quiz, readNext }`（缺省 tldr/askAuthor/translate/readNext=true，quiz=false）以及 `takeaways: string[]`；`takeaways` 渲染为「要点速览」。代码解释与划词解释始终启用。
- `npm run ai:meta [-- --dry] [-- --takeaways] [-- --dir path]`：只补缺失的 `description`（≤160）/`tags`（1–3 个规范化标签）/可选 `takeaways`，按文章语言选中文/英文提示，不覆盖已有字段、保留正文与原换行。
- `npm run ai:alt [-- --dry] [-- --dir path]`：为 `![](本地路径)` 图片生成 alt（≤240 字符），跳过远程/找不到的图片，结果缓存在 `.ai-cache/`；图片以 data URL 发送给配置的上游，仅对可信端点使用。
- 两个脚本读取进程环境或仓库根 `.env` 的 `OPENAI_BASE_URL`/`OPENAI_MODEL`/`OPENAI_API_KEY`/`OPENAI_AUTH_MODE`/`OPENAI_JSON_MODE`，不打印 key、错误只给固定消息；`.ai-cache/` 默认 gitignore（只含 prompt 摘要与结果，不含 key），不参与构建。
- 上游 starter 的 **Plain English** 未移植：与翻译同属逐块重写，需额外指令遵循/成本/UI 验证；本期优先兼容性与安全，保留为后续可选能力。

## 部署测试方案（不碰 main）

> 完整逐步命令、凭证/secret 名称、真实 LLM 验证与生产 gate/回滚见 **`docs/AI_GO_LIVE.md`**。以下为摘要。

原则：`main` 只保留生产发布；所有测试先在 `feat/astro-ai` 分支和独立 staging Worker `blog-zh-ai-staging` 完成，确认后再由用户决定是否合并到 main。

### 1) 推送特性分支（不会触发生产部署）

权限恢复后：

```bash
git push -u origin feat/astro-ai
```

- `deploy.yml` 只在 push `main` 时自动触发，且有 `if: github.ref == 'refs/heads/main'` 保护；push `feat/astro-ai` 不触发生产部署，手动从非 main 分支触发 `Deploy blog` 也会被跳过。
- `.forgejo/workflows/deploy-staging.yml` 在 push `feat/astro-ai` 时自动运行（也可手动 `workflow_dispatch`），用 `wrangler.staging.jsonc` 部署到 `blog-zh-ai-staging`（含真实 VPC 上游配置；`OPENAI_API_KEY` 由仓库 secret 同步）。
- 如果仓库尚未在 Actions 中启用或不想自动触发：也可本地手动执行（使用有 Workers Scripts Edit 权限的 token，不要写进仓库）：

  ```bash
  CLOUDFLARE_API_TOKEN=... CLOUDFLARE_ACCOUNT_ID=32bf9d1a93caa9d52f5b4a1b1e099a23 \
    npx --yes wrangler@4 deploy --config wrangler.staging.jsonc
  ```

### 2) staging 无 Key 冒烟（Mock）

从 Actions 日志或 Cloudflare 控制台拿到 `blog-zh-ai-staging` 的访问地址（通常是 `https://blog-zh-ai-staging.<workers-subdomain>.workers.dev`；若未开启 workers.dev，可在控制台添加预览域名/临时路由）：

```bash
curl -s https://<staging-host>/api/ai/health
# 期望 mode=mock, configured=true, rateLimit=true
curl -sN -X POST https://<staging-host>/api/ai/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"用三句话介绍本站","stream":true}'
```

在浏览器打开 `https://<staging-host>/blog/storage-protocols/`，验证「三句话摘要」「问作者」「问博客」可流式输出、Mock 徽标可见、无 API Key 请求头。此步骤确认 Cloudflare 上静态资产、Worker 路由、Rate Limiting binding、SSE 链路与浏览器端代码在真实部署环境可用（模型输出为 Mock 模板）。

### 3) staging 真实 LLM 测试（免费方案确定后）

1. 用户选定 provider 并提供自己的免费 key 后，修改 `wrangler.staging.jsonc`：删除 `AI_MOCK`（或改为 `"0"`），填入 `OPENAI_BASE_URL` / `OPENAI_MODEL` / `OPENAI_JSON_MODE`，提交到 `feat/astro-ai` 并 push（自动重新部署 staging）。
2. 写入 staging secret（任选其一，勿写入仓库）：
   - 本地 CLI：`npx --yes wrangler@4 secret put OPENAI_API_KEY --config wrangler.staging.jsonc`
   - 或在 Forgejo 仓库 Secret 配置 `OPENAI_API_KEY`，由 `deploy-staging.yml` 的 `Sync staging OPENAI_API_KEY Worker secret (optional)` 步骤同步。
3. 检查 `https://<staging-host>/api/ai/health` 返回 `mode: "live"`、`configured: true`、模型名正确；用文章页实际测试 TL;DR、问作者、问博客、分享文案、原地翻译/恢复原文、划词解释、代码解释，以及 frontmatter 开启后的测验/接下来阅读与首页读者方向推荐；关注上游 SSE/JSON 格式、`response_format` 兼容性、reasoning tokens 与限流/额度。

### 4) 上线生产（需用户确认后）

1. 将 `wrangler.staging.jsonc` 验证过的 provider 配置同步到生产 `wrangler.jsonc` 的 `vars`（保持 `name: "blog-zh"`、不要写 `AI_MOCK`）。
2. 配置生产 secret：仓库 Secret `OPENAI_API_KEY`（供 `deploy.yml` 可选步骤）或手动 `npx --yes wrangler@4 secret put OPENAI_API_KEY --config wrangler.jsonc`。
3. 合并/评审 `feat/astro-ai` 到 `main` 后，push `main` 触发 `deploy.yml` 原地升级 `blog-zh` Worker（保留现有自定义域/路由）；确认 `https://al7ex.top/api/ai/health` 为 live/configured 并实测。

## 测试阶段免费 LLM 选项评估（2026-12-16 查证）

| 方案 | 成本/额度 | 是否需要 key | 适配难易（接现有 Worker） | 结论 |
| --- | --- | --- | --- | --- |
| 内置 `AI_MOCK=1` | 0，无外部请求 | 不需要 | 已实现并验证 | **Cloudflare 部署冒烟首选**：先验证真实云环境链路，不依赖任何第三方 key；输出为模板，不代表模型质量 |
| OpenRouter 免费模型（`:free`） | 免费模型 20 次/分钟；累计充值 <$10 为 50 次/天，≥$10 为 1000 次/天（官方 Limits 文档） | 需要用户自行注册并创建 key | 最低：`OPENAI_BASE_URL=https://openrouter.ai/api/v1`，模型填 `:free` 模型 ID，通常设 `OPENAI_JSON_MODE=off` 或 `prompt` 更稳 | **真实 LLM 测试最省事**：标准 OpenAI 兼容、无需改代码；需用户提供/授权 key，模型可用性以官网实时列表为准 |
| Google AI Studio Gemini API 免费层 | 免费层按项目/模型限流（以 AI Studio 控制台为准）；OpenAI 兼容端点 | 需要 Google 账号创建 key | 低：base `https://generativelanguage.googleapis.com/v1beta/openai/`，支持 chat completions 与流式；`response_format` 支持视兼容层而设 `off`/`prompt` | 备选；中国大陆/香港可用地区与账号条件需用户自行确认，网络可达性需实测 |
| Cloudflare Workers AI | 免费 10,000 Neurons/天（00:00 UTC 重置，超出需 Workers Paid）；部分模型需付费方式 | 需要带 Workers AI 权限的 Cloudflare API Token（当前用户 token 未确认含此权限） | 中：REST base `https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1`，模型如 `@cf/meta/llama-3.1-8b-instruct` 等；需给 Worker 额外 secret（CF token 权限面较大）；也可改用 Worker AI binding 但需改 Worker 代码 | 若用户愿意给仅 Workers AI 权限的 token 则可用；否则不是最省事 |
| Groq 等其它免费 OpenAI-compatible | 免费层有 RPM/RPD 限制（以官网为准） | 需要注册 key | 低（标准 base `https://api.groq.com/openai/v1`） | 备选，需用户自行选择并授权 key |
| 本地 mock 上游 | 0 | 本地假 key | 仅本机 `127.0.0.1:9999` | 只用于本地联调；Cloudflare staging 访问不到本机，不建议为此暴露隧道 |

参考来源（查证日期 2026-12-16）：OpenRouter Limits 文档 `https://openrouter.ai/docs/api-reference/limits`；Cloudflare Workers AI 定价 `https://developers.cloudflare.com/workers-ai/platform/pricing/` 与 OpenAI 兼容端点 `https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/`；Gemini OpenAI 兼容文档 `https://ai.google.dev/gemini-api/docs/openai`。额度与模型会变化，实际以部署时官网/控制台为准。

## 当前状态与验证结果

- `feat/astro-ai` 已推送，`deploy-staging.yml` 部署成功，staging 地址 `https://blog-zh-ai-staging.x7o.workers.dev`；`wrangler.staging.jsonc` 已删除 `AI_MOCK`，配置 `AI_UPSTREAM` → `the-llm-api` VPC Service（`01a2814e-002d-7351-ad7b-1abd5e721302`，host `api.llm.ustc.edu.cn`:443 HTTPS/TLS `verify_full`）、`OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1`、`OPENAI_MODEL=deepseek-flash`、`AI_ALLOWED_MODELS=deepseek-flash,qwen-flash,glm-5.3-flash`、`OPENAI_JSON_MODE=response_format`。最新（run 87 / `7ff1371`）`/api/ai/health` 返回 `{"ok":true,"mode":"live","configured":true,"model":"deepseek-flash","models":["deepseek-flash","qwen-flash","glm-5.3-flash"],"rateLimit":true,"vpc":true}`。仓库 secret `OPENAI_API_KEY`（来自授权提供的 token，未回显）已写入并同步到 staging Worker secret。
- 用户确认 token2 对应 `the-llm-api`，并已更新其 host 为 `api.llm.ustc.edu.cn`（80/443，TLS `verify_full`，updated_at `2026-12-17T00:49:44Z`，tunnel `66cfa594-24e4-4819-8d79-cbf2a9456d3f`）。run76 经该 Service 实测 token2：非流式 chat completions HTTP 200（model `deepseek-flash`）、`/v1/models` HTTP 200。
- staging 真实 SSE 验证通过：对话、三句话摘要（TLDR payload）、问作者（author persona payload）均返回 200 `text/event-stream`，包含 `meta(mode:"live",model:"deepseek-flash")` → `delta` → `done` → `[DONE]`。`deepseek-flash` 会输出 reasoning tokens，前端 `maxTokens` 已集中到 `src/ai.config.ts` 的 10 项 `maxTokens`（`tldr:2048`/`author:700`/`askBlog:700`/`translate:8000` 等，可在 Worker 上限 16384 内调整，也支持组件 `config` prop 覆盖）。三模型 TL;DR 探测（《外部存储协议》7110 字，`maxTokens` 600/1024/1536/2048）：600 时 deepseek/qwen/glm 均出现 `upstream_truncated`；1024 时 deepseek 与 qwen 各 3/3 完整三句、glm 仍截断（214 字）；1536 时 glm 1/1 完整；2048 时 glm 3/3 完整，故默认 `tldr` 取 2048 给 reasoning 模型留余量。问作者/问博客 700 实测三模型输出完整（无 `upstream_truncated`；偶发瞬断 `upstream_unreachable` 502 重试成功），默认保持 700。证据：`evidence/vpc/run76`、`evidence/vpc/live2/`、`evidence/vpc/model-compare-20261217/`、`evidence/vpc/tldr-token-probe-20261217/`。
- 插件仓库 `astro-pure-ai` `main` 代码 commit `f2ad7dc` 已同步实测配置、3 模型白名单（`deepseek-flash`/`qwen-flash`/`glm-5.3-flash`）、模型选择、统一 localStorage 缓存、12000 字符/60 块翻译批次与有限并发（`translateConcurrency` 默认 2，可配置夹取 1..4）、SVG 占位符遮罩、`upstream_truncated` 与二分/瞬断重试、TOC/ReadNext 布局修复（`templates/blog-zh/wrangler.staging.jsonc`、README/GO_LIVE 示例、`src/ai.config.ts`、组件与 Worker 同步；文档更新随后提交）。
- 历史里程碑：Forgejo Actions run 81（`061bf67`）部署 staging 成功，证据在 `evidence/vpc/run81/`（无 key）：`GET /api/ai/health` 返回 200 `{"ok":true,"mode":"live","configured":true,"model":"deepseek-flash","rateLimit":true,"vpc":true}`；文章 HTML 含 `data-act="share"`、`data-translate`、`data-max-tokens-share="4000"`、`data-max-tokens-translate="4000"`、`read-next`、`code-explain`、`explain-selection`，首页含 `AI 推荐`/`reader-fit`，默认不渲染 `quiz`；真实 `/api/ai/chat`（`stream:true`）验证翻译/测验/划词解释/代码解释/分享/ReadNext/ReaderFit 均 200 且 JSON 可解析（2–69s，`deepseek-flash` reasoning 模型，偶发瞬时 `upstream_unreachable` 重试可成功，staging 限流 20 次/60s）。当时浏览器 UI 交互尚未跑；写作脚本仅用临时 mock 上游 `--dry` 单测，`ai:alt` 多模态真实上游未验证。
- 本轮（run 83–87，证据 `evidence/vpc/run83/`、`evidence/vpc/run87/`）：run 83（`e33e973`）部署模型选择、统一缓存、12000 字符批次、TOC 滚动高亮与 ReadNext/ReaderFit/Quiz 布局修复并验证；run 84（`5b5b9e4`）部署 `finish_reason: length`→`upstream_truncated`、SVG 遮罩、60 块上限与可重试错误二分；run 85（`17c5a3f`，`Current Version ID: 9a138c92-ca3a-47f6-973f-3b8e4ae22d84`）加入瞬断同批重试并完成整篇翻译/模型/缓存串行端到端实测；run 86 更新文档；run 87（`7ff1371`，`Current Version ID: 49bed40f-a517-48f1-919b-ec0b3254e490`）部署 3 模型收敛与翻译有限并发，完成并行整篇翻译（4 批、最大并发 2、UI 162.4s）、取消、缓存与模型白名单端到端实测（详见上节「翻译整篇失败根因与修复」；本文件/其他文档的更新会再触发 staging 部署，运行代码不变）。浏览器已验证整篇翻译 4 批、TOC 滚动高亮翻译/恢复后均匹配、缓存二次翻译 0 请求（串行 39ms/并行 69ms）、模型下拉与 `ai:model` 持久化/回退、`qwen-flash` TLDR 与缓存、直接 API 模型白名单/移除模型回退。当前 `blog-zh` `main` 未改动（仍为基线 `5979052`），未部署生产。
- 本地无 key 真实验证（Round 4）用 OVHcloud 匿名端点完成 live/SSE/浏览器三项功能；生产 `main` 未改动、未部署；需浏览器三项功能复核且用户明确确认后再合并上线。
- Forgejo Actions 的 `workflow_dispatch` 分支选择与 `if: github.ref` 行为以该 Forgejo 实例版本为准；若手动触发受限，可直接 push `feat/astro-ai` 触发 staging 部署，或使用本地 wrangler 命令。
