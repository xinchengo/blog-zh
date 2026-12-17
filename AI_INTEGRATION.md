# blog-zh AI 集成说明（`feat/astro-ai` 分支）

本目录是 blog-zh 的最终集成改动（本地 `feat/astro-ai` 分支，基于公开镜像 commit `597905297c4bf55cc6df5a4b21be8784a1363aab`），已推送到 Forgejo `feat/astro-ai` 并部署 staging（真实 USTC LLM API via `the-llm-api` VPC Service，已通过 live/SSE 验证）；尚未合并/部署线上 `main`。配置与代码对应独立插件仓库 `astro-pure-ai`（`main` `962b7f4` 已同步实测示例配置）。完整上线步骤见 `docs/AI_GO_LIVE.md`。

## 改动概览

- 前端：文章内「三句话摘要 / 问作者」（`PostAiTools`）与全站「问博客」浮层（`AskBlog`，Ctrl+/，Pagefind + `llms-full.txt` 回退）；站点名「铝行车空间」、作者「铝行者1号」在 `src/ai.config.ts` 中。支持流式 **停止生成** 与失败/停止后的 **重试**（不重复用户消息、保留部分输出提示），缺失终止标记时显示「连接中断，回答可能不完整，请重试。」。可访问性与边界健壮性：原生 `<dialog>` 焦点陷阱/Esc 关闭/焦点归还、`aria-live`/`aria-busy` 流式状态、停止/重试禁用态与键盘可达、亮/暗对比度 ≥4.5:1、`prefers-reduced-motion` 降级、移动端安全区适配；错误文案、模型输出与 Pagefind 来源链接仅用安全 DOM API 渲染。
- 后端：同一个 Cloudflare Worker 托管 `dist/` 静态资产与 `/api/ai/chat`、`/api/ai/health`，转发 OpenAI-compatible 上游；API Key 只存在 Worker secret（本地为未提交的 `.dev.vars`），浏览器只访问同源 `/api/ai/chat`。支持 `OPENAI_AUTH_MODE=bearer|none`（默认 `bearer`；`none` 仅本地/匿名测试或自托管无鉴权端点使用，完全不发送 `Authorization`，需同时配置 base/model；未知值回退 `bearer`；生产真实 provider 仍用 `bearer` + secret）。可选 Workers VPC binding `AI_UPSTREAM`（`vpc_services`/`vpc_networks`）：存在时用 `env.AI_UPSTREAM.fetch(...)` 访问上游，不存在时回退全局 `fetch()`；`/api/ai/health` 返回 `vpc` 布尔字段。流式加固：忽略 SSE keepalive 注释（如 OpenRouter `: OPENROUTER PROCESSING`）、跨 chunk 缓冲、`finish_reason`/`[DONE]` 终止、流内 `error`/`finish_reason:"error"` 归一化且不泄露上游 body/Key、连接超时与 SSE idle timeout（`UPSTREAM_TIMEOUT_MS`，默认 45s，chunk/keepalive 重置）、请求体流式读取并限制 64KB（超限取消）、客户端中止/断开返回 499 并中止上游与取消 reader/清理计时器。
- 部署：`wrangler.jsonc`（生产 Worker `blog-zh`，保留原线上 Worker 名）+ `wrangler.staging.jsonc`（测试 Worker `blog-zh-ai-staging`，与生产隔离）。
- CI：`deploy.yml` 增加仅 main 可执行的生产保护和可选的 `OPENAI_API_KEY` secret 同步步骤；新增 `deploy-staging.yml` 在 `feat/astro-ai` push 或手动触发时只部署 staging Worker。

### 文件清单

- `src/ai.config.ts`：站点默认配置（含 `maxTokens: { tldr, author, askBlog }`，默认 `600 / 700 / 700`，可向上调整）+ `defineAiConfig(overrides)` 合并函数（组件支持 `config` prop 覆盖，组件通过 data 属性把对应 `maxTokens` 传给前端请求；`tldr` 缓存键包含 `maxTokens`）。
- `src/scripts/ai.ts`：同源 `ask()`、SSE 解析（跳过 keepalive 注释、处理分片、缺失终止标记识别）、错误文案、`sessionStorage` 缓存。
- `src/components/ai/PostAiTools.astro`、`AskBlog.astro`：两项文章内功能与站内问答浮层；停止生成/重试按钮与状态处理。
- `src/layouts/BaseLayout.astro` / `src/layouts/BlogPost.astro`：挂载 `<AskBlog />` 与 `<PostAiTools title={title} slot='header' />`。
- `src/pages/llms.txt.ts`、`src/pages/llms-full.txt.ts`：站点索引与全文（`AskBlog` 回退数据；origin 用 `context.site` / 请求 URL，不硬编码域名）。
- `worker/index.ts`：Worker 代理（校验、限流、Mock、OpenAI SSE/JSON 转换、错误分类映射、连接/空闲超时、abort 传播、可选 `AI_UPSTREAM` VPC binding 转发）。
- `wrangler.jsonc`：生产配置，`name: "blog-zh"`，`main`、`assets.binding: "ASSETS"`、`run_worker_first: ["/api/*"]`、`AI_RATE_LIMITER`（namespace_id `2001`，20 次/60 秒）、非敏感 vars（含 OpenRouter/CF Workers AI 示例注释）。
- `wrangler.staging.jsonc`：staging 配置，`name: "blog-zh-ai-staging"`，rate limiter namespace_id `2002`；已删除 `AI_MOCK`，含 `vpc_services` binding `AI_UPSTREAM`（指向 `the-llm-api` Service `01a2814e-002d-7351-ad7b-1abd5e721302`，`remote: true`）、`OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1`、`OPENAI_MODEL=deepseek-flash`、`OPENAI_JSON_MODE=response_format`。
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
| `OPENAI_MODEL` | vars | 上游模型 ID |
| `OPENAI_JSON_MODE` | vars | `response_format`（默认）/`prompt`/`off`，上游不支持 JSON mode 时用 `prompt` 或 `off` |
| `UPSTREAM_TIMEOUT_MS` | vars（可选） | 上游连接超时与 SSE 空闲超时（毫秒），默认 `45000`，夹取 `50..300000`；每收到 chunk/keepalive 重置空闲计时 |
| `AI_MOCK` | 仅 staging / 本地 | `"1"` 无 Key 返回内置中文 Mock；**生产 `wrangler.jsonc` 不设置** |
| `ALLOWED_ORIGINS` | 仅开发/预览 | 逗号分隔额外 Origin（如 `http://localhost:4321,http://127.0.0.1:4321`） |
| `AI_UPSTREAM` | `wrangler*.jsonc` 的 `vpc_services` / `vpc_networks` binding | 可选 Workers VPC binding（如 `the-llm-api` 私有服务）。存在时 Worker 用 `env.AI_UPSTREAM.fetch(...)` 发上游请求；不存在时回退全局 `fetch()`，Mock/公网 provider 照常可用；`/api/ai/health` 的 `vpc` 字段反映是否启用 |
| `ASSETS` | `assets.binding` | 同 Worker 托管 `dist/` |
| `AI_RATE_LIMITER` | `ratelimits` | 每 IP 20 次/60 秒（近似限流） |

请求限制：body ≤64KB、prompt ≤2000 字符、input ≤32000、system ≤4000、history ≤8 条 ×4000、maxTokens 64..1024、上游连接/空闲超时默认 45 秒（可调）；错误映射不返回上游 body/Key。前端错误码包含 `upstream_auth`、`upstream_rate_limited`、`upstream_timeout`、`upstream_unreachable`、`empty_response`、`stream_interrupted`、`stream_error` 等，均有固定中文提示。

流式/错误行为简述：Worker 忽略 SSE 注释/keepalive、跨 chunk 缓冲、`[DONE]`/`finish_reason` 终止；流内 error/`finish_reason:"error"` 归一化为 `{type:"error",code}`；无终止标记 EOF 有文本→`upstream_unreachable`、无文本→`empty_response`；连接/空闲超时→`upstream_timeout`（504/SSE error）；客户端 abort/断开时返回 499、中止上游 fetch、取消 reader 并清理计时器。前端 `ask()` 在缺失 `done`/`[DONE]` 时有部分文本→`stream_interrupted`，否则 `empty_response`；预 abort 不发请求；流中 abort 保留部分输出；SSE 出错/异常会取消并释放 reader，`sessionStorage` 读取/解析/配额写入异常均安全回退。UI 停止/重试不重复用户消息、保留部分输出提示。

## 本地验证

```bash
cp .dev.vars.example .dev.vars    # 默认 AI_MOCK=1；如需 Astro dev 代理可取消 ALLOWED_ORIGINS 注释
npx --yes pnpm@10 install --frozen-lockfile
npx --yes pnpm@10 build           # astro-pure check + astro check + astro build

CI=1 WRANGLER_SEND_METRICS=false npx --yes wrangler@4 dev --config wrangler.jsonc --ip 127.0.0.1 --port 8787
# 打开 http://127.0.0.1:8787/blog/storage-protocols/

# 单测与浏览器冒烟（Chromium 路径可按环境调整）
node --experimental-strip-types scripts/config-unit-test.mjs
node --experimental-strip-types scripts/worker-unit-test.mjs     # 30 项
node --experimental-strip-types scripts/ai-client-unit-test.mjs  # 12 项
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
3. 检查 `https://<staging-host>/api/ai/health` 返回 `mode: "live"`、`configured: true`、模型名正确；用文章页实际测试三项功能，并关注上游 SSE 格式、`response_format` 兼容性与限流/额度。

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

- `feat/astro-ai` 已推送，`deploy-staging.yml` 部署成功，staging 地址 `https://blog-zh-ai-staging.x7o.workers.dev`；`wrangler.staging.jsonc` 已删除 `AI_MOCK`，配置 `AI_UPSTREAM` → `the-llm-api` VPC Service（`01a2814e-002d-7351-ad7b-1abd5e721302`，host `api.llm.ustc.edu.cn`:443 HTTPS/TLS `verify_full`）、`OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1`、`OPENAI_MODEL=deepseek-flash`、`OPENAI_JSON_MODE=response_format`。`/api/ai/health` 返回 `{"ok":true,"mode":"live","configured":true,"model":"deepseek-flash","rateLimit":true,"vpc":true}`。仓库 secret `OPENAI_API_KEY`（`/data/.env` 第二个 token，未回显）已写入并同步到 staging Worker secret。
- 用户确认 token2 对应 `the-llm-api`，并已更新其 host 为 `api.llm.ustc.edu.cn`（80/443，TLS `verify_full`，updated_at `2026-12-17T00:49:44Z`，tunnel `66cfa594-24e4-4819-8d79-cbf2a9456d3f`）。run76 经该 Service 实测 token2：非流式 chat completions HTTP 200（model `deepseek-flash`）、`/v1/models` HTTP 200。
- staging 真实 SSE 验证通过：对话、三句话摘要（TLDR payload）、问作者（author persona payload）均返回 200 `text/event-stream`，包含 `meta(mode:"live",model:"deepseek-flash")` → `delta` → `done` → `[DONE]`。`deepseek-flash` 会输出 reasoning tokens，前端 `maxTokens` 已集中到 `src/ai.config.ts` 的 `maxTokens.tldr` / `maxTokens.author` / `maxTokens.askBlog`（默认 600 / 700 / 700，可在 Worker 上限 1024 内向上调整，也支持组件 `config` prop 覆盖），默认 600 实测摘要完整输出三句。证据：`evidence/vpc/run76`、`evidence/vpc/live2/`。
- 插件仓库 `astro-pure-ai` `main` `e4bed62` 已同步实测配置与 `maxTokens` 可配置项（`templates/blog-zh/wrangler.staging.jsonc`、`templates/providers/workers-vpc-service.wrangler-binding.jsonc`、README/GO_LIVE 示例、`src/ai.config.ts` `maxTokens` 默认 600/700/700 与组件 data 属性传递）。
- 本地无 key 真实验证（Round 4）用 OVHcloud 匿名端点完成 live/SSE/浏览器三项功能；生产 `main` 未改动、未部署；需浏览器三项功能复核且用户明确确认后再合并上线。
- Forgejo Actions 的 `workflow_dispatch` 分支选择与 `if: github.ref` 行为以该 Forgejo 实例版本为准；若手动触发受限，可直接 push `feat/astro-ai` 触发 staging 部署，或使用本地 wrangler 命令。
