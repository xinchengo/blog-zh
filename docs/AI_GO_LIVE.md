# blog-zh AI 上线手册（staging 优先，生产需确认）

适用目录：`final/blog-zh/`（本地分支 `feat/astro-ai`，基线 `5979052`，远端 `origin = https://git.lixinchen.com/xinchengo/blog-zh.git`；本地/远端 `main` 保持不动）。独立插件仓库：`astro-pure-ai/`（本地 `main`，远端 `https://git.lixinchen.com/xinchengo/astro-pure-ai.git`）。

**原则**：只推特性分支与 staging，`main` 绝不直接 push/合并；生产上线必须等 staging 用真实 LLM 流式验证通过且用户明确确认。所有命令都不包含真实密钥。

## 0. 凭证与命名清单

| 项目 | 要求/名称 | 说明 |
| --- | --- | --- |
| Forgejo token | scope 至少 `read:repository` + `write:repository` | 用于读取私有 `blog-zh`、推送与创建 PR；写入 `~/.netrc` 后 `chmod 600 ~/.netrc`，绝不放进仓库/命令参数/日志 |
| Forgejo 插件仓库 | `git.lixinchen.com/xinchengo/astro-pure-ai` | 插件源码仓库 |
| `CLOUDFLARE_API_TOKEN` | **仅 CI 仓库 secret**（Workers Scripts Edit 或 Workers Admin；Workers VPC 绑定还需 Connectivity Directory 权限） | 供 Forgejo Actions 的 `deploy.yml` / `deploy-staging.yml` 部署与写 secret；**不是** Worker var/secret；不要提交到仓库 |
| Workers VPC 权限 | Cloudflare API token / 账号角色 | 查询/列出 VPC Service 与 Tunnel：`Connectivity Directory Read`；绑定已有 VPC Service（`vpc_services`）：`Connectivity Directory Bind`；创建/修改/删除 VPC Service 或直接用 `vpc_networks` 绑 Tunnel：`Connectivity Directory Admin`。只部署普通 Worker（无 VPC binding）不需要 |
| Cloudflare Account ID | `32bf9d1a93caa9d52f5b4a1b1e099a23` | 非密钥，工作流中已内联；也可改成 `${{ secrets.CLOUDFLARE_ACCOUNT_ID }}` |
| `OPENAI_API_KEY` | **Worker secret** | 上游 provider key；staging 用 `npx wrangler@4 secret put OPENAI_API_KEY --config wrangler.staging.jsonc`，生产用 `--config wrangler.jsonc`；本地放未提交 `.dev.vars`（`OPENAI_AUTH_MODE=none` 时不需要且不会发送） |
| `OPENAI_AUTH_MODE` | 可选 Worker var（默认 `bearer`） | `bearer` 需 `OPENAI_API_KEY` 并发送 `Authorization: Bearer`；`none` 仅用于无 key 本地/匿名测试端点或自托管无鉴权端点，完全不发送 `Authorization`（即使有 key），且必须同时配置 `OPENAI_BASE_URL`/`OPENAI_MODEL`；未知值回退 `bearer`；**生产真实 provider 保持 `bearer` + secret，勿在生产 `wrangler*.jsonc` 设 `none`** |
| `OPENAI_BASE_URL` | 可选 Worker var | 例如 `https://openrouter.ai/api/v1` 或 `https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1`；根地址自动补 `/v1/chat/completions` |
| `OPENAI_MODEL` | 可选 Worker var | 默认上游模型 ID；始终在允许列表内，请求未指定/非法 `model` 回退它 |
| `AI_ALLOWED_MODELS` | 可选 Worker var | 逗号分隔的可切换模型白名单（如 `deepseek-flash,qwen-flash,glm-5.3-flash`）；默认模型自动加入，不配置时仅允许默认；前端 `src/ai.config.ts` 的 `defaultModel`/`models` 应保持一致 |
| `OPENAI_JSON_MODE` | 可选 Worker var | `response_format`（默认）/ `prompt` / `off`；provider 不支持 JSON mode 时用 `prompt`/`off` |
| `UPSTREAM_TIMEOUT_MS` | 可选 Worker var | 超时（毫秒），默认 `120000`，夹取 `50..300000`；非流式覆盖连接+响应头+响应体总时长，SSE 建流后改为按 chunk/keepalive 重置空闲超时 |
| 仓库 secret `OPENAI_API_KEY`（可选） | 仅 Forgejo 仓库 secret | 若配置，工作流 deploy 后的可选步骤会同步并覆盖对应 Worker secret；若手动 `secret put`，不要同时配置或在别处改不一致 |
| `AI_MOCK` | 仅 staging / 本地 `.dev.vars` | `"1"` 无 Key Mock；**生产 `wrangler.jsonc` 不设置**；staging 真实 LLM 测试配置不设置 |
| `ALLOWED_ORIGINS` | 仅开发/预览 | 逗号分隔额外 Origin，例如 `http://localhost:4321,http://127.0.0.1:4321` |
| `AI_UPSTREAM` | `wrangler*.jsonc` 的 `vpc_services` / `vpc_networks` binding | 可选 Workers VPC binding。存在时 `worker/index.ts` 用 `env.AI_UPSTREAM.fetch(...)` 访问上游；不存在时回退全局 `fetch()`（Mock/公网 provider 不受影响）。`/api/ai/health` 的 `vpc` 字段反映是否启用 |

### 上游配置示例（只写非敏感 vars；key 走 secret）

| 上游 | `OPENAI_BASE_URL` | `OPENAI_MODEL`（示例，以官网当日目录为准） | `OPENAI_JSON_MODE` |
| --- | --- | --- | --- |
| OpenRouter 免费模型 | `https://openrouter.ai/api/v1` | `nvidia/nemotron-3.5-lightning:free` 或 `openrouter/free` | `off`（或 `prompt`） |
| Cloudflare Workers AI REST | `https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1` | `@cf/zai-org/glm-4.7-flash` | `off`（或 `prompt`） |
| 通用 OpenAI-compatible | `https://api.openai.com/v1` 等 | 例如 `gpt-4o-mini` 或 provider 指定模型 | `response_format` |
| OVHcloud AI Endpoints 匿名（**仅本地/匿名测试或自托管无鉴权，非生产默认**） | `https://oai.endpoints.kepler.ai.cloud.ovh.net/v1` | `Mistral-Small-3.2-24B-Instruct-2506` | `off`（`OPENAI_AUTH_MODE=none`，无 key） |

OpenRouter 免费模型限额、Cloudflare Workers AI 免费额度/模型 ID 会变化；Cloudflare Workers AI 的 `OPENAI_API_KEY` 需使用带 Workers AI 权限的 Cloudflare API token（建议与部署 token 分开；无需新增 Worker binding 或改代码）。配置模板见插件仓库 `templates/providers/`。OVHcloud 匿名端点无 SLA、限额严格且可能变化（实测每 IP/模型每年 1 次，`x-ratelimit-limit-year: 1`；429 响应带 `retry-after`/`ratelimit-reset`，需换模型），带任何 `Authorization` 会 403，只发公开内容/无害提示；只在本地 `.dev.vars` 临时使用 `OPENAI_AUTH_MODE=none`，不要写入生产或 staging 的 `wrangler*.jsonc`。

### Workers VPC 上游（如 `the-llm-api` 私有服务）

当上游只通过 Cloudflare Tunnel / Workers VPC 暴露时，给 Worker 增加名为 `AI_UPSTREAM` 的 binding（与 `worker/index.ts` 的 `Env.AI_UPSTREAM` 对应），凭据仍走 Worker secret `OPENAI_API_KEY`：

```jsonc
// wrangler.jsonc / wrangler.staging.jsonc（顶层，与 vars/assets 同级，不要写进 vars）
"vpc_services": [
  {
    "binding": "AI_UPSTREAM",
    "service_id": "<VPC_SERVICE_ID>",
    "remote": true
  }
]
```

- 若要直接绑定整个 Cloudflare Tunnel（不预先创建 VPC Service），改用 `vpc_networks`：`{ "binding": "AI_UPSTREAM", "tunnel_id": "<TUNNEL_ID>", "remote": true }`（或 `network_id: "cf1:network"` / `"cf1:vnet:<UUID>"`）；该方式需要 `Connectivity Directory Admin`。
- Cloudflare 权限（API token 权限 / 账号角色同名）：`Connectivity Directory Read` 查看/列出 VPC Services 与 Tunnels；`Connectivity Directory Bind` 列出/读取并在 Worker 中绑定已有 VPC Service；`Connectivity Directory Admin` 创建/更新/删除 VPC Service 以及用 `vpc_networks` 绑定 Tunnel。部署仍需 Workers Scripts Edit。
- VPC Service 的 `fetch()` 路由由 service 配置的 host/port 决定；`OPENAI_BASE_URL` 的 scheme 决定 tunnel 内 HTTP 或 HTTPS（HTTPS 时 host 作为 Host/SNI），端口被忽略。把 `OPENAI_BASE_URL` 设为该服务期望的 host（例如 `https://api.llm.ustc.edu.cn/v1`，以 VPC Service 配置为准）、`OPENAI_MODEL` 设为服务端模型 ID，`OPENAI_API_KEY` 设为该服务的 key。
- 本地 `.dev.vars` 无法定义 binding，`wrangler dev` 使用 `remote: true` 时需要 Wrangler 登录/带 VPC 权限的 token；没有 binding 时自动回退公网 `fetch`。
- 验证：`/api/ai/health` 应返回 `vpc: true`，再按下方真实 LLM 步骤验证 `/api/ai/chat` 流式。

## 1. 只读预检（推荐先跑）

```bash
cd <blog-zh-repo>
node scripts/go-live-preflight.mjs
# 等价于显式指定：
node scripts/go-live-preflight.mjs --plugin <astro-pure-ai-repo> --blog .
# 机器可读：node scripts/go-live-preflight.mjs --json
```

脚本只读本地 git/文件/环境变量是否存在（不显示值）并对 Forgejo 做 GET 探测（不写文件、不 push、不创建仓库、不打印 token）。输出会指出 `~/.netrc` 权限、凭据与 Forgejo token 权限、两仓库是否可读写、当前分支与工作区状态、关键环境变量是否已在当前 shell 设置。

## 2. 插件仓库 `astro-pure-ai`

插件仓库已创建并推送 `main`。同步改动时：

```bash
cd <astro-pure-ai-repo>
git status --short --branch       # main
git remote -v                     # origin = https://git.lixinchen.com/xinchengo/astro-pure-ai.git
npm test
git add <files> && git commit -m "<message>"
git push origin main
```

## 3. 推送 `blog-zh` 的 `feat/astro-ai`（不碰 `main`）

```bash
cd <blog-zh-repo>
git status --short --branch         # feat/astro-ai，无 .dev.vars
git remote -v                       # origin = https://git.lixinchen.com/xinchengo/blog-zh.git
git fetch origin
git log --oneline --decorate -5
git log --oneline origin/main -5    # 若远端 main 有新增提交，先核对差异
```

若 `origin/main` 与基线 `5979052` 不同，只在 `feat/astro-ai` 上变基/合并（**绝不 checkout/修改/推送 `main`**）。只推特性分支：

```bash
git push origin feat/astro-ai
```

- `deploy.yml` 只在 `push main` 时运行，并有 `if: ${{ github.ref == 'refs/heads/main' }}` 保护；push `feat/astro-ai` 不会触发生产部署。
- `deploy-staging.yml` 在 push `feat/astro-ai` 或手动 `workflow_dispatch` 时运行，仅用 `wrangler.staging.jsonc` 部署 `blog-zh-ai-staging`。
- **禁止** push `main`、force push 或直接合并覆盖线上。

## 4. 本地构建/单测

```bash
cd <blog-zh-repo>
npx --yes pnpm@10 install --frozen-lockfile
node --experimental-strip-types scripts/config-unit-test.mjs      # 4 项
node --experimental-strip-types scripts/worker-unit-test.mjs      # 37 项
node --experimental-strip-types scripts/ai-client-unit-test.mjs   # 23 项
node scripts/ai-scripts-unit-test.mjs                             # 10 项（合计 74）
npx --yes pnpm@10 build                                          # 0 error / 0 warning
npx --yes wrangler@4 deploy --dry-run --config wrangler.jsonc --outdir /tmp/wrangler-dry-run-prod
npx --yes wrangler@4 deploy --dry-run --config wrangler.staging.jsonc --outdir /tmp/wrangler-dry-run-staging
```

## 5. staging 真实 LLM 流式验证

staging 配置 `wrangler.staging.jsonc` 已指向 `the-llm-api` VPC Service（`OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1`、`OPENAI_MODEL=deepseek-flash`、`AI_ALLOWED_MODELS=deepseek-flash,qwen-flash,glm-5.3-flash`、`OPENAI_JSON_MODE=response_format`，不含 `AI_MOCK`）；`OPENAI_API_KEY` 为 Worker secret。

```bash
# 沙箱网络可用 --resolve 固定到实际边缘 IP；或经正常 DNS
curl -s --resolve blog-zh-ai-staging.x7o.workers.dev:80:104.21.3.150 \
  http://blog-zh-ai-staging.x7o.workers.dev/api/ai/health
# 期望 ok=true, mode="live", configured=true, model="deepseek-flash", models 3 项, rateLimit=true, vpc=true

curl -sN -X POST http://blog-zh-ai-staging.x7o.workers.dev/api/ai/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"用三句话介绍本站","stream":true,"model":"deepseek-flash"}'
# 期望 meta / delta / done / [DONE]；meta/done 的 model 为实际模型；非法/省略 model 回退默认模型
```

浏览器验证（文章页 `/blog/storage-protocols/`、公式页 `/blog/quantum-physics-review/` 与问博客弹窗）：

- **基础功能**：TL;DR、问作者、问博客、分享文案、划词解释、代码解释真实可用；问作者多轮、问博客显示参考来源；首页读者方向推荐正常；frontmatter 开启 `ai.quiz` 后测验可判分、`ai.readNext` 下推荐三篇；页面不存在原地语言切换/重写 UI 或相关 data 属性。
- **模型选择**：文章工具条与问博客弹窗下拉选项与 `models` 一致；切换后 `localStorage` 的 `ai:model` 记住并在请求中携带 `model`，刷新后保持；同一浏览器其他标签页通过 `storage` 事件即时同步下拉；非法存储值或清空回退默认；直接 API 传非法/移除的模型 ID 回退 `deepseek-flash`。
- **全局生效 tooltip**：`#pai-model-tip` / `#ask-model-tip` 存在且 `role="tooltip"`，对应 `select` 的 `aria-describedby` 指向它；hover 与键盘 `focus-within` 时可见，文案为「此设置全局生效」；切换 `html.dark` 后 tooltip 前景/背景色随主题反转且对比清晰；`prefers-reduced-motion` 下无过渡。
- **统一自动重试与错误态**：
  - 可用 Playwright `page.route('/api/ai/chat')` 注入故障：对可重试场景（前 1–2 次返回 502 `upstream_unreachable` 或 SSE `error` 后成功）验证状态文案 `请求未成功，正在重试（1/2）…`、重试前清空 partial、最多 3 次尝试、指数退避，最终成功；`meta/done` 与输出正确。
  - 不可重试场景（400 `bad_request`、429 `rate_limited`、`upstream_auth` 等）确认只发一次请求、不自动重试，直接显示固定中文错误与手动「重试」按钮。
  - 生成中点「停止生成」立即中断（显示「已停止。」），包括处于重试等待时也不会再发下一次请求。
  - 手动重试：TL;DR/分享/问作者/问博客失败后点「重试」成功；问作者/问博客重试不重复追加 user 消息气泡，历史只在成功后写入；代码解释失败后按钮变「重试」；划词解释有「重试」；Quiz/ReadNext/ReaderFit 失败后按钮重新启用。
  - 错误响应/页面/网络请求不泄露上游错误 body、key 或 `Authorization`；DevTools Network 仅同源 `/api/ai/chat`。
- **MathJax 公式划词解释**：在 `/blog/quantum-physics-review/` 拖选行内或块级公式（或双击公式）出现「解释」按钮；请求 payload 的输入/上下文包含 `$...$` 或 `$$...$$` LaTeX 文本；真实 SSE 返回解释；重复同一选择命中 `pai:cache:v1:`（explain-selection version=3）不再发请求。
- **缓存**：重复触发相同 TL;DR/分享/代码解释/Quiz/检查推荐/划词解释命中 `localStorage` `pai:cache:v1:` 且不再发网络请求；错误/中止/空推荐不缓存。
- **写作脚本**：本地 `npm run ai:meta -- --dry` / `npm run ai:alt -- --dry` 可验证（`.ai-cache/` 忽略且不含 key）。
- 若 provider 不支持 `response_format` 或 JSON 解析报错，将 `OPENAI_JSON_MODE` 改为 `off`/`prompt` 后重新部署验证。
- 保存 health JSON、SSE 输出、浏览器日志/截图到仓库外 `evidence/`（不得含真实 key/token）。

## 6. 生产上线（只有用户明确确认后才执行）

1. 把 staging 验证过的 provider vars 同步到生产 `wrangler.jsonc` 的 `vars`；确认 `"name": "blog-zh"`、`"main": "worker/index.ts"`、`"assets.binding": "ASSETS"`、`"run_worker_first": ["/api/*"]`，**不要设置 `AI_MOCK`**。本次生产上线实际采用与 staging 相同的 `the-llm-api` VPC 配置（`wrangler.jsonc` 顶层 `vpc_services` 绑定 `AI_UPSTREAM`，vars 为 USTC LLM API 三模型配置），结果见第 8 节。
2. 写入生产 Worker secret：`npx --yes wrangler@4 secret put OPENAI_API_KEY --config wrangler.jsonc`（或由 `deploy.yml` 可选步骤同步）。
3. 评审 diff（确认无 `.dev.vars`、无真实 key、无无关文件）并通过 PR 合并 `feat/astro-ai` → `main`；push `main` 触发 `deploy.yml` 原地更新生产 Worker `blog-zh`（保留现有自定义域/路由）。
4. 上线后验证：`curl -s https://al7ex.top/api/ai/health` 返回 `mode: "live", configured: true, model: "<模型>"`；浏览器实测文章页 TL;DR/问作者/问博客/分享/划词解释（含 MathJax 公式）/代码解释/Quiz/ReadNext/ReaderFit、模型下拉与 tooltip、自动重试与手动重试、停止生成、移动端弹窗、亮暗主题；确认静态页面、`/llms.txt`、Pagefind 正常。
5. 回滚：`npx --yes wrangler@4 rollback --config wrangler.jsonc` 或 Cloudflare Deployments 回滚上一版本；配置问题则在 `main` 上回退 `wrangler.jsonc` 提交后重新部署（不要 force push）。

## 7. 错误码与排查

| 现象/错误码 | 可能原因 | 处理 |
| --- | --- | --- |
| `403 forbidden_origin` | Origin 不同源且不在 `ALLOWED_ORIGINS`，或 cross-site | 用站点同源访问；本地开发加 dev Origin 到 `ALLOWED_ORIGINS` |
| `503 no_key` | `AI_MOCK` 未开且：`bearer` 模式无 `OPENAI_API_KEY`，或 `OPENAI_AUTH_MODE=none` 但缺 `OPENAI_BASE_URL`/`OPENAI_MODEL` | 默认 `bearer` 时 `wrangler secret put OPENAI_API_KEY --config <staging/prod>` 后重新部署；`none` 仅本地无鉴权测试时补齐 base/model |
| `502 upstream_auth` | 上游 401/403（key 错/无权限；CF Workers AI token 缺权限） | 核对 Worker secret 与 provider 权限；客户端不自动重试 |
| `503 upstream_rate_limited` / `429 rate_limited` | 上游 429/额度耗尽，或站点自身限流（20 次/60 秒/IP 近似值，响应带 `Retry-After: 60`） | 稍后重试/换模型/提高配额；客户端不自动重试这些错误，显示固定中文错误与手动重试 |
| `504 upstream_timeout` | 非流式总时长超过 `UPSTREAM_TIMEOUT_MS`，或 SSE 空闲超过该值 | 检查网络/base URL；慢 provider 适当调大 `UPSTREAM_TIMEOUT_MS`（默认 120000）；客户端自动重试可重试错误 |
| `502 upstream_unreachable` | 无法连接上游（VPC/Tunnel/网络），或 SSE 在终止标记前中断 | 检查 base URL 与 VPC binding；Worker 返回固定 502 不泄露 detail；客户端对 `upstream_unreachable` 自动重试（最多 3 次尝试）并显示「连接中断，回答可能不完整，请重试。」 |
| `502 upstream_truncated` | 上游 `finish_reason` 为 `length`/`max_tokens`/`max_output_tokens`（reasoning+输出耗尽） | 前端提示「AI 返回内容过长被截断，请重试。」；客户端自动重试，仍失败可调大对应 `maxTokens` |
| `502 empty_response` | 上游 200 无文本 | 检查模型/`response_format`；设 `OPENAI_JSON_MODE=off` 或 `prompt`；客户端自动重试 |
| `400 bad_request` / `413 payload_too_large` | 字段/体积超限（body 512KB、prompt 2000、input 48000、system 4000、history 8×4000、maxTokens 64..16384） | 缩短输入/调整配置；客户端不自动重试 4xx |
| `400 bad_request`（SSE `error`） / `bad_json` | 上游返回无法解析的 JSON 或 SSE 中途错误 | 客户端对 `bad_json`/`stream_error` 自动重试；仍失败检查 `OPENAI_JSON_MODE` 与模型 |
| 请求模型未生效 | 请求 `model` 不在 `AI_ALLOWED_MODELS`/默认模型内（非法值静默回退默认，不报错） | 核对 `/api/ai/health` 的 `models` 与 `src/ai.config.ts` 的 `models`/`defaultModel` 一致 |
| 页面显示 Mock | `AI_MOCK=1` 仍在 | staging 真实测试/生产配置中删除该 var |
| Cloudflare API `GET .../connectivity/directory/services` 403 `code: 10000 Authentication error` | 当前 token 缺 `Connectivity Directory Read` / `Bind` / `Admin` | 给部署 token 增加对应权限后重试 |
| `wrangler deploy` 添加 `vpc_services` 失败 | token 缺 `Connectivity Directory Bind`（`vpc_networks` 需 `Connectivity Directory Admin`） | 补权限；或先用不带 VPC binding 的配置部署 staging |

## 8. 当前状态与验证结果

历史里程碑（保留）：

- 插件仓库 `astro-pure-ai` 已创建并推送 `main`（上一轮 `42cae74`）。
- `the-llm-api`（service_id `01a2814e-002d-7351-ad7b-1abd5e721302`）VPC Service 配置生效：host `api.llm.ustc.edu.cn`，http/80 + https/443，TLS `verify_full`。
- 上一轮（`blog-zh` HEAD `5223c17`，staging run 48，`Current Version ID: 00eeeb68-4ba3-427c-b25c-3c395b4a8ff9`）已验证 health live/vpc/model `deepseek-flash`/3 个 models，及跨标签页模型同步（证据 `evidence/vpc/cross-tab-sync-20261217/`）。
- 临时 Cloudflare 探测工作流/脚本已清除；部署只保留正式 `deploy.yml` 与 `deploy-staging.yml`；仓库 secret `OPENAI_API_KEY` 已配置，所有日志/文档/证据均未包含 key 值。

本轮改动（`blog-zh` 代码提交 `2c165ca`，已合并到 `main` `d467a10`；生产配置提交 `7b91a8d`；插件仓库 `main` 已同步；staging run 95，`Current Version ID: 8f0c39ea-f40f-473c-8cf3-ac3a87394bd5`）：

- 彻底移除原地语言重写能力（UI/按钮/下拉、相关前端代码与配置、frontmatter 字段、测试/文档/缓存键/事件），其它 AI 功能与通用错误归一化保留。
- 模型下拉新增可访问 tooltip「此设置全局生效」（`#pai-model-tip`/`#ask-model-tip`，亮暗主题一致）。
- `ask()` 增加统一有限自动重试（默认 3 次尝试、指数退避、不重试 4xx/限流/取消、abort 可中止退避）；所有组件具备清晰错误态与手动重试入口，问作者/问博客重试不重复 user 消息且历史只在成功后写入。
- Worker 审计修复：body 上限 512KB、超时默认 120s 并区分非流式总超时与 SSE 空闲超时、`error:null`/`errors` 解析、独立 `TextDecoder`、content-type 小写、VPC binding 复用同一超时/错误映射、限流 429 带 `Retry-After: 60`；Worker 对上游 POST 不自动重试，偶发 `upstream_unreachable` 502 由客户端统一重试覆盖。
- `ExplainSelection` 支持 MathJax 公式（TeX 提取、规范化定界符、拖拽/双击兜底、公式 rect 定位、上下文含公式、缓存 version=3）。
- 本地验证：单测 74 项全过（config 4 + worker 37 + client 23 + scripts 10）；`npx --yes pnpm@10 build` 通过，`astro check` 66 files 为 0 errors / 0 warnings / 0 hints，产出 40 页；Vite 构建日志仅有 2 条来自 `node_modules/.pnpm/zod@4.6.7/...` 依赖注释的 `[WARN]`（以及既有 markdown plugin 弃用提示），非项目代码告警。

本轮部署与 staging 实测结果：Forgejo Actions `deploy-staging.yml` run 95（job 101 / task 98，head `2c165ca`）success，部署日志 `Uploaded blog-zh-ai-staging`，`Current Version ID: 8f0c39ea-f40f-473c-8cf3-ac3a87394bd5`。`/api/ai/health` HTTP 200：`ok:true`、`mode:live`、`configured:true`、`model:deepseek-flash`、`models:["deepseek-flash","qwen-flash","glm-5.3-flash"]`、`rateLimit:true`、`vpc:true`（time `2026-12-17T07:31:00.305Z`）。API 边界检查：禁止 Origin -> 403 `forbidden_origin`、非法 JSON -> 400 `bad_request`、>512KB body -> 413 `payload_too_large`、GET `/api/ai/chat` -> 405 `method_not_allowed`。Playwright 对 staging 11/11 场景通过：无翻译 UI/属性；模型 tooltip `role="tooltip"` + `aria-describedby`、hover/focus 可见、亮/暗对比 19.4 / 18.81；TLDR 3 次自动重试（含 partial 流中断与 502，退避 710ms/1286ms，清空 partial 后成功）；问作者 `upstream_auth` 不自动重试、手动重试成功且不重复 user 消息、重试请求 history=0、后续追问 history=2；`bad_request`/`rate_limited` 不自动重试且手动重试成功；问博客退避等待中停止（1 次请求、状态「已停止。」、可手动重试成功、不重复 user 消息、sources=3）；MathJax 公式真实拖选解释请求含 `$R_{nl}(r)$` 与上下文 LaTeX，真实 Worker SSE 200 `text/event-stream` 正常返回，缓存键 `explain-selection:v3`，再次解释 0 新请求且结果一致，块级公式 mock 包含 `$$...$$`；CodeExplain 502 自动重试、Share/ReadNext/ReaderFit/跨标签页模型同步/问博客 `/llms.txt` 回退均通过。证据目录：工作区 `evidence/vpc/run95-20261217/`（`playwright-result.json`、`health.json`、`api-boundary/`、截图、脱敏部署摘要；完整 CI 日志不入库）。

生产上线与实测结果（2026-12-17）：PR #1（`feat/astro-ai` → `main`）已合并，合并提交 `d467a10`；首次生产部署 run 97（`Current Version ID: e302505e-bcf6-4204-bc93-3a06cd23aef7`）已带上新代码与 UI，但生产 `wrangler.jsonc` 仍为模板默认 `api.openai.com` / `gpt-4o-mini`，实测 `/api/ai/chat` 返回 502 `upstream_auth`。随后在 `main` 提交 `7b91a8d`，将生产 `wrangler.jsonc` 同步为与 staging 一致并经实测的 `the-llm-api` VPC 上游配置（顶层 `vpc_services` 绑定 `AI_UPSTREAM`，`OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1`、`OPENAI_MODEL=deepseek-flash`、`AI_ALLOWED_MODELS=deepseek-flash,qwen-flash,glm-5.3-flash`、`OPENAI_JSON_MODE=response_format`，无 `AI_MOCK`），触发 `deploy.yml` run 98 success，`Current Version ID: 14ab36c2-c47c-48a4-8a6e-7e98b6ccf6ad`。部署后 `https://al7ex.top/api/ai/health` HTTP 200：`ok:true`、`mode:live`、`configured:true`、`model:deepseek-flash`、`models:["deepseek-flash","qwen-flash","glm-5.3-flash"]`、`rateLimit:true`、`vpc:true`。真实 `/api/ai/chat` SSE：首次探针返回瞬态 502 `upstream_unreachable`，重试返回 HTTP 200 `text/event-stream; charset=utf-8`（`meta` 为 `mode:live`/`model:deepseek-flash`、12 个 `delta`、`done` 文本 48 字符、`[DONE]`、无 error），偶发瞬态错误由客户端有限重试覆盖。生产 Playwright 检查通过：文章页 `ask-blog`/`post-ai-tools`/`explain-selection`/`code-explain`/`read-next` 正常，`quiz` 默认不渲染；模型下拉选项为站点默认 + `qwen-flash`/`glm-5.3-flash`；`#pai-model-tip`/`#ask-model-tip` 为 `role="tooltip"` 且 `aria-describedby` 正确、hover 可见；无翻译控件/`rewrite` 标记；`/llms.txt`、`/llms-full.txt`、`/pagefind/pagefind.js` 均 200；恶意 Origin 返回 403。生产证据目录：工作区 `evidence/vpc/prod-20261217/`（`health-run98.json`、`chat-sse.*`、`check-prod-result.json`、`prod-article.png`、`summary.txt`）。

剩余事项：

1. **生产已上线**：2026-12-17 已合并 PR #1 并同步生产 VPC 配置重新部署（见上）；回滚可用 `wrangler rollback` 或回退配置提交后重新部署，不要 force push；后续文档提交由 `deploy.yml` 自动重新部署（代码/配置不变）。
2. **已知限制**：SSE 无总时长硬上限，仅连接/空闲超时（默认 120s，可调）；`quiz` 需文章 frontmatter `ai.quiz: true` 才渲染；`ReaderFit`/空推荐不缓存，`AskBlog` 对话不缓存；`ai:alt` 多模态真实上游未验证；staging/生产上游偶发瞬时失败由客户端有限重试覆盖。
3. **非阻塞观测**：MathJax 公式拖选/双击时浏览器记录外部 CDN `mathjax@4/tex-svg-nofont.js` 内部 `addSpeech` 的 `Cannot read properties of undefined (reading 'length')`，以及站点既有的 `MathJax.startup.output.clearCache is not a function` 提示；拖选、解释与缓存均正常，不由本次前端代码触发。

## 9. 安全提醒

- 不提交 `.dev.vars`、`wrangler secret` 值、Forgejo token、Cloudflare API token、provider key；`.gitignore` 应忽略 `.dev.vars` / `.dev.vars.*` 并保留 `!.dev.vars.example`。
- Workers Rate Limiting 是近似限流；免费额度敏感时可在前面加 Turnstile，或用 Durable Objects / Cloudflare AI Gateway 做严格配额。
- Worker 错误映射不返回上游 body/key；客户端只按 code 显示固定中文文案。
- 上游 SSE keepalive 注释被 Worker 忽略；慢速长流只要持续有 chunk/keepalive 就不会被空闲超时误杀；客户端断开/停止会 abort 上游。
- `OPENAI_AUTH_MODE=none` 仅用于无 key 本地/匿名测试或自托管无鉴权端点，**不是生产默认**；生产真实 provider 保持 `bearer` + Worker secret。第三方匿名端点无 SLA、严格限流，只发公开内容/无害提示。

## 10. 本轮核对清单

- 单测：config 4 + worker 37 + client 23 + scripts 10 = 74 项 PASS（`node --experimental-strip-types` / `node scripts/ai-scripts-unit-test.mjs`，无真实 key；覆盖配置默认值与模型选择、Worker 校验/限流/Origin/转发/SSE/超时/abort/body 上限/鉴权/VPC/maxTokens/模型白名单/截断/JSON mode/`error:null`/并发 SSE decoder、客户端 keepalive/错误/截断/abort/JSON fallback/缓存 TTL 与剪枝/模型跨标签页同步/围栏 JSON/统一自动重试与退避/不重试分类/abort 中断退避、写作脚本等）；`scripts/ai-scripts-unit-test.mjs` 起临时本地 mock 上游验证 `ai:meta --dry` / `ai:alt --dry` 并清理 `.ai-cache` 新文件。
- 构建：`npx --yes pnpm@10 build` 通过（`astro check` 0 errors / 0 warnings / 0 hints，40 pages；Vite 仅依赖 zod 4.6.7 注释级 `[WARN]`）。
- 组件 DATA 属性：`PostAiTools` 根含 `data-max-tokens-share`、`data-default-model`、`data-endpoint` 与模型下拉/tooltip；`ReadNext`/`ReaderFit` 读 `data-index`（`/llms.txt`）；`Quiz` 默认不渲染（`ai.quiz: true` 才渲染）；`CodeExplain`/`ExplainSelection` 由 bottom slot 挂载；首页含 `reader-fit`；问博客弹窗有 `select[data-model]` 与 `#ask-model-tip`。
- staging 实测结果：run 95（`2c165ca`）/Version `8f0c39ea-f40f-473c-8cf3-ac3a87394bd5`；health 200 `live`/`vpc:true`/`deepseek-flash`/3 models；API 边界 403/400/413/405；Playwright 11/11 场景通过（详见第 8 节与工作区 `evidence/vpc/run95-20261217/playwright-result.json`）。
- 生产实测结果：run 98（生产配置 `7b91a8d`）/Version `14ab36c2-c47c-48a4-8a6e-7e98b6ccf6ad`；health 200 `live`/`vpc:true`/`deepseek-flash`/3 models；真实 `/api/ai/chat` SSE 200（12 个 `delta`、`done`、`[DONE]`）；Playwright 生产页面 AI 元素、模型选项、tooltip 与无翻译 UI 检查通过；证据见工作区 `evidence/vpc/prod-20261217/`（详见第 8 节）。
- 写作脚本：`--dry` 不改文件；无 key 时 `requireKey` 打印固定提示并 exit 1；缓存不写 key、错误不回显上游 body。`ai:alt` 只处理本地图片，运行前确认上游可信。仅用临时 mock 上游完成 `--dry` 单测，未用真实 key 写入真实文章，也未验证 `ai:alt` 多模态真实上游。
