# blog-zh AI 上线手册（staging 优先，生产需确认）

适用目录：`final/blog-zh/`（本地分支 `feat/astro-ai`，基线 `5979052`，远端 `origin = https://git.lixinchen.com/xinchengo/blog-zh.git`；本地 `main` 保持不动）。独立插件仓库：`astro-pure-ai/`（本地 `main`，远端 `https://git.lixinchen.com/xinchengo/astro-pure-ai.git`，已创建并推送）。

**原则**：只推特性分支与 staging，`main` 绝不直接 push/合并；生产上线必须等 staging 用真实 LLM 流式验证通过且用户明确确认。所有命令都不包含真实密钥。

## 0. 凭证与命名清单

| 项目 | 要求/名称 | 说明 |
| --- | --- | --- |
| Forgejo token | scope 至少 `read:repository` + `write:repository` | 当前 public-only token 不能读私有 `blog-zh`、不能创建/推送仓库（会 403 / `token scope is limited to public users`）。写入 `~/.netrc` 后 `chmod 600 ~/.netrc`，绝不放进仓库/命令参数/日志 |
| Forgejo 新仓库 | `git.lixinchen.com/xinchengo/astro-pure-ai` | 通过网页或 API 创建空仓库（建议私有），用于 push 插件 `main` |
| `CLOUDFLARE_API_TOKEN` | **仅 CI 仓库 secret**（Workers Scripts Edit 或 Workers Admin；Workers VPC 绑定还需 Connectivity Directory 权限，见下） | 供 Forgejo Actions 的 `deploy.yml` / `deploy-staging.yml` 部署与写 secret；**不是** Worker var/secret；不要提交到仓库 |
| Workers VPC 权限 | Cloudflare API token / 账号角色 | 查询/列出 VPC Service 与 Tunnel：`Connectivity Directory Read`；绑定已有 VPC Service（`vpc_services`）：`Connectivity Directory Bind`；创建/修改/删除 VPC Service 或直接用 `vpc_networks` 绑 Tunnel：`Connectivity Directory Admin`。只部署普通 Worker（无 VPC binding）不需要这些权限 |
| Cloudflare Account ID | `32bf9d1a93caa9d52f5b4a1b1e099a23` | 非密钥，工作流中已内联；也可改成 `${{ secrets.CLOUDFLARE_ACCOUNT_ID }}` |
| `OPENAI_API_KEY` | **Worker secret** | 上游 provider key；staging 用 `npx wrangler@4 secret put OPENAI_API_KEY --config wrangler.staging.jsonc`，生产用 `--config wrangler.jsonc`；本地放未提交 `.dev.vars`（`OPENAI_AUTH_MODE=none` 时不需要且不会发送） |
| `OPENAI_AUTH_MODE` | 可选 Worker var（默认 `bearer`） | `bearer` 需 `OPENAI_API_KEY` 并发送 `Authorization: Bearer`；`none` 仅用于无 key 本地/匿名测试端点或自托管无鉴权端点，完全不发送 `Authorization`（即使有 key），且必须同时配置 `OPENAI_BASE_URL`/`OPENAI_MODEL`；未知值回退 `bearer`；**生产真实 provider 保持 `bearer` + secret，勿在生产 `wrangler*.jsonc` 设 `none`** |
| `OPENAI_BASE_URL` | 可选 Worker var | 例如 `https://openrouter.ai/api/v1` 或 `https://api.cloudflare.com/client/v4/accounts/<ACCOUNT_ID>/ai/v1` |
| `OPENAI_MODEL` | 可选 Worker var | 例如 `nvidia/nemotron-3.5-lightning:free` / `openrouter/free` / `@cf/zai-org/glm-4.7-flash` |
| `OPENAI_JSON_MODE` | 可选 Worker var | `response_format`（默认）/ `prompt` / `off`；provider 不支持 JSON mode 时用 `prompt`/`off` |
| `UPSTREAM_TIMEOUT_MS` | 可选 Worker var | 连接超时与 SSE 空闲超时（毫秒），默认 `45000`，夹取 `50..300000` |
| 仓库 secret `OPENAI_API_KEY`（可选） | 仅 Forgejo 仓库 secret | 若配置，工作流 deploy 后的可选步骤会同步并覆盖对应 Worker secret；若手动 `secret put`，不要同时配置或在别处改不一致 |
| `AI_MOCK` | 仅 staging / 本地 `.dev.vars` | `"1"` 无 Key Mock；**生产 `wrangler.jsonc` 不设置**；staging 做真实 LLM 测试前必须删除或设 `"0"` |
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
- VPC Service 的 `fetch()` 路由由 service 配置的 host/port 决定；`OPENAI_BASE_URL` 的 scheme 决定 tunnel 内 HTTP 或 HTTPS（HTTPS 时 host 作为 Host/SNI），端口被忽略。把 `OPENAI_BASE_URL` 设为该服务期望的 host（例如 `http://the-llm-api.internal/v1` 或 `https://api.openai.com/v1`，以 VPC Service 配置为准）、`OPENAI_MODEL` 设为服务端模型 ID，`OPENAI_API_KEY` 设为该服务的 key。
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

脚本只读本地 git/文件/环境变量是否存在（不显示值）并对 Forgejo 做 GET 探测（不写文件、不 push、不创建仓库、不打印 token）。输出会指出：

- `~/.netrc` 权限、`git.lixinchen.com` 凭据、Forgejo token 是否仍 public-only；
- `blog-zh` 是否可读/可写、`astro-pure-ai` 是否已存在/可写（不存在时提示先创建）；
- 当前分支是否为 `feat/astro-ai`、工作区是否干净、是否存在未提交 `.dev.vars`；
- `CLOUDFLARE_API_TOKEN`/`CLOUDFLARE_ACCOUNT_ID`/`OPENAI_API_KEY` 是否已在当前 shell 设置。

## 2. 创建 `astro-pure-ai` 仓库并推送插件 `main`

1. 在 Forgejo 新建空仓库 `xinchengo/astro-pure-ai`（网页或 API，不初始化 README）。
   API 方式（token 仅从交互式输入/临时环境变量读取，不入历史/仓库）：

   ```bash
   read -rsp 'Forgejo token: ' FORGEJO_TOKEN; printf '\n'
   curl -sS -X POST "https://git.lixinchen.com/api/v1/user/repos" \
     -H "Authorization: token ${FORGEJO_TOKEN}" \
     -H 'Content-Type: application/json' \
     -d '{"name":"astro-pure-ai","private":true,"auto_init":false,"description":"Astro Pure AI blog plugin"}'
   unset FORGEJO_TOKEN
   ```

2. 推送插件 `main`（不要将 token 拼入 remote URL）：

   ```bash
   cd <astro-pure-ai-repo>
   git status --short --branch       # main，工作区干净
   git remote -v                     # 无 origin 时添加：
   git remote add origin https://git.lixinchen.com/xinchengo/astro-pure-ai.git
   git push -u origin main
   ```

## 3. 推送 `blog-zh` 的 `feat/astro-ai`（不碰 `main`）

```bash
cd <blog-zh-repo>
git status --short --branch         # feat/astro-ai，工作区干净，无 .dev.vars
git remote -v                       # origin 已指向 https://git.lixinchen.com/xinchengo/blog-zh.git
git fetch origin
git log --oneline --decorate -5
git log --oneline origin/main -5    # 若私有 main 有新增提交，先核对差异
```

如果 `origin/main` 与本地基线 `5979052` 不同，只在 `feat/astro-ai` 上变基/合并（**绝不 checkout/修改/推送 `main`**）：

```bash
git rebase origin/main
# 冲突时解决后 git add <file> && git rebase --continue
git status --short --branch
git diff --stat origin/main...HEAD
git push -u origin feat/astro-ai    # 只推特性分支
```

- `deploy.yml` 只在 `push main` 时运行，并有 `if: ${{ github.ref == 'refs/heads/main' }}` 保护；push `feat/astro-ai` 不会触发生产部署。
- `deploy-staging.yml` 在 push `feat/astro-ai` 或手动 `workflow_dispatch` 时运行，仅用 `wrangler.staging.jsonc` 部署 `blog-zh-ai-staging`。
- 若 Forgejo Actions 未启用/不可用，用下方本地命令部署 staging。
- **禁止** push `main`、force push 或直接合并覆盖线上。

## 4. 本地构建/单测与 staging 无 Key 冒烟

```bash
cd <blog-zh-repo>
npx --yes pnpm@10 install --frozen-lockfile
npx --yes pnpm@10 build
node --experimental-strip-types scripts/config-unit-test.mjs
node --experimental-strip-types scripts/worker-unit-test.mjs
node --experimental-strip-types scripts/ai-client-unit-test.mjs
npx --yes wrangler@4 deploy --dry-run --config wrangler.jsonc --outdir /tmp/wrangler-dry-run-prod
npx --yes wrangler@4 deploy --dry-run --config wrangler.staging.jsonc --outdir /tmp/wrangler-dry-run-staging
```

确认 `wrangler.staging.jsonc` 仍为 `"AI_MOCK": "1"` 的零 Key 冒烟配置，部署 staging（任选其一）：

```bash
# 方式 A：Forgejo Actions deploy-staging.yml（push feat/astro-ai 或 workflow_dispatch）
# 方式 B：本地 wrangler（先 npx wrangler@4 login，或仅在当前 shell 设置 CLOUDFLARE_API_TOKEN）
CLOUDFLARE_ACCOUNT_ID=32bf9d1a93caa9d52f5b4a1b1e099a23 \
  npx --yes wrangler@4 deploy --config wrangler.staging.jsonc
```

从 wrangler 输出或 Cloudflare 控制台取得 staging 地址 `https://<staging-host>`（通常为 `https://blog-zh-ai-staging.<workers-subdomain>.workers.dev`；若 workers.dev 未开启需先在 Cloudflare 配置访问域名/路由）。

```bash
curl -s https://<staging-host>/api/ai/health
# 期望 ok=true, mode="mock", configured=true, model="mock", rateLimit=true
curl -sN -X POST https://<staging-host>/api/ai/chat \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"用三句话介绍本站","stream":true}'
# 期望 data: {"type":"meta",...} → 多个 delta → done → data: [DONE]
```

浏览器打开 `https://<staging-host>/blog/storage-protocols/`：验证「三句话摘要」「问作者」「问博客」流式输出、Mock 徽标可见、Network 只有同源 `/api/ai/chat` 且无 Key。

## 5. staging 真实 LLM 流式验证

1. 用户提供/确认一个免费的 OpenAI-compatible provider key（推荐 OpenRouter 免费模型，备选 Cloudflare Workers AI REST / Gemini 免费层；模型 ID 以官网实时列表为准）。
2. 修改 `wrangler.staging.jsonc`：删除 `"AI_MOCK": "1"`（或设 `"0"`）；填入上表的 `OPENAI_BASE_URL`、`OPENAI_MODEL`、`OPENAI_JSON_MODE`，必要时加 `UPSTREAM_TIMEOUT_MS`。**不要把 key 写进文件**。
3. 写入 staging Worker secret（交互式粘贴；key 不进入命令行参数/仓库/日志）：

   ```bash
   npx --yes wrangler@4 secret put OPENAI_API_KEY --config wrangler.staging.jsonc
   # 或在 Forgejo 仓库 Secrets 配置 OPENAI_API_KEY，由 deploy-staging.yml 可选步骤同步
   ```

4. 将 staging 配置提交到 `feat/astro-ai` 并 push（触发 staging 重新部署），或本地重新部署：

   ```bash
   git add wrangler.staging.jsonc
   git commit -m "chore(ai): configure staging upstream"
   git push origin feat/astro-ai
   # 或本地：
   CLOUDFLARE_ACCOUNT_ID=32bf9d1a93caa9d52f5b4a1b1e099a23 \
     npx --yes wrangler@4 deploy --config wrangler.staging.jsonc
   ```

5. 验证 health 与真实 SSE：

   ```bash
   curl -s https://<staging-host>/api/ai/health
   # 期望 ok=true, mode="live", configured=true, model="<你的模型>", rateLimit=true, vpc=<是否启用 AI_UPSTREAM binding>
   curl -sN -X POST https://<staging-host>/api/ai/chat \
     -H 'Content-Type: application/json' \
     -d '{"prompt":"用三句话介绍本站","stream":true}'
   # 期望 meta / 真实模型 delta / done / [DONE]；keepalive 注释（如 : OPENROUTER PROCESSING）被忽略
   ```

6. 浏览器验证（文章页 `/blog/storage-protocols/` 与问博客弹窗）：
   - TL;DR、问作者、问博客、分享文案、原地翻译（切换原文恢复）、划词解释、代码解释真实可用；问作者多轮、问博客显示参考来源；首页读者方向推荐正常；frontmatter 开启 `ai.quiz` 后测验可判分、`ai.readNext` 下推荐三篇；
   - 写作脚本可在本地用 `npm run ai:meta -- --dry` / `npm run ai:alt -- --dry` 验证（`.ai-cache/` 忽略且不含 key）；
   - 生成中点「停止生成」立即中断并显示「已停止。」，点「重试」成功且不重复用户消息；
   - 失败/超时/限流场景显示中文错误提示与「重试」按钮，不泄露上游错误 body/key（可在 staging 临时设 `UPSTREAM_TIMEOUT_MS=1000` 或临时错误模型/key 触发；`/api/ai/chat` 返回 `{error:{code,message}}` 或 SSE `error` 事件）；
   - DevTools Network 仅同源 `/api/ai/chat`，无 `Authorization`/key；
   - 若 provider 不支持 `response_format` 或 JSON 解析报错，将 `OPENAI_JSON_MODE` 改为 `off`/`prompt` 后重新部署验证；
   - 保存 health JSON、SSE 输出、浏览器日志/截图到 `evidence/`（不得含真实 key/token）。

## 6. 生产上线（只有用户明确确认后才执行）

1. 把 staging 验证过的 provider vars 同步到生产 `wrangler.jsonc` 的 `vars`；确认 `"name": "blog-zh"`、`"main": "worker/index.ts"`、`"assets.binding": "ASSETS"`、`"run_worker_first": ["/api/*"]`，**不要设置 `AI_MOCK`**。
2. 写入生产 Worker secret：

   ```bash
   npx --yes wrangler@4 secret put OPENAI_API_KEY --config wrangler.jsonc
   # 或在 Forgejo 仓库 Secrets 配置 OPENAI_API_KEY，由 deploy.yml 可选步骤同步（先 deploy 再 secret put）
   ```

3. 评审 diff（确认无 `.dev.vars`、无真实 key、无无关文件）并合并 `feat/astro-ai` → `main`；push `main` 触发 `deploy.yml` 原地更新生产 Worker `blog-zh`（保留现有自定义域/路由）。也可在授权下本地部署 `npx --yes wrangler@4 deploy --config wrangler.jsonc`。
4. 上线后验证：`curl -s https://al7ex.top/api/ai/health` 返回 `mode: "live", configured: true, model: "<模型>"`；浏览器实测 `https://al7ex.top/blog/storage-protocols/` 的 AI 功能（TL;DR/问作者/问博客/分享/翻译/划词解释/代码解释等）、停止/重试、移动端弹窗、亮暗主题；确认静态页面、`/llms.txt`、Pagefind 正常。
5. 回滚：`npx --yes wrangler@4 rollback --config wrangler.jsonc` 或 Cloudflare Deployments 回滚上一版本；配置问题则在 `main` 上回退 `wrangler.jsonc` 提交后重新部署（不要 force push）。若只是 provider/key 问题：修正 Worker secret 或切换 `OPENAI_MODEL`/`OPENAI_JSON_MODE` 后重新 `wrangler deploy`；不要删除 Worker。

## 7. 错误码与排查

| 现象/错误码 | 可能原因 | 处理 |
| --- | --- | --- |
| `403 forbidden_origin` | Origin 不同源且不在 `ALLOWED_ORIGINS`，或 cross-site | 用站点同源访问；本地开发加 dev Origin 到 `ALLOWED_ORIGINS` |
| `503 no_key` | `AI_MOCK` 未开且：`bearer` 模式无 `OPENAI_API_KEY`，或 `OPENAI_AUTH_MODE=none` 但缺 `OPENAI_BASE_URL`/`OPENAI_MODEL` | 默认 `bearer` 时 `wrangler secret put OPENAI_API_KEY --config <staging/prod>` 后重新部署；`none` 仅本地无鉴权测试时补齐 base/model |
| `502 upstream_auth` | 上游 401/403（key 错/无权限；CF Workers AI token 缺权限） | 核对 Worker secret 与 provider 权限 |
| `503 upstream_rate_limited` | 上游 429/额度耗尽 | 稍后重试/换模型/提高配额；前端提示繁忙 |
| `504 upstream_timeout` | 连接或 SSE 空闲超时超过 `UPSTREAM_TIMEOUT_MS` | 检查 base URL/网络；慢 provider 适当调大超时 |
| `502 upstream_unreachable` | 无法连上游，或流无终止标记中断 | 检查 base URL；前端提示「连接中断，回答可能不完整，请重试。」 |
| `502 empty_response` | 上游 200 无文本 | 检查模型/`response_format`；设 `OPENAI_JSON_MODE=off` 或 `prompt` |
| `400/413/429 rate_limited` | 字段/体积超限或站点限流（20 次/60 秒/IP 近似值） | 缩短输入、稍后重试 |
| 页面显示 Mock | `AI_MOCK=1` 仍在 | staging 真实测试/生产配置中删除该 var |
| Cloudflare API `GET .../connectivity/directory/services` 403 `code: 10000 Authentication error` | 当前 token 缺 `Connectivity Directory Read` / `Bind` / `Admin`（列出 VPC Service 至少需要 Read，绑定已有 Service 至少需要 Bind） | 给部署 token 增加对应权限（推荐 `Connectivity Directory Bind`，可按需 `Admin`）后重试 |
| `wrangler deploy` 添加 `vpc_services` 失败（权限/认证错误） | token 缺 `Connectivity Directory Bind`（`vpc_networks` 直接绑 Tunnel 需 `Connectivity Directory Admin`） | 补权限；或先用不带 VPC binding 的配置部署 staging |

## 8. 当前状态与验证结果

已完成并验证：

- `astro-pure-ai` 仓库已推送 `main`（`c238614` 已同步实测 `the-llm-api` VPC Service、`https://api.llm.ustc.edu.cn/v1`、`deepseek-flash` 示例配置，并包含本轮扩展组件/Worker/写作脚本及 JSON 自动 SSE 流式与默认 `maxTokens` 修正）；`blog-zh` 的 `feat/astro-ai` 已推送（最新 `061bf67`），`main` 未改动（远端仍为基线 `5979052`）。
- 临时 Cloudflare 探测工作流/脚本已清除；部署只保留正式 `deploy.yml` 与 `deploy-staging.yml`。
- Forgejo 仓库 secret `OPENAI_API_KEY` 已写入（来自授权提供的第二个 token，未回显、未入库），`deploy-staging.yml` 已同步为 staging Worker secret。run76 经 `the-llm-api` VPC Service 实测 token2：`POST https://api.llm.ustc.edu.cn/v1/chat/completions`（model `deepseek-flash`，非流式）HTTP 200、`GET /v1/models` HTTP 200（模型列表包含 `deepseek-flash`）。证据 `evidence/vpc/run76`。
- `the-llm-api`（service_id `01a2814e-002d-7351-ad7b-1abd5e721302`）最新配置已生效：host `api.llm.ustc.edu.cn`，http/80 + https/443，TLS `verify_full`，updated_at `2026-12-17T00:49:44Z`，经 tunnel `66cfa594-24e4-4819-8d79-cbf2a9456d3f`。另一 Service `llm-api`（`01a28148-db5f-7cc0-a305-d09c1290ea90`，127.0.0.1:8790 HTTP）不再用于 staging。
- `deploy-staging.yml` 最近一次部署成功：staging Worker `blog-zh-ai-staging` 地址 `https://blog-zh-ai-staging.x7o.workers.dev`；`wrangler.staging.jsonc` 已删除 `AI_MOCK`，指向 `the-llm-api`、`OPENAI_BASE_URL=https://api.llm.ustc.edu.cn/v1`、`OPENAI_MODEL=deepseek-flash`、`OPENAI_JSON_MODE=response_format`。
- staging 实测（沙箱 HTTP/80 访问 + WebFetch 复核 HTTPS `/api/ai/health`）：
  - `GET /api/ai/health` → 200 `{"ok":true,"mode":"live","configured":true,"model":"deepseek-flash","rateLimit":true,"vpc":true}`；
  - `POST /api/ai/chat` SSE 对话 → 200 `text/event-stream`，`meta(mode:"live",model:"deepseek-flash")` → `delta` → `done` → `[DONE]`；
  - 三句话摘要（TLDR payload）与问作者（author persona payload）SSE → 均 200，live SSE 完整返回；
  - 扩展功能真实验证（run 81 / `061bf67`，证据 `evidence/vpc/run81/`）：`/api/ai/chat` 以 `stream:true` 验证翻译 `{blocks:[...]}`、测验 `{questions:[...]}`、划词解释、代码解释、分享 `{x,thread,linkedin}`、ReadNext/ReaderFit `{picks:[3]}` 均 200 且 JSON 可解析（耗时约 6–69s，`deepseek-flash` reasoning 模型；偶发瞬时 `upstream_unreachable` 重试可成功；staging 每 IP 20 次/60s 限流）；文章/首页 HTML 标记与 token 属性均符合预期。`deepseek-flash` 会输出 reasoning tokens，默认 `maxTokens` 已提高为 tldr 600、author/askBlog 700、explainSelection/explainCode 1000、share/translate/quiz/readNext/readerFit 4000（可在 `src/ai.config.ts` 或组件 `config` prop 于 Worker 上限 4096 内调整）；前端 `ask()` 的 `json: true` 请求自动走 SSE 流式传输并在结束后解析 JSON，避免 reasoning 模型超过 Worker 非流式超时。证据 `evidence/vpc/live2/`、`evidence/vpc/run81/`。
- 扩展功能（本轮）：`src/ai.config.ts` 增加 `languages`（en/zh-Hans/es/ja/de/fr/pt-BR）与 10 项 `maxTokens`；`ai.ts` 增加 `parseJsonLoose`/`sanitizeHtml`/`rewriteBlocks`/`restoreBlocks`/`getArticleText`/`copyText`；`PostAiTools` 增加分享草稿（X/Thread/LinkedIn）与原地翻译（语言下拉，分批 6000 HTML 字符，失败/原文恢复）；新增 `ReadNext`/`ReaderFit`/`ExplainSelection`/`CodeExplain`/`Quiz` 组件；`content.config.ts` 与 `BlogPost.astro` 增加 frontmatter `ai` 开关与 `takeaways` 要点速览；首页新增 `ReaderFit`；新增 `scripts/lib.mjs`、`ai-meta.mjs`、`ai-alt.mjs`（`.ai-cache/` 已忽略）；Worker `maxTokens` 上限提升为 4096 并支持解析围栏 JSON；前端 `json: true` 请求自动走 SSE 流式；默认 `maxTokens` 为 `tldr` 600、`author`/`askBlog` 700、`explainSelection`/`explainCode` 1000、`share`/`translate`/`quiz`/`readNext`/`readerFit` 4000。单测 66 项全过，`pnpm build`（astro-pure check + astro check + astro build）0 error/0 warning；插件 `astro-pure-ai` `main` 与 `blog-zh` `feat/astro-ai` 同步更新并推送 staging 验证（详见 `AI_INTEGRATION.md` 当前状态与 `evidence/vpc/`）。
- 本地无 key 真实验证（Round 4）：`wrangler dev` 用 OVHcloud AI Endpoints 匿名端点（`OPENAI_AUTH_MODE=none`，临时 `.dev.vars` 已删除）跑通 live health、非流式、流式 SSE 与浏览器三项功能；证据 `evidence/round4-*` 与 `REPORT.md` 第 11 节。
- 临时诊断 Worker 已清理（workflow cleanup 成功）；所有日志/仓库/文档均未包含 key 值。

剩余事项：

1. **生产上线未进行**：`main` 保持基线未动；正式上线前请按第 5 节做浏览器全功能验证（含新增翻译/分享/解释/推荐/测验与写作脚本实测），确认后再按第 6 节合并上线。

## 9. 安全提醒

- 不提交 `.dev.vars`、`wrangler secret` 值、Forgejo token、Cloudflare API token、provider key；`.gitignore` 应忽略 `.dev.vars` / `.dev.vars.*` 并保留 `!.dev.vars.example`。
- Workers Rate Limiting 是近似限流；免费额度敏感时可在前面加 Turnstile，或用 Durable Objects / Cloudflare AI Gateway 做严格配额。
- Worker 错误映射不返回上游 body/key；客户端只按 code 显示固定中文文案。
- 上游 SSE keepalive 注释被 Worker 忽略；慢速长流只要持续有 chunk/keepalive 就不会被空闲超时误杀；客户端断开/停止会 abort 上游。
- `OPENAI_AUTH_MODE=none` 仅用于无 key 本地/匿名测试或自托管无鉴权端点，**不是生产默认**；生产真实 provider 保持 `bearer` + Worker secret，勿在生产/staging `wrangler*.jsonc` 设 `none`。第三方匿名端点无 SLA、严格限流（实测每 IP/模型每年 1 次，429 按 `retry-after` 或换模型），只发公开内容/无害提示，不要发送隐私信息。


## 10. 新增功能与写作脚本核对（本轮）

- 单测：config 4 + worker 33 + client 19 + scripts 10 = 66 项 PASS（`node --experimental-strip-types` / `node scripts/ai-scripts-unit-test.mjs`，无真实 key）；`scripts/ai-scripts-unit-test.mjs` 起临时本地 mock 上游验证 `ai:meta --dry` / `ai:alt --dry` 并清理 `.ai-cache` 新文件。
- 构建：`npx --yes pnpm@10 build` 通过（Astro check 0 errors / 0 warnings）。
- 组件 DATA 属性：`PostAiTools` 根含 `data-max-tokens-share`/`data-max-tokens-translate`/`data-endpoint`；`ReadNext`/`ReaderFit` 读 `data-index`（`/llms.txt`）；`Quiz` 默认不渲染（`ai.quiz: true` 才渲染）；`CodeExplain`/`ExplainSelection` 由 bottom slot 挂载；首页含 `reader-fit`。
- staging 已验证（run 81，证据 `evidence/vpc/run81/`）：health 为 live/configured/`deepseek-flash`/`vpc:true`；文章 HTML 含 `data-act="share"`、`data-translate`、`data-max-tokens-share="4000"`/`data-max-tokens-translate="4000"`、`read-next`/`code-explain`/`explain-selection` 标记，首页含 `AI 推荐`/`reader-fit`（`quiz` 默认关闭未渲染）；真实 `/api/ai/chat` 以 `stream:true` 覆盖翻译、分享、测验、ReadNext、ReaderFit、划词解释、代码解释并返回可解析结果（reasoning 模型耗时约 6–69s）。尚未运行真实浏览器 UI 交互验证。
- 写作脚本：`--dry` 不改文件；无 key 时 `requireKey` 打印固定提示并 exit 1；缓存不写 key、错误不回显上游 body。`ai:alt` 只处理本地图片，运行前确认上游可信。仅用临时 mock 上游完成 `--dry` 单测，未用真实 key 写入真实文章，也未验证 `ai:alt` 多模态真实上游。
