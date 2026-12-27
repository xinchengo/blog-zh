# 与上游 Astro Pure 的差异

本文档集中记录本仓库相对上游 astro-pure 主题的功能与实现差异，供后续开发/Agent 操作时快速了解定制点。

**维护约定**：新增、修改或移除与上游有差异的功能（AI、封面、字体、Math、Mermaid、写作预览、排版、部署等）时，同步更新本文档（已列入 `AGENTS.md` 工作流）。

## 对比基准

- **上游模板仓库**：[cworld1/astro-theme-pure](https://github.com/cworld1/astro-theme-pure)。本文对比基于 2026-12-24 的 GitHub `main`（HEAD `0c46ead`），可能晚于实际 fork 点；站点级文件（BaseHead、layouts、pages、plugins、astro/uno 配置）需对照该仓库。
- **上游 npm 包**：`astro-pure@1.4.9`（`node_modules/astro-pure/`），提供组件库与集成。组件级差异可直接与本地包 diff。注意：npm 包本身**不含数学支持**，KaTeX 等属于模板层配置。
- 本地未配置上游 git remote；如需可复现 diff，可添加 upstream remote 或下载模板 tagged 归档到独立目录。
- AI 部分另有权威文档：[`AI_INTEGRATION.md`](../AI_INTEGRATION.md)（集成说明）与 [`docs/AI_GO_LIVE.md`](AI_GO_LIVE.md)（上线手册），本文只做摘要。

## 差异总览

| 功能 | 上游 | 本仓库 | 关键文件 |
| --- | --- | --- | --- |
| AI 能力 | 无 | 同源 Worker 全套 AI 功能 | `src/ai.config.ts`、`src/scripts/ai.ts`、`src/components/ai/`、`worker/index.ts` |
| 随机封面 | 无（仅 `heroImage`） | 默认随机封面，可 opt-out | `src/utils/randomCover.ts`、`Hero.astro`、`PostPreview.astro` |
| 字体 | Satoshi（fontshare） | Inter（fontsource）+ 中文栈 | `astro.config.ts`、`src/components/BaseHead.astro` |
| 数学公式 | KaTeX 构建时渲染 | MathJax 4 客户端渲染 | `src/plugins/remark-arithmatex.ts`、`public/javascripts/mathjax.js` |
| Mermaid | 无 | astro-mermaid + 主题同步 | `astro.config.ts`、`src/layouts/BaseLayout.astro` |
| 写作预览 | 无 | `dev:md` 增量热更新 | `writing.ts`、`writing-client.js` |
| 提示框语法 | MDX `<Aside>` 组件 | remark-directive `:::note` 等 | `src/plugins/remark-pure-asides.ts` |
| 引用块强调 | 无 em 规则（整块斜体） | 块内 em 正体 + 着重号 | `src/assets/styles/global.css` |
| LLM 发现端点 | 无 | `llms.txt` / `llms-full.txt` | `src/pages/llms*.txt.ts` |
| 部署 | Vercel SSR | Cloudflare Workers 静态 + Forgejo CI | `wrangler*.jsonc`、`.forgejo/workflows/` |
| 主题色 | 默认调色板 | 自定义 HSL 调色板 | `src/assets/styles/app.css` |

## 1. AI 能力（上游无）

同源 Cloudflare Worker（`/api/ai/chat`）提供：TL;DR、问作者（多轮）、问博客（Pagefind 检索 + 引用来源）、分享文案、划词解释（支持 MathJax 公式 TeX 提取）、代码解释、测一测、接下来阅读、首页读者方向推荐。配套：

- **模型选择**：`defaultModel: deepseek-flash`，白名单 `deepseek-flash`/`qwen-flash`/`glm-5.3-flash`，`localStorage ai:model` 持久化 + 跨标签页同步，Worker 侧 `AI_ALLOWED_MODELS` 校验。
- **统一缓存**：`pai:cache:v1:` 版本化信封，TTL 7 天、最多 80 条，只缓存校验通过的成功结果。
- **统一重试**：`ask()` 默认 2 次重试、指数退避，仅重试瞬态错误；组件错误态 + 手动重试。
- **Worker 加固**：body ≤512KB、prompt/input/history/maxTokens 限额、120s 超时（非流式总超时 vs SSE 空闲超时）、限流 20 次/60 秒/IP、VPC Service binding、固定错误码不泄露上游。
- **frontmatter**：`ai: {tldr, askAuthor, quiz, readNext}` 与 `takeaways`（`src/content.config.ts`）。
- **写作脚本**：`pnpm ai:meta`（description/tags/takeaways）、`pnpm ai:alt`（图片 alt），缓存在 `.ai-cache/`。
- **挂载点**：`BlogPost.astro`（header PostAiTools + 要点速览，bottom Quiz/ReadNext/CodeExplain/ExplainSelection）、`index.astro`（AI 推荐）、`BaseLayout.astro`（全局 AskBlog）。
- **测试**：74 项无 key 单测（config/worker/client/scripts）+ 浏览器 smoke/a11y/states 脚本。
- 不包含原地语言重写功能（已明确移除）。UI/Helpers 改编自 `fengyiqicoder/astro-ai-starter`（MIT，见 `THIRD_PARTY_NOTICES.md`）。

详见 [`AI_INTEGRATION.md`](../AI_INTEGRATION.md) 与 [`docs/AI_GO_LIVE.md`](AI_GO_LIVE.md)。

## 2. 随机封面（上游无）

上游仅在 frontmatter 设置 `heroImage` 时显示封面。本仓库：

- `src/utils/randomCover.ts`：`https://t.alcy.cc/fj` + 按文章 id 确定性种子（`?v=<hash>`），失败回退 `/images/social-card.png`；`shouldUseRandomCover = randomCover !== false && !heroImage`。
- `src/content.config.ts`：`randomCover: z.boolean().default(true)`，可按文章关闭。
- `src/components/pages/Hero.astro`：无 heroImage 时 eager 加载 16:9 随机封面（新增 `postId` prop）。
- `src/components/pages/PostPreview.astro`：detailed 预览 lazy 加载，`data-random-cover`/`data-api-urls`/`data-fallback` 属性。
- `src/layouts/BaseLayout.astro`：`initRandomCovers()` 客户端脚本，错误时切换备用 API → 回退图（或隐藏），`astro:page-load` 重跑。

## 3. 字体

- 上游：`fontProviders.fontshare()`，**Satoshi**，`--font-satoshi`，400/500，latin；`body { font-family: var(--font-satoshi) }`。
- 本仓库：`fontProviders.fontsource()`，**Inter**，`--font-inter`，normal + italic，400/500，latin（`astro.config.ts`）；`BaseHead.astro` 中 body 字体栈追加中文回退：`'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', 'Noto Sans CJK SC', sans-serif`。

## 4. 数学公式

- 上游（模板层）：`remark-math` + `rehype-katex`，**构建时** KaTeX 渲染。
- 本仓库：保留 `remark-math`，用本地 `src/plugins/remark-arithmatex.ts` 把 math/inlineMath 节点转为 `<div/span class="arithmatex">\[…\]/\(…\)</div/span>`（HTML 转义），**客户端** MathJax 4 渲染：
  - `src/components/BaseHead.astro`：本地配置 `public/javascripts/mathjax.js` + CDN `https://cdn.jsdelivr.net/npm/mathjax@4/tex-svg-nofont.js`（defer）。
  - `public/javascripts/mathjax.js`：ams/mathtools/autoload，`\(\)`/`\[\]` 定界符，`processHtmlClass: 'arithmatex'`，SVG 输出，`font: 'mathjax-fira'`，`mtextInheritFont: true`（公式内 `\text{中文}` 继承正文字体栈）。
  - `src/assets/styles/global.css`：`.arithmatex` 居中/横向滚动、`mjx-container > svg` 布局规则。
- SVG 输出也是 AI 划词解释做 TeX 提取（`data-latex`/`annotation`/`script[math/tex]`）的前提。

## 5. Mermaid（上游无）

- 依赖：`astro-mermaid ^2.2.2` + `mermaid ^12.4.1`；`mermaid({ autoTheme: true, enableLog: false })` 集成放在 `AstroPureIntegration` **之前**，保证 mermaid 代码块先被转换。
- 主题同步：astro-mermaid 的 `autoTheme` 读 `data-theme`，而 astro-pure 切换 `.dark` class；`src/layouts/BaseLayout.astro` 内联脚本用 MutationObserver + `astro:after-swap` 把 `.dark` 镜像为 `data-theme="dark|light"`。
- Astro 6.4 兼容：所有 remark/rehype 插件从 `markdown.remarkPlugins/rehypePlugins` 迁移到 `markdown.processor: unified({...})`（`@astrojs/markdown-remark`），避免 astro-mermaid 包装 processor 时重复注册插件。

## 6. Markdown 写作预览（上游无）

`pnpm dev:md`（`ASTRO_WRITING=1`）：

- `writing.ts`：dev-only 集成，关闭 Vite 常规 HMR，注入 `writing-client.js`，md/mdx 保存后 120ms 提前 `refreshContent` flush，监听 `.astro/data-store.json` 的 `change`/`add` 触发 `writing:refresh` WS 事件。
- `writing-client.js`：非公式区段增量替换；变更涉及 `\label`/`\tag`/`\eqref`/`\ref` 时用最新 SSR 全量重建公式状态（`typesetClear` + `texReset`），否则只 typeset 新增内容，MathJax 出错时回退全量重建，无需整页刷新。
- frontmatter/目录/交互组件变更仍需手动刷新（见 README）。

## 7. Markdown 扩展

- **提示框**：上游用 MDX `<Aside>` 组件；本仓库 `remark-directive` + 本地 `src/plugins/remark-pure-asides.ts`，支持 `:::note/tip/caution/danger[标题]`，生成与 astro-pure `Aside.astro` 一致的标记/图标，默认中文标题（注意/提示/小心/危险）。
- **公式包装**：`remark-arithmatex.ts`（见第 4 节）。
- 其余 Shiki transformer 栈（notation diff/highlight/escape、addTitle/addLanguage/addCopyButton/addCollapse 等）与上游模板一致。

## 8. 排版定制

- **引用块内强调**：UnoCSS typography 预设把整个 blockquote 设为 italic（`site.config.ts` `blockquoteStyle: 'italic'`），中文无真斜体导致块内 `em` 不可辨。`src/assets/styles/global.css` 对 prose 引用块内 `em` 加 `text-emphasis: filled dot` + `text-emphasis-position: under`（字下着重号，中文横排规范位置；保留斜体，颜色随 currentColor 自适应亮暗主题），块外 em 维持默认。
- **主题色**：`src/assets/styles/app.css` 自定义 HSL 调色板（如 light primary `200 29% 45%`、dark primary `195 95% 85%`）。

## 9. LLM 发现端点（上游无）

`src/pages/llms.txt.ts`（文章索引）与 `src/pages/llms-full.txt.ts`（全文），供问博客/接下来阅读及外部 LLM 抓取使用。

## 10. 部署与 CI/CD

- 上游：Vercel（`@astrojs/vercel`，`output: 'server'`）。
- 本仓库：完全静态 + Cloudflare Workers Static Assets，`run_worker_first: ["/api/*"]`；`wrangler.jsonc`（生产 `blog-zh`）、`wrangler.staging.jsonc`（`blog-zh-ai-staging`，`the-llm-api` VPC Service）。
- Forgejo CI：`.forgejo/workflows/deploy.yml`（仅 main → 生产 Worker）、`deploy-staging.yml`（推 `feat/astro-ai` → staging Worker，可选同步 `OPENAI_API_KEY` secret）。
- 开发：`astro.config.ts` Vite dev 代理 `/api` → `127.0.0.1:8787`（本地 wrangler dev）。

## 11. 组件覆盖（相对 npm astro-pure）

- `src/components/pages/Hero.astro`、`PostPreview.astro`：随机封面（第 2 节），imports 重写为 `astro-pure/*`。
- `src/components/basic/Footer.astro`：版权行渲染 `{config.footer.year} xinchengo`（上游为 `{year}{config.author}`）。
- 其余组件多为模板层文件，结构随上游模板，内容为站点定制。

## 12. 依赖与脚本增减

- **新增**：`astro-mermaid`、`mermaid`、`remark-directive`、`remark-parse`/`remark-rehype`/`rehype-stringify`/`unified`/`unist-util-visit`/`hastscript`（插件/写作工具链）、`@waline/client`、`@astrojs/compiler-rs`、`@astrojs/markdown-remark`（dev）等。
- **移除**：`rehype-katex`、`katex`、`@astrojs/vercel`。
- **脚本**：新增 `dev:md`、`ai:meta`、`ai:alt`、`cache:avatars`；`build` = `astro-pure check && astro check && astro build`。