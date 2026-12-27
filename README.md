# 铝行车空间

基于 [Astro](https://astro.build/) 和 [Astro Theme Pure](https://github.com/cworld1/astro-theme-pure) 搭建的中文博客。

访问地址：[al7ex.top](https://al7ex.top)

仓库：<https://git.lixinchen.com/xinchengo/blog-zh>

## 分支

- `main`：当前 Astro Theme Pure 版本，推送到 Forgejo 后自动构建并部署到 Cloudflare Workers Static Assets
- `legacy`：旧的 ProperDocs / MkDocs Material 版本，仅保留历史，不再更新

部署需要在 Forgejo 仓库中配置 `CLOUDFLARE_API_TOKEN` secret；部署配置见 `.forgejo/workflows/deploy.yml` 和 `wrangler.jsonc`。

## 本地开发

```bash
pnpm install
pnpm dev
```

### Markdown 写作预览

在 macOS 或 Linux 下，停止普通开发服务器后运行：

```bash
pnpm dev:md
```

打开本地博客的文章页，在 VS Code 中编辑并保存 Markdown。Astro 更新内容集合后，预览会获取最新页面，只替换正文中有变化的区段，并只对新增内容调用 MathJax。修改含 `\label`、`\tag`、`\eqref` 等交叉引用的区段时，会用最新页面重建全篇公式的 MathJax 状态，避免重复 label，并同步引用编号；未改动的非公式区段和图片通常会保留，页面无需整体刷新。

- 修改标题、标签等 frontmatter、目录或交互组件后，请手动刷新页面。开发模板和样式时使用 `pnpm dev`，写作模式会关闭 Vite 的常规热更新。
- 保存已有的 Markdown 或 MDX 文件后，写作模式会在 120 毫秒后尝试提前写入已解析的内容。若解析尚未完成，仍由 Astro 按默认节奏写入。这个优化依赖 Astro 6.4 的内容同步行为，不会修改依赖文件。
- 写作模式监听 `.astro/data-store.json`，依赖当前 Astro 版本和主题的 `article #content` 结构。升级后若预览失效，可切回 `pnpm dev`。
- 自动保存的等待时间也计入预览延迟。按 `⌘S` 或 `Ctrl+S` 可立即保存。若希望更快看到更新，可在 VS Code 工作区设置中将 `files.autoSave` 设为 `afterDelay`，将 `files.autoSaveDelay` 设为 400 毫秒。

### 构建

静态构建与预览：

```bash
pnpm build
pnpm preview
```

新建文章：

```bash
pnpm pure new -f "文章标题"
```

## 目录

- `src/content/blog/<slug>/index.md`：博客文章
- 文章默认使用 `https://t.alcy.cc/fj` 随机封面图；在 frontmatter 写 `randomCover: false` 可关闭，写 `heroImage` 则使用固定封面
- 提示框和折叠块使用 remark-directive：

```md
:::note[标题]
内容
:::

可选类型：`note`、`tip`、`caution`、`danger`
```

- `src/site.config.ts`：站点配置
- `public/images/posts/`：文章图片
- `public/javascripts/mathjax.js`：MathJax 配置
- `src/pages/`：页面
- [`docs/THEME_DIFFERENCES.md`](docs/THEME_DIFFERENCES.md)：与上游 Astro Pure 的功能差异清单（持续维护）

## 许可证

- 源代码和配置文件采用 [MIT 许可证](./LICENSE)。
- 博客文章内容采用 [知识共享署名 4.0 国际许可协议 (CC BY 4.0)](./LICENSE-CONTENT)。
- 主题部分（Astro Theme Pure）采用 Apache-2.0 许可证，见 [LICENSE-Astro-Pure](./LICENSE-Astro-Pure)。
