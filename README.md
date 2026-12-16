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
:::note{title="标题"}
内容
:::

:::details{title="展开查看"}
内容
:::
```

- `src/site.config.ts`：站点配置
- `public/images/posts/`：文章图片
- `public/javascripts/mathjax.js`：MathJax 配置
- `src/pages/`：页面

## 许可证

- 源代码和配置文件采用 [MIT 许可证](./LICENSE)。
- 博客文章内容采用 [知识共享署名 4.0 国际许可协议 (CC BY 4.0)](./LICENSE-CONTENT)。
- 主题部分（Astro Theme Pure）采用 Apache-2.0 许可证，见 [LICENSE-Astro-Pure](./LICENSE-Astro-Pure)。
