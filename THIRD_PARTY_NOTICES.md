# Third-party notices

`astro-pure-ai` is an independent integration extracted from a working prototype on
[blog-zh](https://git.lixinchen.com/xinchengo/blog-zh) (Astro + Astro Theme Pure).

## Astro AI Starter

Parts of the front-end interaction design, components (TL;DR/ask tools, read-next,
reader-fit, explain-selection, code-explain, quiz, in-place translation and share
drafts) and client/script helpers (`ask`, `cached`, `hashText`, `errorText`,
`rewriteBlocks`/sanitize flow, `scripts/lib.mjs`, `ai-meta`/`ai-alt` concepts) are
adapted from
[`fengyiqicoder/astro-ai-starter`](https://github.com/fengyiqicoder/astro-ai-starter),
licensed under the MIT License:

- Copyright (c) 2026 OdysseyX LLC
- Full license text: [`LICENSE-ASTRO-AI-STARTER`](./LICENSE-ASTRO-AI-STARTER)

The OneTag SDK loader (`src/scripts/onetag.ts` in the original starter) is **not**
included. This plugin replaces it with a same-origin `fetch('/api/ai/chat')` client
and a Cloudflare Worker proxy.

## Astro Theme Pure

This plugin targets [Astro Theme Pure](https://github.com/cworld1/astro-theme-pure)
(`astro-pure`, Apache-2.0). Astro Theme Pure itself is not bundled in this package;
it is a peer dependency and provides the site theme, CSS tokens, Pagefind setup and
`astro-pure/server` helpers used by the optional `llms.txt` templates.
