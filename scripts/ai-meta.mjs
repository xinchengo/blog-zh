#!/usr/bin/env node
// Fills in missing frontmatter for posts: description, tags, and optional takeaways.
// Usage: npm run ai:meta                          (writes files)
//        npm run ai:meta -- --dry                 (prints what it would write)
//        npm run ai:meta -- --takeaways           (also add takeaways to posts that have none)
//        npm run ai:meta -- --dir path/to/blog    (override the blog content directory)
import { readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'
import {
  ask,
  blogDir,
  hasField,
  listPosts,
  parseArgs,
  requireKey,
  root,
  splitFrontmatter,
  yamlString
} from './lib.mjs'

requireKey()
const args = parseArgs()
const dir = blogDir(args.dir)
const files = await listPosts(dir)
let changed = 0
let failed = 0

const ZH_PROMPT =
  '请为这篇博客文章补全元数据，只依据文章内容，返回 JSON {"description": string, "tags": [string], "takeaways": [string]}。description：一到两句中文，不超过 160 个字符，具体、不夸张。tags：1 到 3 个适合中文技术博客的中文或英文标签，不含 # 号。takeaways：三条读者应当记住的中文短句，每条不超过 100 个字符。'
const EN_PROMPT =
  'For this blog post, return JSON {"description": string, "tags": [string], "takeaways": [string]}. description: one or two sentences under 160 characters, specific, no hype. tags: 1 to 3 lowercase single words or hyphenated words a blog would use, no #. takeaways: three short sentences a reader should remember, each under 100 characters. Only rely on the post content.'

function looksChinese(fm, body) {
  const lang = (fm.match(/^language:\s*['"]?([\w-]+)/m) || [])[1] || ''
  if (/^(zh|cn)/i.test(lang)) return true
  if (/^(en)/i.test(lang)) return false
  const sample = body.slice(0, 2000)
  const cjk = (sample.match(/[\u4e00-\u9fff]/g) || []).length
  return cjk > 20
}

function normalizeTags(value) {
  if (!Array.isArray(value)) return []
  const seen = new Set()
  const tags = []
  for (const item of value) {
    if (typeof item !== 'string') continue
    const tag = item
      .trim()
      .replace(/^#+/, '')
      .replace(/\s+/g, '-')
      .toLowerCase()
    if (!tag || seen.has(tag)) continue
    seen.add(tag)
    tags.push(tag)
  }
  return tags.slice(0, 3)
}

for (const file of files) {
  const src = await readFile(file, 'utf8')
  const { fm, body, raw } = splitFrontmatter(src)
  const need = {
    description: !hasField(fm, 'description'),
    tags: !hasField(fm, 'tags'),
    takeaways: args.takeaways && !hasField(fm, 'takeaways')
  }
  if (!need.description && !need.tags && !need.takeaways) continue
  const title = (fm.match(/^title:\s*(.*)$/m) || [])[1] || path.basename(file)
  const prompt = looksChinese(fm, body) ? ZH_PROMPT : EN_PROMPT
  try {
    const res = await ask(
      prompt,
      `Title: ${title}\n\n${body.slice(0, 12000)}`,
      { json: true, maxTokens: 1200 }
    )
    let add = ''
    if (need.description && typeof res?.description === 'string' && res.description.trim()) {
      const description = res.description.trim().replace(/\s+/g, ' ').slice(0, 160)
      add += `description: ${yamlString(description)}\n`
    }
    if (need.tags) {
      const tags = normalizeTags(res?.tags)
      if (tags.length) add += `tags: [${tags.map((tag) => yamlString(tag)).join(', ')}]\n`
    }
    if (need.takeaways && Array.isArray(res?.takeaways)) {
      const takeaways = res.takeaways
        .filter((item) => typeof item === 'string' && item.trim())
        .map((item) => item.trim())
        .slice(0, 3)
      if (takeaways.length) {
        add += `takeaways:\n${takeaways.map((item) => '  - ' + yamlString(item)).join('\n')}\n`
      }
    }
    if (!add) continue
    const rel = path.relative(root, file) || file
    console.log(`\n${rel}\n${add.trimEnd()}`)
    if (!args.dry) {
      const next = raw ? `---\n${fm}\n${add}---\n${body}` : `---\n${add}---\n${body}`
      await writeFile(file, next)
    }
    changed += 1
  } catch (error) {
    failed += 1
    const rel = path.relative(root, file) || file
    console.error(`${rel}: ${error instanceof Error ? error.message : 'request failed'}`)
  }
}

console.log(`\n${changed} file(s) ${args.dry ? 'would change' : 'updated'}.`)
if (failed) process.exitCode = 1
