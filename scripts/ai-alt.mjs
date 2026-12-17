#!/usr/bin/env node
// Writes alt text for images in posts that have none: ![](path) → ![alt text](path).
// Images are read from disk next to the post or from src/assets and public; remote images are skipped.
// Usage: npm run ai:alt                      (writes files)
//        npm run ai:alt -- --dry             (prints what it would write)
//        npm run ai:alt -- --dir path/to/blog (override the blog content directory)
import { createHash } from 'node:crypto'
import { existsSync, statSync } from 'node:fs'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import path from 'node:path'
import {
  ask,
  blogDir,
  cacheDir,
  listPosts,
  parseArgs,
  requireKey,
  root
} from './lib.mjs'

requireKey()
const args = parseArgs()
const dir = blogDir(args.dir)
const files = await listPosts(dir)
let changed = 0
let failed = 0

const MIME = {
  jpg: 'image/jpeg',
  jpeg: 'image/jpeg',
  png: 'image/png',
  gif: 'image/gif',
  webp: 'image/webp',
  avif: 'image/avif',
  svg: 'image/svg+xml',
  bmp: 'image/bmp'
}

function safeDecode(value) {
  try {
    return decodeURIComponent(value)
  } catch {
    return value
  }
}

function resolveImage(rawRef, postFile) {
  const clean = rawRef.split(/[?#]/)[0]
  const decoded = safeDecode(clean)
  const assetPath = decoded.replace(/^~\/assets\//, '').replace(/^\//, '')
  const candidates = [
    path.resolve(path.dirname(postFile), decoded),
    path.join(root, 'src', 'assets', decoded.replace(/^~\/assets\//, '')),
    path.join(root, 'src', 'assets', assetPath),
    path.join(root, 'public', decoded.replace(/^\//, ''))
  ]
  for (const candidate of candidates) {
    try {
      if (existsSync(candidate) && statSync(candidate).isFile()) return candidate
    } catch {}
  }
  return null
}

async function describe(file, context) {
  const data = await readFile(file)
  const hash = createHash('sha256').update(data).digest('hex').slice(0, 24)
  const cacheFile = path.join(cacheDir, `alt-${hash}.json`)
  if (existsSync(cacheFile)) {
    try {
      const cached = JSON.parse(await readFile(cacheFile, 'utf8'))
      if (cached && typeof cached.value === 'string') return cached.value
    } catch {}
  }
  const ext = path.extname(file).slice(1).toLowerCase()
  const mime = MIME[ext] || `image/${ext || 'png'}`
  const dataUrl = `data:${mime};base64,${data.toString('base64')}`
  const prompt =
    '请用文章的语言为这张图片写替代文本（alt），结合它在博客文章中的用途。一句话，不超过 125 个字符，不要以“图片”或“图像”开头，描述对理解文章重要的内容。'
  const parts = [
    { type: 'text', text: '文章上下文：' + context },
    { type: 'image_url', image_url: { url: dataUrl } }
  ]
  const result = await ask(prompt, parts, { maxTokens: 300, cache: false })
  let alt = String(result)
    .trim()
    .replace(/[\[\]\r\n]+/g, ' ')
    .replace(/\s+/g, ' ')
    .trim()
  if (!alt) throw new Error('empty response')
  if (alt.length > 240) alt = alt.slice(0, 240).trim()
  await mkdir(cacheDir, { recursive: true })
  await writeFile(cacheFile, JSON.stringify({ value: alt }))
  return alt
}

for (const file of files) {
  let src = await readFile(file, 'utf8')
  const title = (src.match(/^title:\s*(.*)$/m) || [])[1] || path.basename(file)
  const re = /!\[\s*\]\(([^)\s]+)(\s+"[^"]*")?\)/g
  let match
  const edits = []
  const rel = path.relative(root, file) || file
  while ((match = re.exec(src))) {
    const ref = match[1]
    if (/^(?:https?:|data:|\/\/)/i.test(ref)) continue
    const image = resolveImage(ref, file)
    if (!image) {
      console.log(`${rel}: skip ${ref} (not found locally)`)
      continue
    }
    try {
      const alt = await describe(image, title)
      edits.push({ from: match[0], to: `![${alt}](${ref}${match[2] || ''})` })
      console.log(`${rel}: ${ref} → "${alt}"`)
    } catch (error) {
      failed += 1
      console.error(`${rel}: ${ref}: ${error instanceof Error ? error.message : 'request failed'}`)
    }
  }
  if (!edits.length) continue
  for (const edit of edits) src = src.replace(edit.from, edit.to)
  if (!args.dry) await writeFile(file, src)
  changed += 1
}

console.log(`\n${changed} file(s) ${args.dry ? 'would change' : 'updated'}.`)
if (failed) process.exitCode = 1
