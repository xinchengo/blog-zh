// Shared by the build-time AI scripts. Talks directly to an OpenAI-compatible endpoint using
// environment variables (or a local .env), with a content-hash cache in .ai-cache/.
// Secrets are only read from the environment and are never logged or written to cache files.
import { createHash } from 'node:crypto'
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const scriptDir = path.dirname(fileURLToPath(import.meta.url))
export const root = path.resolve(scriptDir, '..')
export const cacheDir = path.join(root, '.ai-cache')

function loadEnvFile(file) {
  if (!existsSync(file)) return
  let raw = ''
  try {
    raw = readFileSync(file, 'utf8')
  } catch {
    return
  }
  for (const line of raw.split(/\r?\n/)) {
    const trimmed = line.trim()
    if (!trimmed || trimmed.startsWith('#')) continue
    const eq = trimmed.indexOf('=')
    if (eq <= 0) continue
    const key = trimmed.slice(0, eq).trim()
    if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(key)) continue
    if (process.env[key] !== undefined) continue
    let value = trimmed.slice(eq + 1).trim()
    if (
      (value.startsWith('"') && value.endsWith('"')) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1)
    }
    process.env[key] = value
  }
}

loadEnvFile(path.join(root, '.env'))

export function getScriptConfig(env = process.env) {
  const authMode = String(env.OPENAI_AUTH_MODE || '').trim().toLowerCase() === 'none' ? 'none' : 'bearer'
  const key = String(env.OPENAI_API_KEY || '').trim()
  const baseUrl = String(env.OPENAI_BASE_URL || 'https://api.openai.com/v1').trim()
  const model = String(env.OPENAI_MODEL || 'gpt-4o-mini').trim()
  const jsonMode = String(env.OPENAI_JSON_MODE || 'response_format').trim().toLowerCase()
  if (authMode === 'none') {
    if (!baseUrl || !String(env.OPENAI_BASE_URL || '').trim() || !String(env.OPENAI_MODEL || '').trim()) {
      throw new Error('missing OPENAI_BASE_URL/OPENAI_MODEL for OPENAI_AUTH_MODE=none')
    }
  } else if (!key) {
    throw new Error('missing OPENAI_API_KEY')
  }
  return { authMode, key, baseUrl, model, jsonMode }
}

export function requireKey() {
  try {
    return getScriptConfig()
  } catch (error) {
    console.error(`AI script config error: ${error instanceof Error ? error.message : 'invalid config'}`)
    process.exit(1)
  }
}

function upstreamUrl(baseUrl) {
  const base = String(baseUrl || 'https://api.openai.com/v1').trim().replace(/\/+$/, '')
  if (/\/chat\/completions$/i.test(base)) return base
  try {
    const parsed = new URL(base)
    if (!parsed.pathname || parsed.pathname === '/') return `${base}/v1/chat/completions`
  } catch {
    return `${base}/chat/completions`
  }
  return `${base}/chat/completions`
}

export function parseJsonLoose(text) {
  const trimmed = String(text).trim()
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed)
  const candidate = fenced ? fenced[1].trim() : trimmed
  return JSON.parse(candidate)
}

function extractContent(payload) {
  const choices = Array.isArray(payload?.choices) ? payload.choices : []
  const message = choices[0]?.message
  const content = message?.content
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    return content
      .map((part) => (part && typeof part.text === 'string' ? part.text : ''))
      .join('')
  }
  return ''
}

export async function ask(prompt, input, options = {}) {
  const { json = false, maxTokens = 400, system, cache = true, timeoutMs = 90000 } = options
  const config = getScriptConfig()
  const hash = createHash('sha256')
    .update(JSON.stringify([prompt, input, Boolean(json), system]))
    .digest('hex')
    .slice(0, 24)
  const cacheFile = path.join(cacheDir, `${hash}.json`)
  if (cache && existsSync(cacheFile)) {
    try {
      const cached = JSON.parse(readFileSync(cacheFile, 'utf8'))
      if (cached && 'value' in cached) return cached.value
    } catch {}
  }

  const messages = []
  if (system) messages.push({ role: 'system', content: String(system) })
  let userContent
  if (Array.isArray(input)) {
    userContent = [...input, { type: 'text', text: prompt }]
  } else if (typeof input === 'string') {
    userContent = input ? `${input}\n\n---\n\n${prompt}` : prompt
  } else if (input !== undefined && input !== null) {
    userContent = `${JSON.stringify(input)}\n\n---\n\n${prompt}`
  } else {
    userContent = prompt
  }
  messages.push({ role: 'user', content: userContent })

  const body = {
    model: config.model,
    messages,
    max_tokens: maxTokens,
    stream: false
  }
  if (json) {
    if (config.jsonMode === 'response_format') {
      body.response_format = { type: 'json_object' }
    } else if (config.jsonMode === 'prompt') {
      const last = messages[messages.length - 1]
      if (typeof last.content === 'string') last.content += '\n\nReturn only a valid JSON object.'
    }
  }

  const headers = {
    'Content-Type': 'application/json',
    Accept: 'application/json'
  }
  if (config.authMode === 'bearer') headers.Authorization = `Bearer ${config.key}`

  const controller = new AbortController()
  let timedOut = false
  const timer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, timeoutMs)
  let response
  try {
    response = await fetch(upstreamUrl(config.baseUrl), {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: controller.signal
    })
  } catch {
    clearTimeout(timer)
    throw new Error(timedOut ? 'upstream timeout' : 'upstream request failed')
  }
  let rawText = ''
  try {
    if (!response.ok) {
      throw new Error(`upstream HTTP ${response.status}`)
    }
    rawText = await response.text()
  } catch (error) {
    clearTimeout(timer)
    if (error instanceof Error && error.message.startsWith('upstream HTTP ')) throw error
    throw new Error(timedOut ? 'upstream timeout' : 'upstream response failed')
  } finally {
    clearTimeout(timer)
  }

  let payload
  try {
    payload = JSON.parse(rawText)
  } catch {
    throw new Error('invalid JSON response')
  }
  if (payload && payload.error) throw new Error('upstream returned an error')
  const text = extractContent(payload)
  if (!text.trim()) throw new Error('empty response')
  let value = text.trim()
  if (json) {
    try {
      value = parseJsonLoose(value)
    } catch {
      throw new Error('invalid JSON response')
    }
  }
  if (cache) {
    try {
      mkdirSync(cacheDir, { recursive: true })
      writeFileSync(cacheFile, JSON.stringify({ prompt: prompt.slice(0, 80), value }, null, 2))
    } catch {}
  }
  return value
}

export function splitFrontmatter(src) {
  const match = src.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n?/)
  return match
    ? { fm: match[1], body: src.slice(match[0].length), raw: match[0] }
    : { fm: '', body: src, raw: '' }
}

export function hasField(fm, name) {
  return new RegExp('^' + name + '\\s*:', 'm').test(fm)
}

export function yamlString(value) {
  return JSON.stringify(String(value))
}

export function parseArgs(argv = process.argv.slice(2)) {
  let dir = null
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--dir' && argv[i + 1]) {
      dir = argv[i + 1]
      break
    }
    if (argv[i].startsWith('--dir=')) {
      dir = argv[i].slice(6)
      break
    }
  }
  return {
    dry: argv.includes('--dry'),
    takeaways: argv.includes('--takeaways'),
    dir: dir ? path.resolve(process.cwd(), dir) : null
  }
}

export function blogDir(Override) {
  return Override || path.join(root, 'src', 'content', 'blog')
}

export async function listPosts(dir) {
  const out = []
  async function walk(current) {
    let entries
    try {
      entries = readdirSync(current, { withFileTypes: true })
    } catch {
      return
    }
    entries.sort((a, b) => a.name.localeCompare(b.name))
    for (const entry of entries) {
      const full = path.join(current, entry.name)
      if (entry.isDirectory()) await walk(full)
      else if (entry.isFile() && /\.mdx?$/i.test(entry.name)) out.push(full)
    }
  }
  await walk(dir)
  return out
}
