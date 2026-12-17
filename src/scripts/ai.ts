/*
 * Ported from fengyiqicoder/astro-ai-starter (src/scripts/ai.ts, MIT, Copyright (c) 2026 OdysseyX LLC).
 * The browser now calls the same-origin Cloudflare Worker endpoint instead of the OneTag AI SDK.
 */
import { defaultAiConfig } from '../ai.config'

export type ChatRole = 'user' | 'assistant'
export type HistoryItem = { role: ChatRole; content: string }
export type AiMeta = { mode?: string; model?: string; mock?: boolean }

export type AskOptions = {
  stream?: (delta: string) => void
  json?: boolean
  system?: string
  history?: HistoryItem[]
  maxTokens?: number
  model?: string
  signal?: AbortSignal
  onMeta?: (meta: AiMeta) => void
  endpoint?: string
}

export type RewriteOptions = {
  endpoint?: string
  maxTokens?: number
  batchChars?: number
  concurrency?: number
  model?: string
  signal?: AbortSignal
  onMeta?: (meta: AiMeta) => void
}

type ApiErrorBody = { error?: { code?: string; message?: string } }
type JsonResponseBody = {
  text?: string
  json?: unknown
  mock?: boolean
  mode?: string
  model?: string
}
type SseEvent = AiMeta & {
  type?: string
  text?: string
  code?: string
  message?: string
}

export class AiError extends Error {
  code: string

  constructor(code: string, message?: string) {
    super(message || code)
    this.name = 'AiError'
    this.code = code
  }
}

const MESSAGES: Record<string, string> = {
  no_key: '本站尚未配置 AI 服务。',
  rate_limited: '请求太频繁，请稍后再试。',
  quota_exceeded: 'AI 额度暂时用完了，请稍后再试。',
  aborted: '已停止。',
  network: '无法连接 AI 服务，请检查网络后重试。',
  bad_request: '请求内容无效。',
  payload_too_large: '文章或问题太长，请缩短后再试。',
  upstream_error: 'AI 服务返回了错误，请稍后再试。',
  upstream_auth: 'AI 服务暂时不可用。',
  upstream_unreachable: '无法连接 AI 上游服务，请稍后再试。',
  upstream_timeout: 'AI 服务响应超时，请稍后再试。',
  upstream_rate_limited: 'AI 服务繁忙，请稍后再试。',
  forbidden_origin: '当前来源不允许访问 AI 服务。',
  bad_json: 'AI 返回的内容格式不正确，请重试。',
  empty_response: 'AI 没有返回内容，请重试。',
  upstream_truncated: 'AI 返回内容过长被截断，请重试。',
  stream_interrupted: '连接中断，回答可能不完整，请重试。',
  stream_error: 'AI 流式输出中断，请重试。'
}

export function errorText(error: unknown): string {
  if (error && typeof error === 'object' && 'code' in error) {
    const code = String((error as { code?: unknown }).code || '')
    if (MESSAGES[code]) return MESSAGES[code]
  }
  if (error instanceof Error && error.name === 'AbortError') return MESSAGES.aborted
  return 'AI 服务暂时不可用，请稍后再试。'
}

function codeFromStatus(status: number): string {
  if (status === 429) return 'rate_limited'
  if (status === 413) return 'payload_too_large'
  if (status === 400) return 'bad_request'
  if (status === 504) return 'upstream_timeout'
  if (status === 502 || status === 500) return 'upstream_error'
  return 'network'
}

function isAbortError(error: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true
  return error instanceof Error && error.name === 'AbortError'
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null
}

async function readJsonBody(response: Response): Promise<unknown> {
  try {
    return await response.json()
  } catch {
    return null
  }
}

export function parseJsonLoose(text: string): unknown {
  const trimmed = text.trim()
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed)
  const candidate = fenced ? fenced[1].trim() : trimmed
  return JSON.parse(candidate)
}

export async function ask(prompt: string, input?: unknown, options: AskOptions = {}): Promise<any> {
  // Stream JSON requests too so long reasoning responses do not hit the non-stream timeout.
  const wantsStream = typeof options.stream === 'function' || Boolean(options.json)
  const endpoint = options.endpoint || defaultAiConfig.endpoint
  const requestModel = getEffectiveModel(options.model)
  if (options.signal?.aborted) throw new AiError('aborted')
  let response: Response

  try {
    response = await fetch(endpoint, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: wantsStream ? 'text/event-stream' : 'application/json' },
      body: JSON.stringify({
        prompt,
        input: input ?? null,
        system: options.system,
        history: options.history?.slice(-8),
        maxTokens: options.maxTokens,
        model: requestModel || undefined,
        json: Boolean(options.json),
        stream: wantsStream
      }),
      signal: options.signal
    })
  } catch (error) {
    if (isAbortError(error, options.signal)) throw new AiError('aborted')
    throw new AiError('network')
  }

  if (!response.ok) {
    const body = await readJsonBody(response)
    if (options.signal?.aborted) throw new AiError('aborted')
    const apiError = isRecord(body) && isRecord(body.error) ? (body.error as ApiErrorBody['error']) : undefined
    throw new AiError(apiError?.code || codeFromStatus(response.status), apiError?.message)
  }

  const contentType = response.headers.get('content-type') || ''
  if (!wantsStream || !contentType.includes('text/event-stream') || !response.body) {
    const data = (await readJsonBody(response)) as JsonResponseBody | null
    if (options.signal?.aborted) throw new AiError('aborted')
    if (!data || typeof data.text !== 'string') throw new AiError('empty_response')
    options.onMeta?.({ mode: data.mode, model: data.model, mock: data.mock })
    const text = data.text
    if (wantsStream) options.stream?.(text)
    if (!options.json) return text
    if (data.json !== undefined) return data.json
    try {
      return parseJsonLoose(text)
    } catch {
      throw new AiError('bad_json')
    }
  }

  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let fullText = ''
  let finished = false
  let sawDone = false
  let aborted = false
  const signal = options.signal
  const onAbort = () => {
    aborted = true
    reader.cancel().catch(() => {})
  }
  if (signal) {
    if (signal.aborted) {
      onAbort()
    } else {
      signal.addEventListener('abort', onAbort, { once: true })
    }
  }

  const handleBlock = (block: string) => {
    // SSE comments (for example `: OPENROUTER PROCESSING`) and other non-data fields are ignored.
    const dataLines = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
    if (!dataLines.length) return

    const raw = dataLines.join('\n').trim()
    if (!raw) return
    if (raw === '[DONE]') {
      finished = true
      sawDone = true
      return
    }

    let event: SseEvent
    try {
      event = JSON.parse(raw) as SseEvent
    } catch {
      return
    }

    if (event.type === 'meta') {
      options.onMeta?.({ mode: event.mode, model: event.model, mock: event.mock })
    } else if (event.type === 'delta' && typeof event.text === 'string') {
      fullText += event.text
      options.stream?.(event.text)
    } else if (event.type === 'done') {
      if (typeof event.text === 'string' && event.text) fullText = event.text
      finished = true
      sawDone = true
    } else if (event.type === 'error') {
      throw new AiError(event.code || 'upstream_error', event.message)
    }
  }

  try {
    while (!finished) {
      if (aborted || signal?.aborted) throw new AiError('aborted')
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      let separator = /\r?\n\r?\n/.exec(buffer)
      while (separator) {
        const block = buffer.slice(0, separator.index)
        buffer = buffer.slice(separator.index + separator[0].length)
        handleBlock(block)
        if (finished) break
        separator = /\r?\n\r?\n/.exec(buffer)
      }
    }

    if (!finished) {
      buffer += decoder.decode()
      if (buffer.trim()) handleBlock(buffer)
    }
    if ((aborted || signal?.aborted) && !sawDone) throw new AiError('aborted')
  } catch (error) {
    if (error instanceof AiError) throw error
    if (isAbortError(error, signal)) throw new AiError('aborted')
    throw new AiError('network')
  } finally {
    if (signal) signal.removeEventListener('abort', onAbort)
    try {
      await reader.cancel()
    } catch {}
    try {
      reader.releaseLock()
    } catch {}
  }

  if (!sawDone) {
    if (fullText) throw new AiError('stream_interrupted')
    throw new AiError('empty_response')
  }
  if (!fullText) throw new AiError('empty_response')
  if (!options.json) return fullText
  try {
    return parseJsonLoose(fullText)
  } catch {
    throw new AiError('bad_json')
  }
}

export const AI_MODEL_STORAGE_KEY = 'ai:model'
const AI_MODEL_EVENT = 'ai:model-changed'
const boundModelStorageWindows = new WeakSet<object>()
const CACHE_PREFIX = 'pai:cache:v1:'
const CACHE_TTL_MS = 7 * 24 * 60 * 60 * 1000
const CACHE_MAX_ENTRIES = 80
const CACHE_MAX_CHARS = 2000000

function dispatchModelChanged(model: string): void {
  if (typeof window === 'undefined') return
  try {
    window.dispatchEvent(new CustomEvent(AI_MODEL_EVENT, { detail: { model } }))
  } catch {}
}

function bindModelStorageSync(): void {
  if (typeof window === 'undefined') return
  if (boundModelStorageWindows.has(window)) return
  boundModelStorageWindows.add(window)
  window.addEventListener('storage', (event) => {
    if (event.key !== AI_MODEL_STORAGE_KEY && event.key !== null) return
    dispatchModelChanged(getSelectedModel())
  })
}

if (typeof window !== 'undefined') bindModelStorageSync()

export function getSelectedModel(): string {
  try {
    if (typeof localStorage === 'undefined') return ''
    const raw = localStorage.getItem(AI_MODEL_STORAGE_KEY)
    const value = typeof raw === 'string' ? raw.trim() : ''
    if (!value) return ''
    const models = defaultAiConfig.models || []
    if (!models.some((model) => model.id === value)) return ''
    return value
  } catch {
    return ''
  }
}

export function setSelectedModel(model: string): void {
  const value = String(model || '')
    .trim()
    .slice(0, 100)
  try {
    if (typeof localStorage !== 'undefined') {
      if (value) localStorage.setItem(AI_MODEL_STORAGE_KEY, value)
      else localStorage.removeItem(AI_MODEL_STORAGE_KEY)
    }
  } catch {}
  dispatchModelChanged(value)
}

export function getEffectiveModel(override?: string): string {
  if (typeof override === 'string') return override.trim()
  return getSelectedModel() || (defaultAiConfig.defaultModel || '').trim()
}

export function bindModelSelect(select: HTMLSelectElement): () => void {
  bindModelStorageSync()
  const sync = () => {
    const selected = getSelectedModel()
    if (selected && [...select.options].some((option) => option.value === selected)) {
      select.value = selected
    } else {
      select.value = ''
    }
  }
  const onChange = () => setSelectedModel(select.value)
  select.addEventListener('change', onChange)
  if (typeof window !== 'undefined') window.addEventListener(AI_MODEL_EVENT, sync)
  sync()
  return () => {
    select.removeEventListener('change', onChange)
    if (typeof window !== 'undefined') window.removeEventListener(AI_MODEL_EVENT, sync)
  }
}

function stableSerialize(value: unknown): string {
  if (value === null || typeof value !== 'object') return JSON.stringify(value) ?? 'null'
  if (Array.isArray(value)) return `[${value.map(stableSerialize).join(',')}]`
  const record = value as Record<string, unknown>
  return `{${Object.keys(record)
    .sort()
    .map((key) => `${JSON.stringify(key)}:${stableSerialize(record[key])}`)
    .join(',')}}`
}

function keyToken(value: string): string {
  return (
    value
      .replace(/[^A-Za-z0-9._-]+/g, '_')
      .replace(/^_+|_+$/g, '')
      .slice(0, 40) || 'default'
  )
}

export function cacheKey(
  task: string,
  version: string | number,
  options: unknown,
  content: string | string[],
  modelOverride?: string
): string {
  const model = keyToken(getEffectiveModel(modelOverride) || 'default')
  const body = Array.isArray(content) ? content.join('\u0000') : String(content)
  const opts = stableSerialize(options ?? null)
  return `${task}:v${version}:${model}:${hashText(opts)}:${hashText(body)}:${body.length.toString(36)}`
}

type CacheEnvelope<T> = { t: number; e: number; v: T }
type CacheOptions<T> = { ttlMs?: number; shouldCache?: (value: T) => boolean }

function cacheStorage(): Storage | null {
  try {
    if (typeof localStorage === 'undefined' || !localStorage) return null
    if (typeof localStorage.getItem !== 'function') return null
    return localStorage
  } catch {
    return null
  }
}

function pruneCache(storage: Storage, now: number): void {
  try {
    if (typeof storage.length !== 'number' || typeof storage.key !== 'function') return
    const entries: Array<{ key: string; at: number; size: number }> = []
    let total = 0
    for (let i = 0; i < storage.length; i += 1) {
      const key = storage.key(i)
      if (!key || !key.startsWith(CACHE_PREFIX)) continue
      const raw = storage.getItem(key)
      if (!raw) continue
      let expired = false
      let at = now
      try {
        const parsed = JSON.parse(raw) as Partial<CacheEnvelope<unknown>>
        if (!parsed || typeof parsed !== 'object' || typeof parsed.e !== 'number') expired = true
        else {
          if (parsed.e <= now) expired = true
          if (typeof parsed.t === 'number') at = parsed.t
        }
      } catch {
        expired = true
      }
      if (expired) {
        try {
          storage.removeItem(key)
        } catch {}
        continue
      }
      const size = key.length + raw.length
      total += size
      entries.push({ key, at, size })
    }
    entries.sort((a, b) => a.at - b.at)
    while (entries.length > CACHE_MAX_ENTRIES || (total > CACHE_MAX_CHARS && entries.length > 1)) {
      const oldest = entries.shift()
      if (!oldest) break
      try {
        storage.removeItem(oldest.key)
      } catch {}
      total -= oldest.size
    }
  } catch {}
}

export function cached<T>(
  key: string,
  make: () => Promise<T>,
  options: CacheOptions<T> = {}
): Promise<T> {
  const storage = cacheStorage()
  const storageKey = CACHE_PREFIX + key
  const ttl =
    typeof options.ttlMs === 'number' && Number.isFinite(options.ttlMs) && options.ttlMs > 0
      ? options.ttlMs
      : CACHE_TTL_MS
  const now = Date.now()
  if (storage) {
    try {
      const raw = storage.getItem(storageKey)
      if (raw) {
        let entry: CacheEnvelope<T> | null = null
        try {
          entry = JSON.parse(raw) as CacheEnvelope<T>
        } catch {
          entry = null
        }
        if (
          entry &&
          typeof entry === 'object' &&
          typeof entry.e === 'number' &&
          entry.e > now &&
          entry.v !== undefined &&
          entry.v !== null
        ) {
          return Promise.resolve(entry.v)
        }
        try {
          storage.removeItem(storageKey)
        } catch {}
      }
    } catch {}
  }
  return make().then((value) => {
    if (storage && value !== undefined && value !== null) {
      try {
        if (!options.shouldCache || options.shouldCache(value)) {
          const stamp = Date.now()
          storage.setItem(
            storageKey,
            JSON.stringify({ t: stamp, e: stamp + ttl, v: value } satisfies CacheEnvelope<T>)
          )
          pruneCache(storage, stamp)
        }
      } catch {}
    }
    return value
  })
}

export function hashText(text: string): string {
  let hash = 2166136261
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(36)
}

const BLOCKED_TAGS = new Set([
  'script',
  'iframe',
  'object',
  'embed',
  'link',
  'meta',
  'base',
  'form',
  'input',
  'button',
  'textarea',
  'select',
  'style',
  'template',
  'noscript'
])

const UNSAFE_URL = /^\s*(?:javascript|data|vbscript):/i

export function sanitizeHtml(html: string): string {
  if (typeof document === 'undefined') {
    return String(html)
      .replace(
        /<(script|iframe|object|embed|link|meta|base|form|input|button|textarea|select|style|template|noscript)\b[\s\S]*?<\/\1\s*>/gi,
        ''
      )
      .replace(
        /<(script|iframe|object|embed|link|meta|base|form|input|button|textarea|select|style|template|noscript)\b[^>]*\/?>/gi,
        ''
      )
      .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
      .replace(
        /\s(?:href|src|xlink:href|action|formaction)\s*=\s*(?:"\s*(?:javascript|data|vbscript):[^"]*"|'\s*(?:javascript|data|vbscript):[^']*'|(?:javascript|data|vbscript):[^\s>]*)/gi,
        ''
      )
  }
  const template = document.createElement('template')
  template.innerHTML = String(html)
  const clean = (parent: ParentNode) => {
    for (const el of [...parent.querySelectorAll('*')]) {
      if (BLOCKED_TAGS.has(el.tagName.toLowerCase())) {
        el.remove()
        continue
      }
      for (const attr of [...el.attributes]) {
        const name = attr.name.toLowerCase()
        const value = attr.value
        if (name.startsWith('on') || name === 'srcdoc') {
          el.removeAttribute(attr.name)
          continue
        }
        if (name === 'style' && /expression\s*\(|javascript:|url\s*\(/i.test(value)) {
          el.removeAttribute(attr.name)
          continue
        }
        if (
          (name === 'href' || name === 'src' || name === 'xlink:href' || name === 'action' || name === 'formaction') &&
          UNSAFE_URL.test(value)
        ) {
          el.removeAttribute(attr.name)
        }
      }
      clean(el)
    }
  }
  clean(template.content)
  return template.innerHTML
}

export function getArticleRoot(): HTMLElement | null {
  if (typeof document === 'undefined') return null
  return (
    document.querySelector<HTMLElement>('#content') ||
    document.querySelector<HTMLElement>('article .prose')
  )
}

export function getArticleText(root: HTMLElement | null = getArticleRoot(), maxChars = 30000): string {
  if (!root) return ''
  try {
    const html = root.dataset.original || root.innerHTML
    const holder = document.createElement('div')
    holder.style.position = 'absolute'
    holder.style.left = '-9999px'
    holder.style.top = '0'
    holder.style.visibility = 'hidden'
    holder.setAttribute('aria-hidden', 'true')
    holder.innerHTML = html
    holder.querySelectorAll('[data-ai-ui], script, style, noscript').forEach((el) => el.remove())
    document.body.appendChild(holder)
    const text = (holder.innerText || holder.textContent || '').trim()
    holder.remove()
    return text.slice(0, maxChars)
  } catch {
    return (root.textContent || '').trim().slice(0, maxChars)
  }
}

// Block elements of an article that carry prose. Code and its wrappers are left alone.
export function proseBlocks(root: HTMLElement): HTMLElement[] {
  const out: HTMLElement[] = []
  for (const el of root.querySelectorAll<HTMLElement>(
    'p, h2, h3, h4, li, blockquote > p, td, th, figcaption'
  )) {
    if (el.closest('pre, code, .no-translate, [data-ai-ui]')) continue
    if (el.matches('li') && el.querySelector('p, li')) continue
    if (el.querySelector('pre, [data-ai-ui]')) continue
    if (el.matches('blockquote > p') && out.includes(el)) continue
    if (!el.textContent || !el.textContent.trim()) continue
    out.push(el)
  }
  return out
}

const REWRITE_SUFFIX =
  ' You receive JSON {"blocks": [html, ...]}. Return JSON {"blocks": [...]} with exactly the same number of items in the same order. Keep every HTML tag, attribute, link and inline <code> exactly as given; change only the human-readable text. Do not add or remove items.'

const blockSnapshots = new WeakMap<HTMLElement, Array<{ element: HTMLElement; html: string }>>()
const MIN_BATCH_CHARS = 500
const MAX_BATCH_CHARS = 20000
const MAX_BLOCKS_PER_BATCH = 60
const MIN_TRANSLATE_CONCURRENCY = 1
const MAX_TRANSLATE_CONCURRENCY = 4
const REWRITE_CACHE_VERSION = 3
const MAX_TRANSIENT_ATTEMPTS = 3
const TRANSIENT_RETRY_DELAY_MS = 500
const RETRYABLE_REWRITE_CODES = new Set([
  'bad_json',
  'empty_response',
  'upstream_truncated',
  'upstream_timeout',
  'stream_interrupted',
  'payload_too_large'
])
const TRANSIENT_REWRITE_CODES = new Set(['upstream_unreachable', 'upstream_error'])
const OPAQUE_PAIRED_RE = /<(svg|math|video|audio|canvas)\b[^>]*>[\s\S]*?<\/\1\s*>/gi
const OPAQUE_SINGLE_RE = /<(?:svg|math|img|video|audio|canvas)\b[^>]*\/?>/gi

function maskOpaqueHtml(html: string): { html: string; slots: string[] } {
  const slots: string[] = []
  const keep = (match: string) => {
    const index = slots.length
    slots.push(match)
    return `<span data-pai-keep="${index}"></span>`
  }
  let masked = html.replace(OPAQUE_PAIRED_RE, keep)
  masked = masked.replace(OPAQUE_SINGLE_RE, keep)
  return { html: masked, slots }
}

function unmaskOpaqueHtml(html: string, slots: string[]): string | null {
  let restored = html
  for (let index = 0; index < slots.length; index += 1) {
    const pattern = new RegExp(
      `<span\\b[^>]*\\bdata-pai-keep\\s*=\\s*["']?${index}["']?[^>]*>(?:\\s*</span>)?`,
      'i'
    )
    if (!pattern.test(restored)) return null
    restored = restored.replace(pattern, () => slots[index])
  }
  return restored
}

function isRetryableRewriteError(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false
  const code = String((error as { code?: unknown }).code || '')
  return RETRYABLE_REWRITE_CODES.has(code)
}

function rewriteErrorCode(error: unknown): string {
  if (!error || typeof error !== 'object') return ''
  return String((error as { code?: unknown }).code || '')
}

function batchCharsLimit(value: unknown): number {
  const fallback = defaultAiConfig.translateBatchChars
  const parsed = Number(value ?? fallback)
  const base = Number.isFinite(parsed) && parsed > 0 ? parsed : fallback
  const safe = Number.isFinite(base) && base > 0 ? base : 12000
  return Math.min(MAX_BATCH_CHARS, Math.max(MIN_BATCH_CHARS, Math.round(safe)))
}

function concurrencyLimit(value: unknown): number {
  const fallback = defaultAiConfig.translateConcurrency
  const parsed = Number(value ?? fallback)
  const base = Number.isFinite(parsed) && parsed > 0 ? parsed : fallback
  const safe = Number.isFinite(base) && base > 0 ? base : 2
  return Math.min(
    MAX_TRANSLATE_CONCURRENCY,
    Math.max(MIN_TRANSLATE_CONCURRENCY, Math.round(safe))
  )
}

function restoreHeadingAnchor(block: HTMLElement, anchorHtml: string, id: string): void {
  if (typeof document === 'undefined') return
  if (anchorHtml) {
    const template = document.createElement('template')
    template.innerHTML = sanitizeHtml(anchorHtml)
    const anchor = template.content.firstElementChild
    if (anchor) {
      block.appendChild(anchor)
      return
    }
  }
  const anchor = document.createElement('a')
  anchor.className = 'anchor'
  anchor.href = `#${id}`
  anchor.textContent = '#'
  block.appendChild(anchor)
}

export function refreshToc(): void {
  if (typeof document === 'undefined') return
  const toc = document.querySelector<
    HTMLElement & {
      headings?: HTMLElement[]
      headingProgress?: Record<string, unknown>
      updatePositionAndStyle?: () => void
    }
  >('toc-heading')
  if (!toc) return
  const headings = Array.from(
    document.querySelectorAll<HTMLElement>(
      'article h1, article h2, article h3, article h4, article h5, article h6'
    )
  )
  if (Array.isArray(toc.headings)) toc.headings = headings
  if (toc.headingProgress && typeof toc.headingProgress === 'object') {
    const ids = new Set(headings.map((heading) => heading.id))
    for (const key of Object.keys(toc.headingProgress)) {
      if (!ids.has(key)) delete toc.headingProgress[key]
    }
  }
  try {
    toc.updatePositionAndStyle?.()
  } catch {}
}

function scheduleTocRefresh(): void {
  refreshToc()
  if (typeof requestAnimationFrame === 'function') {
    try {
      requestAnimationFrame(() => refreshToc())
    } catch {}
  }
}

// Rewrites every prose block in place (translation or plain-English), in batches, keeping inline tags.
export async function rewriteBlocks(
  root: HTMLElement,
  instruction: string,
  onProgress?: (done: number, total: number) => void,
  options: RewriteOptions = {}
): Promise<void> {
  const blocks = proseBlocks(root).filter((block) => /\p{L}/u.test(block.textContent || ''))
  if (!root.dataset.original) root.dataset.original = root.innerHTML
  if (!blocks.length) return
  if (!blockSnapshots.has(root)) {
    blockSnapshots.set(
      root,
      blocks.map((element) => ({ element, html: element.innerHTML }))
    )
  }
  const limit = batchCharsLimit(options.batchChars)
  const payloads = blocks.map((block) => {
    const masked = maskOpaqueHtml(block.innerHTML)
    return { block, html: masked.html, slots: masked.slots }
  })
  const batches: Array<typeof payloads> = []
  let cur: typeof payloads = []
  let size = 0
  for (const item of payloads) {
    const len = item.html.length
    if (cur.length && (cur.length >= MAX_BLOCKS_PER_BATCH || size + len > limit)) {
      batches.push(cur)
      cur = []
      size = 0
    }
    cur.push(item)
    size += len
  }
  if (cur.length) batches.push(cur)
  const maxTokens = options.maxTokens ?? defaultAiConfig.maxTokens.translate
  const concurrency = concurrencyLimit(options.concurrency)
  let done = 0
  const total = payloads.length

  const applyResult = (items: typeof payloads, out: string[]) => {
    items.forEach((item, index) => {
      const block = item.block
      const isHeading = block.matches('h1, h2, h3, h4, h5, h6')
      const headingId = isHeading ? block.id : ''
      const anchorHtml = headingId ? block.querySelector('a.anchor')?.outerHTML || '' : ''
      const restored = unmaskOpaqueHtml(sanitizeHtml(String(out[index])), item.slots)
      if (restored !== null) {
        block.innerHTML = restored
        if (headingId) {
          block.querySelectorAll('a.anchor').forEach((anchor) => anchor.remove())
          if (anchorHtml) restoreHeadingAnchor(block, anchorHtml, headingId)
        }
      }
      done += 1
    })
    onProgress?.(done, total)
  }

  const processBatch = async (
    items: typeof payloads,
    attempt = 1,
    signal?: AbortSignal
  ): Promise<void> => {
    if (signal?.aborted) throw new AiError('aborted')
    const payloadHtml = items.map((item) => item.html)
    const key = cacheKey(
      'rewrite',
      REWRITE_CACHE_VERSION,
      { maxTokens, instruction },
      payloadHtml,
      options.model
    )
    try {
      const out = await cached(
        key,
        async () => {
          const res = await ask(instruction + REWRITE_SUFFIX, { blocks: payloadHtml }, {
            json: true,
            maxTokens,
            model: options.model,
            endpoint: options.endpoint,
            signal,
            onMeta: options.onMeta
          })
          const list: unknown = res?.blocks
          if (
            !Array.isArray(list) ||
            list.length !== items.length ||
            !list.every((item: unknown) => typeof item === 'string')
          ) {
            throw new AiError('bad_json')
          }
          return list as string[]
        },
        { shouldCache: (value) => value.length === items.length }
      )
      if (signal?.aborted) throw new AiError('aborted')
      applyResult(items, out)
    } catch (error) {
      if (signal?.aborted) throw error
      if (
        TRANSIENT_REWRITE_CODES.has(rewriteErrorCode(error)) &&
        attempt < MAX_TRANSIENT_ATTEMPTS
      ) {
        await new Promise((resolve) => setTimeout(resolve, TRANSIENT_RETRY_DELAY_MS))
        if (signal?.aborted) throw new AiError('aborted')
        return processBatch(items, attempt + 1, signal)
      }
      if (items.length > 1 && isRetryableRewriteError(error)) {
        const mid = Math.ceil(items.length / 2)
        await processBatch(items.slice(0, mid), 1, signal)
        if (!signal?.aborted) await processBatch(items.slice(mid), 1, signal)
        return
      }
      throw error
    }
  }

  const controller = new AbortController()
  const externalSignal = options.signal
  const forwardAbort = () => controller.abort()
  if (externalSignal) {
    if (externalSignal.aborted) controller.abort()
    else externalSignal.addEventListener('abort', forwardAbort, { once: true })
  }
  let firstError: unknown = null
  let nextBatch = 0
  const workerCount = Math.min(concurrency, batches.length)
  const runWorker = async (): Promise<void> => {
    while (!controller.signal.aborted) {
      const batch = batches[nextBatch]
      nextBatch += 1
      if (!batch) return
      try {
        await processBatch(batch, 1, controller.signal)
      } catch (error) {
        if (!firstError) {
          firstError = externalSignal?.aborted ? new AiError('aborted') : error
        }
        controller.abort()
        return
      }
    }
  }

  try {
    await Promise.all(Array.from({ length: workerCount }, () => runWorker()))
    if (externalSignal?.aborted) throw new AiError('aborted')
    if (firstError) throw firstError
  } finally {
    externalSignal?.removeEventListener('abort', forwardAbort)
  }
  root.dispatchEvent(new CustomEvent('ai:content-updated', { bubbles: true }))
  scheduleTocRefresh()
}

export function restoreBlocks(root: HTMLElement): void {
  const snapshot = blockSnapshots.get(root)
  if (!snapshot && !root.dataset.original && !root.dataset.rewritten) return
  if (snapshot) {
    blockSnapshots.delete(root)
    for (const item of snapshot) item.element.innerHTML = item.html
  } else if (root.dataset.original) {
    root.innerHTML = root.dataset.original
  }
  delete root.dataset.original
  delete root.dataset.rewritten
  root.dispatchEvent(new CustomEvent('ai:content-restored', { bubbles: true }))
  scheduleTocRefresh()
}

export async function copyText(text: string, button?: HTMLElement): Promise<boolean> {
  let ok = false
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(text)
      ok = true
    }
  } catch {}
  if (!ok) {
    try {
      const area = document.createElement('textarea')
      area.value = text
      area.setAttribute('readonly', '')
      area.style.position = 'fixed'
      area.style.opacity = '0'
      document.body.appendChild(area)
      area.select()
      ok = document.execCommand('copy')
      area.remove()
    } catch {
      ok = false
    }
  }
  if (button) {
    const old = button.textContent
    button.textContent = ok ? '已复制' : '复制失败'
    setTimeout(() => {
      button.textContent = old
    }, 1200)
  }
  return ok
}
