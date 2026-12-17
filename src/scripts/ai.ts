/*
 * Ported from fengyiqicoder/astro-ai-starter (src/scripts/ai.ts, MIT, Copyright (c) 2026 OdysseyX LLC).
 * The browser now calls the same-origin Cloudflare Worker endpoint instead of the OneTag AI SDK.
 */
import { defaultAiConfig } from '../ai.config'

export type ChatRole = 'user' | 'assistant'
export type HistoryItem = { role: ChatRole; content: string }
export type AiMeta = { mode?: string; model?: string; mock?: boolean }

export type RetryInfo = {
  attempt: number
  maxAttempts: number
  delayMs: number
  error: unknown
}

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
  retries?: number
  retryDelayMs?: number
  onRetry?: (info: RetryInfo) => void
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

const DEFAULT_RETRIES = 2
const DEFAULT_RETRY_DELAY_MS = 600
const MAX_RETRY_DELAY_MS = 5000
const RETRYABLE_CODES = new Set([
  'network',
  'upstream_unreachable',
  'upstream_error',
  'upstream_timeout',
  'stream_interrupted',
  'stream_error',
  'empty_response',
  'bad_json',
  'upstream_truncated'
])

function isRetryableError(error: unknown): boolean {
  if (!error || typeof error !== 'object') return false
  return RETRYABLE_CODES.has(String((error as { code?: unknown }).code || ''))
}

function waitForRetry(delayMs: number, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new AiError('aborted'))
  return new Promise((resolve, reject) => {
    const cleanup = () => {
      clearTimeout(timer)
      signal?.removeEventListener('abort', onAbort)
    }
    const timer = setTimeout(() => {
      cleanup()
      resolve()
    }, delayMs)
    const onAbort = () => {
      cleanup()
      reject(new AiError('aborted'))
    }
    signal?.addEventListener('abort', onAbort, { once: true })
  })
}

export async function ask(prompt: string, input?: unknown, options: AskOptions = {}): Promise<any> {
  const retriesValue = options.retries
  const retries =
    typeof retriesValue === 'number' && Number.isFinite(retriesValue)
      ? Math.max(0, Math.floor(retriesValue))
      : DEFAULT_RETRIES
  const baseDelay =
    typeof options.retryDelayMs === 'number' &&
    Number.isFinite(options.retryDelayMs) &&
    options.retryDelayMs >= 0
      ? options.retryDelayMs
      : DEFAULT_RETRY_DELAY_MS
  const maxAttempts = retries + 1
  let attempt = 1
  for (;;) {
    if (options.signal?.aborted) throw new AiError('aborted')
    try {
      return await askOnce(prompt, input, options)
    } catch (error) {
      if (options.signal?.aborted) throw new AiError('aborted')
      if (!isRetryableError(error) || attempt >= maxAttempts) throw error
      const delayMs = Math.min(MAX_RETRY_DELAY_MS, baseDelay * 2 ** (attempt - 1))
      options.onRetry?.({ attempt: attempt + 1, maxAttempts, delayMs, error })
      await waitForRetry(delayMs, options.signal)
      attempt += 1
    }
  }
}

async function askOnce(prompt: string, input?: unknown, options: AskOptions = {}): Promise<any> {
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

  const contentType = (response.headers.get('content-type') || '').toLowerCase()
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

export async function cached<T>(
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
          return entry.v
        }
        try {
          storage.removeItem(storageKey)
        } catch {}
      }
    } catch {}
  }
  const value = await make()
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
}

export function hashText(text: string): string {
  let hash = 2166136261
  for (let i = 0; i < text.length; i++) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(36)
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
    const html = root.innerHTML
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
      const execCommand = (document as unknown as { execCommand?: (commandId: string) => boolean })
        .execCommand
      ok = Boolean(execCommand?.call(document, 'copy'))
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
