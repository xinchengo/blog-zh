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
  signal?: AbortSignal
  onMeta?: (meta: AiMeta) => void
  endpoint?: string
}

export type RewriteOptions = {
  endpoint?: string
  maxTokens?: number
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

export function cached<T>(key: string, make: () => Promise<T>): Promise<T> {
  try {
    const hit = sessionStorage.getItem('ai:' + key)
    if (hit) return Promise.resolve(JSON.parse(hit) as T)
  } catch {}
  return make().then((value) => {
    try {
      sessionStorage.setItem('ai:' + key, JSON.stringify(value))
    } catch {}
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

// Rewrites every prose block in place (translation or plain-English), in batches, keeping inline tags.
export async function rewriteBlocks(
  root: HTMLElement,
  instruction: string,
  onProgress?: (done: number, total: number) => void,
  options: RewriteOptions = {}
): Promise<void> {
  const blocks = proseBlocks(root)
  if (!root.dataset.original) root.dataset.original = root.innerHTML
  if (!blocks.length) return
  const batches: HTMLElement[][] = []
  let cur: HTMLElement[] = []
  let size = 0
  for (const block of blocks) {
    const len = block.innerHTML.length
    if (cur.length && size + len > 6000) {
      batches.push(cur)
      cur = []
      size = 0
    }
    cur.push(block)
    size += len
  }
  if (cur.length) batches.push(cur)
  let done = 0
  for (const batch of batches) {
    if (options.signal?.aborted) throw new AiError('aborted')
    const payload = { blocks: batch.map((block) => block.innerHTML) }
    const res = await ask(instruction + REWRITE_SUFFIX, payload, {
      json: true,
      maxTokens: options.maxTokens ?? defaultAiConfig.maxTokens.translate,
      endpoint: options.endpoint,
      signal: options.signal,
      onMeta: options.onMeta
    })
    const out = Array.isArray(res?.blocks) ? res.blocks : null
    if (!out || out.length !== batch.length) throw new AiError('bad_json')
    batch.forEach((block, index) => {
      block.innerHTML = sanitizeHtml(String(out[index]))
    })
    done += batch.length
    onProgress?.(done, blocks.length)
  }
}

export function restoreBlocks(root: HTMLElement): void {
  if (root.dataset.original) {
    root.innerHTML = root.dataset.original
    delete root.dataset.original
    delete root.dataset.rewritten
    root.dispatchEvent(new CustomEvent('ai:content-restored', { bubbles: true }))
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
