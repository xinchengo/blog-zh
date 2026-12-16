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

export async function ask(prompt: string, input?: unknown, options: AskOptions = {}): Promise<any> {
  const wantsStream = typeof options.stream === 'function'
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
      return JSON.parse(text)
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
    return JSON.parse(fullText)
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
