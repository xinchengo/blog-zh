interface RateLimitBinding {
  limit(options: { key: string }): Promise<{ success: boolean }>
}

interface FetcherBinding {
  fetch(input: string | URL | Request, init?: RequestInit): Promise<Response>
}

interface Env {
  ASSETS?: { fetch(request: Request): Promise<Response> }
  AI_UPSTREAM?: FetcherBinding
  OPENAI_API_KEY?: string
  OPENAI_BASE_URL?: string
  OPENAI_MODEL?: string
  AI_ALLOWED_MODELS?: string
  OPENAI_JSON_MODE?: string
  OPENAI_AUTH_MODE?: string
  UPSTREAM_TIMEOUT_MS?: string
  AI_MOCK?: string
  ALLOWED_ORIGINS?: string
  AI_RATE_LIMITER?: RateLimitBinding
}

type Role = 'user' | 'assistant'
type HistoryItem = { role: Role; content: string }

const MAX_BODY_BYTES = 512 * 1024
const MAX_PROMPT_CHARS = 2000
const MAX_INPUT_CHARS = 48000
const MAX_SYSTEM_CHARS = 4000
const MAX_HISTORY_ITEMS = 8
const MAX_HISTORY_CONTENT = 4000
const MIN_MAX_TOKENS = 64
const MAX_MAX_TOKENS = 16384
const DEFAULT_MAX_TOKENS = 400
const DEFAULT_UPSTREAM_TIMEOUT_MS = 120000
const MIN_UPSTREAM_TIMEOUT_MS = 50
const MAX_UPSTREAM_TIMEOUT_MS = 300000
const MAX_UPSTREAM_ERROR_BYTES = 16384
const MOCK_CHUNK_SIZE = 4
const MOCK_CHUNK_DELAY_MS = 14

const encoder = new TextEncoder()

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

function jsonResponse(
  payload: unknown,
  status: number,
  extraHeaders: Record<string, string> = {}
): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'X-Content-Type-Options': 'nosniff',
      ...extraHeaders
    }
  })
}

function errorResponse(
  code: string,
  message: string,
  status: number,
  extraHeaders: Record<string, string> = {}
): Response {
  return jsonResponse({ error: { code, message } }, status, extraHeaders)
}

function upstreamTimeoutMs(env: Env): number {
  const raw = env.UPSTREAM_TIMEOUT_MS
  if (raw === undefined || raw === null || String(raw).trim() === '') {
    return DEFAULT_UPSTREAM_TIMEOUT_MS
  }
  const parsed = Number(raw)
  if (!Number.isFinite(parsed) || parsed <= 0) return DEFAULT_UPSTREAM_TIMEOUT_MS
  return Math.min(MAX_UPSTREAM_TIMEOUT_MS, Math.max(MIN_UPSTREAM_TIMEOUT_MS, Math.round(parsed)))
}

type UpstreamAuthMode = 'bearer' | 'none'

function upstreamAuthMode(env: Env): UpstreamAuthMode {
  return (env.OPENAI_AUTH_MODE || '').trim().toLowerCase() === 'none' ? 'none' : 'bearer'
}

function hasLiveUpstreamConfig(env: Env): boolean {
  if (upstreamAuthMode(env) === 'none') {
    return Boolean((env.OPENAI_BASE_URL || '').trim() && (env.OPENAI_MODEL || '').trim())
  }
  return Boolean((env.OPENAI_API_KEY || '').trim())
}

function defaultModel(env: Env): string {
  const raw = (env.OPENAI_MODEL || '').trim()
  return raw || 'gpt-4o-mini'
}

function allowedModels(env: Env): string[] {
  const models: string[] = []
  const seen = new Set<string>()
  const add = (value: string) => {
    const id = value.trim()
    if (!id || seen.has(id)) return
    seen.add(id)
    models.push(id)
  }
  add(defaultModel(env))
  for (const item of (env.AI_ALLOWED_MODELS || '').split(',')) add(item)
  return models
}

function resolveModel(env: Env, requested: unknown): string {
  const fallback = defaultModel(env)
  if (typeof requested !== 'string') return fallback
  const candidate = requested.trim()
  if (!candidate) return fallback
  return allowedModels(env).includes(candidate) ? candidate : fallback
}

function upstreamErrorStatus(code: string): number {
  if (code === 'upstream_rate_limited') return 503
  if (code === 'upstream_timeout') return 504
  return 502
}

function upstreamErrorMessage(code: string): string {
  switch (code) {
    case 'upstream_auth':
      return 'Upstream AI authentication failed'
    case 'upstream_rate_limited':
      return 'Upstream AI rate limit reached'
    case 'upstream_timeout':
      return 'Upstream AI request timed out'
    case 'upstream_unreachable':
      return 'Unable to reach upstream AI service'
    case 'upstream_truncated':
      return 'Upstream response was truncated'
    case 'empty_response':
      return 'Upstream returned an empty response'
    default:
      return 'Upstream AI service returned an error'
  }
}

function isTruncatedFinishReason(value: unknown): boolean {
  if (typeof value !== 'string') return false
  const reason = value.trim().toLowerCase()
  return reason === 'length' || reason === 'max_tokens' || reason === 'max_output_tokens'
}

function extractUpstreamError(payload: unknown): unknown {
  if (!isRecord(payload)) return undefined
  if (payload.error !== undefined && payload.error !== null) return payload.error
  if (Array.isArray(payload.errors)) {
    const first = payload.errors.find((item) => item !== undefined && item !== null)
    if (first !== undefined) return first
  }
  if (payload.success === false) return payload
  return undefined
}

function classifyUpstreamError(detail: unknown): string {
  if (isRecord(detail)) {
    const rawCode = detail.code ?? detail.status ?? detail.status_code
    const numericCode =
      typeof rawCode === 'number'
        ? rawCode
        : typeof rawCode === 'string' && rawCode.trim()
          ? Number(rawCode)
          : NaN
    const type = typeof detail.type === 'string' ? detail.type.toLowerCase() : ''
    const message = typeof detail.message === 'string' ? detail.message.toLowerCase() : ''
    if (
      numericCode === 429 ||
      type.includes('rate_limit') ||
      type.includes('rate-limit') ||
      message.includes('rate limit') ||
      message.includes('too many requests') ||
      message.includes('quota')
    ) {
      return 'upstream_rate_limited'
    }
    if (
      numericCode === 401 ||
      numericCode === 403 ||
      type.includes('auth') ||
      message.includes('unauthorized') ||
      message.includes('invalid api key') ||
      message.includes('authentication')
    ) {
      return 'upstream_auth'
    }
    if (
      numericCode === 408 ||
      numericCode === 504 ||
      type.includes('timeout') ||
      message.includes('timed out') ||
      message.includes('timeout')
    ) {
      return 'upstream_timeout'
    }
  } else if (typeof detail === 'string') {
    const lower = detail.toLowerCase()
    if (lower.includes('rate limit') || lower.includes('quota')) return 'upstream_rate_limited'
    if (lower.includes('unauthorized') || lower.includes('api key')) return 'upstream_auth'
    if (lower.includes('timeout') || lower.includes('timed out')) return 'upstream_timeout'
  }
  return 'upstream_error'
}

function classifyHttpStatus(status: number, detail: unknown): string {
  if (status === 401 || status === 403) return 'upstream_auth'
  if (status === 429) return 'upstream_rate_limited'
  if (status === 408 || status === 504) return 'upstream_timeout'
  if (detail !== undefined) {
    const classified = classifyUpstreamError(detail)
    if (classified !== 'upstream_error') return classified
  }
  return 'upstream_error'
}

async function readUpstreamErrorDetail(response: Response): Promise<unknown> {
  if (!response.body) return undefined
  const reader = response.body.getReader()
  const chunks: Uint8Array[] = []
  let size = 0
  try {
    while (size < MAX_UPSTREAM_ERROR_BYTES) {
      const { value, done } = await reader.read()
      if (done) break
      if (!value || !value.byteLength) continue
      if (size + value.byteLength > MAX_UPSTREAM_ERROR_BYTES) {
        chunks.push(value.slice(0, MAX_UPSTREAM_ERROR_BYTES - size))
        size = MAX_UPSTREAM_ERROR_BYTES
        break
      }
      chunks.push(value)
      size += value.byteLength
    }
  } catch {
  } finally {
    try {
      await reader.cancel()
    } catch {}
    try {
      reader.releaseLock()
    } catch {}
  }
  if (!chunks.length) return undefined
  const merged = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) {
    merged.set(chunk, offset)
    offset += chunk.byteLength
  }
  let parsed: unknown
  try {
    parsed = JSON.parse(new TextDecoder().decode(merged))
  } catch {
    return undefined
  }
  const extracted = extractUpstreamError(parsed)
  return extracted !== undefined ? extracted : parsed
}

function allowList(env: Env): Set<string> {
  return new Set(
    (env.ALLOWED_ORIGINS || '')
      .split(',')
      .map((item) => item.trim())
      .filter(Boolean)
  )
}

function isRequestAllowed(request: Request, env: Env): boolean {
  const origin = request.headers.get('Origin')
  const fetchSite = request.headers.get('Sec-Fetch-Site')?.toLowerCase() || ''
  const requestOrigin = new URL(request.url).origin
  const allow = allowList(env)

  if (origin) {
    if (origin !== requestOrigin && !allow.has(origin)) return false
    if (fetchSite === 'cross-site' && !allow.has(origin)) return false
    return true
  }
  if (fetchSite && fetchSite !== 'same-origin' && fetchSite !== 'none') return false
  return true
}

function corsHeaders(request: Request, env: Env): { allowed: boolean; headers: Record<string, string> } {
  if (!isRequestAllowed(request, env)) return { allowed: false, headers: {} }

  const origin = request.headers.get('Origin')
  if (!origin) return { allowed: true, headers: {} }
  return {
    allowed: true,
    headers: {
      'Access-Control-Allow-Origin': origin,
      'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
      'Access-Control-Allow-Headers': 'Content-Type, Accept',
      'Access-Control-Max-Age': '86400',
      Vary: 'Origin'
    }
  }
}

function parseHistory(value: unknown): HistoryItem[] | null {
  if (value === undefined || value === null) return []
  if (!Array.isArray(value) || value.length > MAX_HISTORY_ITEMS) return null
  const history: HistoryItem[] = []
  for (const item of value) {
    if (!isRecord(item)) return null
    const { role, content } = item
    if (role !== 'user' && role !== 'assistant') return null
    if (typeof content !== 'string') return null
    const trimmed = content.trim()
    if (!trimmed || trimmed.length > MAX_HISTORY_CONTENT) return null
    history.push({ role, content: trimmed })
  }
  return history
}

function parseMaxTokens(value: unknown): number | null {
  if (value === undefined || value === null) return DEFAULT_MAX_TOKENS
  if (typeof value !== 'number' || !Number.isFinite(value)) return null
  return Math.min(MAX_MAX_TOKENS, Math.max(MIN_MAX_TOKENS, Math.round(value)))
}

function getClientKey(request: Request): string {
  const direct = request.headers.get('CF-Connecting-IP')?.trim()
  if (direct) return direct
  const forwarded = request.headers.get('X-Forwarded-For')?.split(',')[0]?.trim()
  if (forwarded) return forwarded
  return 'anonymous'
}

function stripMarkdown(text: string): string {
  return text
    .replace(/```[\s\S]*?```/g, ' ')
    .replace(/`([^`]+)`/g, '$1')
    .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
    .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
    .replace(/^\s{0,3}#{1,6}\s+/gm, '')
    .replace(/^\s*[-*+]\s+/gm, '')
    .replace(/^\s*\d+\.\s+/gm, '')
    .replace(/^\s*>\s?/gm, '')
    .replace(/^\s*\|.*\|\s*$/gm, ' ')
    .replace(/^\s*:::.*$/gm, ' ')
    .replace(/[*_~]/g, '')
    .replace(/\s+/g, ' ')
    .trim()
}

function splitSentences(text: string): string[] {
  return text
    .split(/[。！？!?；;]+|\.(?=\s|$)/)
    .map((item) => item.replace(/\s+/g, ' ').trim())
    .filter((item) => item.length >= 6)
}

function clip(text: string, max: number): string {
  const clean = text.replace(/\s+/g, ' ').trim()
  if (clean.length <= max) return clean
  return clean.slice(0, max).replace(/[，,、；;：:\s]+$/, '') + '…'
}

function ensureSentence(text: string): string {
  const clean = text.replace(/[。！？!?；;.\s]+$/, '').trim()
  return clean ? `${clean}。` : ''
}

function promptTerms(prompt: string): string[] {
  const lower = prompt.toLowerCase()
  const terms: string[] = []
  const seen = new Set<string>()
  const add = (term: string) => {
    if (terms.length >= 16 || !term || seen.has(term)) return
    seen.add(term)
    terms.push(term)
  }
  for (const word of lower.match(/[a-z0-9]{3,}/g) || []) add(word)
  for (const segment of lower.match(/[\u3400-\u9fff]{2,}/g) || []) {
    if (segment.length <= 8) add(segment)
    for (let i = 0; i < segment.length - 1; i += 1) add(segment.slice(i, i + 2))
  }
  return terms
}

function bestSnippet(text: string, prompt: string, maxSentences = 2): string {
  const sentences = splitSentences(text)
  if (!sentences.length) return clip(text, 120)
  const terms = promptTerms(prompt)
  const scored = sentences.map((sentence, index) => {
    const lower = sentence.toLowerCase()
    let score = 0
    for (const term of terms) {
      if (term.length >= 2 && lower.includes(term)) score += term.length >= 3 ? 2 : 1
    }
    return { sentence, index, score }
  })
  scored.sort((a, b) => b.score - a.score || a.index - b.index)
  const picked = scored
    .filter((item) => item.score > 0)
    .slice(0, maxSentences)
    .sort((a, b) => a.index - b.index)
  const chosen = picked.length ? picked : scored.slice(0, maxSentences).sort((a, b) => a.index - b.index)
  return chosen.map((item) => clip(item.sentence, 70)).join(' ')
}

function buildMockSummary(input: string): string {
  const clean = stripMarkdown(input)
  const sentences = splitSentences(clean)
  if (!sentences.length) return '【Mock 演示】这篇文章暂时没有可供总结的正文。'
  const first = sentences[0]
  const middle = sentences[Math.floor((sentences.length - 1) * 0.45)] || first
  const last = sentences[sentences.length - 1] || middle
  return `【Mock 演示】${ensureSentence(clip(first, 72))}${ensureSentence(clip(middle, 72))}${ensureSentence(clip(last, 72))}`
}

function buildMockText(
  prompt: string,
  input: string,
  system: string,
  wantsJson: boolean
): string {
  const isHelpdesk = /站内问答助手|只能依据下面提供的本站文章/.test(system)
  const isAuthor = !isHelpdesk && /作者|第一人称/.test(system)
  const isSummary = !isHelpdesk && !isAuthor && /总结|摘要|TL;?DR|summar/i.test(prompt)
  const cleanInput = isHelpdesk
    ? stripMarkdown(
        input
          .replace(/^#{1,6}\s+.*$/gm, '')
          .replace(/^链接:\s*.*$/gm, '')
      )
    : stripMarkdown(input.replace(/^\s*#\s+.*$/m, ''))

  let answer: string
  if (isHelpdesk) {
    if (!cleanInput) {
      answer = `【Mock 演示】没有检索到与“${clip(prompt, 26)}”直接相关的本站文章，请换一个关键词再试。`
    } else {
      const titles = [...input.matchAll(/^##\s+(.+)$/gm)].map((match) => match[1].trim())
      const title = titles[0] ? `《${titles[0]}》` : '提供的文章'
      const snippet = bestSnippet(cleanInput, prompt, 2)
      answer = `【Mock 演示】根据${title}：${clip(snippet, 120)}。`
    }
  } else if (isAuthor) {
    if (!cleanInput) {
      answer = '【Mock 演示】文章里没有找到与这个问题直接相关的内容。'
    } else {
      const snippet = bestSnippet(cleanInput, prompt, 2)
      answer = `【Mock 演示】从这篇笔记来看，${clip(snippet, 110)}。更完整的细节请以文中对应小节为准。`
    }
  } else if (isSummary) {
    answer = buildMockSummary(cleanInput)
  } else {
    const snippet = cleanInput ? bestSnippet(cleanInput, prompt, 1) : ''
    answer = snippet
      ? `【Mock 演示】关于“${clip(prompt, 36)}”，可参考：${clip(snippet, 100)}。当前未调用外部模型。`
      : `【Mock 演示】已收到“${clip(prompt, 40)}”。当前为本地模拟模式，未调用外部模型。`
  }

  if (!wantsJson) return answer
  return JSON.stringify({
    mock: true,
    answer,
    prompt: clip(prompt, 120)
  })
}

function sseHeaders(extra: Record<string, string> = {}): Record<string, string> {
  return {
    'Content-Type': 'text/event-stream; charset=utf-8',
    'Cache-Control': 'no-cache, no-transform',
    'X-Accel-Buffering': 'no',
    'X-Content-Type-Options': 'nosniff',
    ...extra
  }
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

function mockSseResponse(
  text: string,
  meta: Record<string, unknown>,
  extraHeaders: Record<string, string>
): Response {
  const chars = Array.from(text)
  let cancelled = false
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: unknown) => {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`))
      }
      try {
        send({ type: 'meta', ...meta })
        for (let i = 0; i < chars.length; i += MOCK_CHUNK_SIZE) {
          if (cancelled) return
          send({ type: 'delta', text: chars.slice(i, i + MOCK_CHUNK_SIZE).join('') })
          await sleep(MOCK_CHUNK_DELAY_MS)
        }
        if (cancelled) return
        send({ type: 'done', text, ...meta })
        controller.enqueue(encoder.encode('data: [DONE]\n\n'))
      } catch {
        if (!cancelled) {
          try {
            send({ type: 'error', code: 'stream_error', message: 'Stream failed' })
          } catch {}
        }
      } finally {
        if (!cancelled) {
          try {
            controller.close()
          } catch {}
        }
      }
    },
    cancel() {
      cancelled = true
    }
  })
  return new Response(stream, { headers: sseHeaders(extraHeaders) })
}

function streamTextResponse(
  text: string,
  meta: Record<string, unknown>,
  extraHeaders: Record<string, string>
): Response {
  const chars = Array.from(text)
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      const send = (event: unknown) => {
        controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`))
      }
      send({ type: 'meta', ...meta })
      for (let i = 0; i < chars.length; i += 12) {
        send({ type: 'delta', text: chars.slice(i, i + 12).join('') })
      }
      send({ type: 'done', text, ...meta })
      controller.enqueue(encoder.encode('data: [DONE]\n\n'))
      controller.close()
    }
  })
  return new Response(stream, { headers: sseHeaders(extraHeaders) })
}

function extractContent(payload: unknown): string | null {
  if (!isRecord(payload)) return null
  const choices = payload.choices
  if (!Array.isArray(choices) || !choices.length) return null
  const choice = choices[0]
  if (!isRecord(choice)) return null

  const candidates = [
    isRecord(choice.message) ? choice.message.content : undefined,
    isRecord(choice.delta) ? choice.delta.content : undefined,
    choice.text
  ]
  for (const candidate of candidates) {
    if (typeof candidate === 'string') return candidate
    if (Array.isArray(candidate)) {
      const joined = candidate
        .map((part) => {
          if (typeof part === 'string') return part
          if (isRecord(part) && typeof part.text === 'string') return part.text
          return ''
        })
        .join('')
      if (joined) return joined
    }
  }
  return null
}

function parseJsonText(text: string): unknown {
  const trimmed = text.trim()
  const fenced = /^```(?:json)?\s*([\s\S]*?)\s*```$/i.exec(trimmed)
  const candidate = fenced ? fenced[1].trim() : trimmed
  try {
    return JSON.parse(candidate)
  } catch {
    return undefined
  }
}

function upstreamUrl(env: Env): string {
  const base = (env.OPENAI_BASE_URL || 'https://api.openai.com/v1').trim().replace(/\/+$/, '')
  if (/\/chat\/completions$/i.test(base)) return base
  try {
    const parsed = new URL(base)
    if (!parsed.pathname || parsed.pathname === '/') return `${base}/v1/chat/completions`
  } catch {
    return `${base}/chat/completions`
  }
  return `${base}/chat/completions`
}

function transformUpstreamSse(
  upstream: Response,
  meta: Record<string, unknown>,
  extraHeaders: Record<string, string>,
  abortController: AbortController,
  timeoutMs: number,
  clientSignal?: AbortSignal
): Response {
  const reader = upstream.body!.getReader()
  const streamDecoder = new TextDecoder()
  let cancelledByClient = false
  let idleTimer: ReturnType<typeof setTimeout> | null = null
  let detachClient = () => {}
  const clearIdle = () => {
    if (idleTimer !== null) {
      clearTimeout(idleTimer)
      idleTimer = null
    }
  }

  const stream = new ReadableStream<Uint8Array>({
    async start(out) {
      let buffer = ''
      let fullText = ''
      let closed = false
      let sawFinishReason = false
      let truncated = false
      const send = (event: unknown) => {
        out.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`))
      }
      const closeOut = () => {
        try {
          out.close()
        } catch {}
      }
      const stopUpstream = () => {
        try {
          abortController.abort()
        } catch {}
        reader.cancel().catch(() => {})
      }
      const finish = () => {
        if (closed) return
        closed = true
        clearIdle()
        stopUpstream()
        try {
          send({ type: 'done', text: fullText, ...meta })
          out.enqueue(encoder.encode('data: [DONE]\n\n'))
        } catch {}
        closeOut()
      }
      const fail = (code: string) => {
        if (closed) return
        closed = true
        clearIdle()
        stopUpstream()
        try {
          send({ type: 'error', code, message: upstreamErrorMessage(code) })
        } catch {}
        closeOut()
      }
      const onClientAbort = () => {
        if (closed) return
        cancelledByClient = true
        closed = true
        clearIdle()
        stopUpstream()
        closeOut()
      }
      if (clientSignal) {
        if (clientSignal.aborted) {
          cancelledByClient = true
          closed = true
          stopUpstream()
          closeOut()
        } else {
          clientSignal.addEventListener('abort', onClientAbort, { once: true })
          detachClient = () => clientSignal.removeEventListener('abort', onClientAbort)
        }
      }
      const armIdle = () => {
        clearIdle()
        idleTimer = setTimeout(() => {
          if (closed) return
          fail('upstream_timeout')
        }, timeoutMs)
      }
      const processBlock = (block: string) => {
        const dataLines = block
          .split(/\r?\n/)
          .filter((line) => line.startsWith('data:'))
          .map((line) => line.slice(5).trimStart())
        if (!dataLines.length) return
        const raw = dataLines.join('\n').trim()
        if (!raw) return
        if (raw === '[DONE]') {
          if (truncated) fail('upstream_truncated')
          else finish()
          return
        }
        let payload: unknown
        try {
          payload = JSON.parse(raw)
        } catch {
          return
        }
        const upstreamError = extractUpstreamError(payload)
        if (upstreamError !== undefined) {
          fail(classifyUpstreamError(upstreamError))
          return
        }
        const choices = isRecord(payload) ? payload.choices : undefined
        if (Array.isArray(choices)) {
          for (const choice of choices) {
            if (!isRecord(choice)) continue
            if (choice.finish_reason === 'error' || choice.finish_reason === 'failed') {
              fail(classifyUpstreamError(choice.error))
              return
            }
            if (isTruncatedFinishReason(choice.finish_reason)) truncated = true
            if (typeof choice.finish_reason === 'string' && choice.finish_reason) {
              sawFinishReason = true
            }
          }
        }
        const delta = extractContent(payload)
        if (delta) {
          fullText += delta
          send({ type: 'delta', text: delta })
        }
      }

      try {
        if (closed) return
        send({ type: 'meta', ...meta })
        armIdle()
        while (!closed) {
          const { value, done } = await reader.read()
          if (done) break
          armIdle()
          buffer += streamDecoder.decode(value, { stream: true })
          let separator = /\r?\n\r?\n/.exec(buffer)
          while (separator && !closed) {
            const block = buffer.slice(0, separator.index)
            buffer = buffer.slice(separator.index + separator[0].length)
            processBlock(block)
            separator = /\r?\n\r?\n/.exec(buffer)
          }
        }
        if (!closed) {
          buffer += streamDecoder.decode()
          if (buffer.trim()) processBlock(buffer)
        }
        if (!closed) {
          if (truncated) fail('upstream_truncated')
          else if (sawFinishReason) finish()
          else if (fullText) fail('upstream_unreachable')
          else fail('empty_response')
        }
      } catch (error) {
        if (!closed && !cancelledByClient) {
          if (error instanceof Error && error.name === 'AbortError' && abortController.signal.aborted) {
            fail('upstream_timeout')
          } else {
            fail('upstream_unreachable')
          }
        }
      } finally {
        clearIdle()
        detachClient()
        try {
          await reader.cancel()
        } catch {}
        try {
          reader.releaseLock()
        } catch {}
      }
    },
    cancel() {
      cancelledByClient = true
      clearIdle()
      detachClient()
      abortController.abort()
      reader.cancel().catch(() => {})
    }
  })
  return new Response(stream, { headers: sseHeaders(extraHeaders) })
}

async function handleLive(
  env: Env,
  cors: Record<string, string>,
  payload: {
    prompt: string
    input: string
    system: string
    history: HistoryItem[]
    maxTokens: number
    model: string
    wantsJson: boolean
    stream: boolean
  },
  requestSignal?: AbortSignal
): Promise<Response> {
  if (requestSignal?.aborted) {
    return errorResponse('aborted', 'Request aborted', 499, cors)
  }
  const authMode = upstreamAuthMode(env)
  const apiKey = (env.OPENAI_API_KEY || '').trim()
  const model = payload.model
  const meta = { mode: 'live', model, mock: false }
  const messages: Array<{ role: string; content: string }> = []
  if (payload.system) messages.push({ role: 'system', content: payload.system })
  for (const item of payload.history) messages.push({ role: item.role, content: item.content })
  const finalContent = payload.input
    ? `${payload.input}\n\n---\n\n${payload.prompt}`
    : payload.prompt
  messages.push({ role: 'user', content: finalContent })

  const upstreamBody: Record<string, unknown> = {
    model,
    messages,
    max_tokens: payload.maxTokens,
    stream: payload.stream
  }
  if (payload.wantsJson) {
    const mode = (env.OPENAI_JSON_MODE || 'response_format').toLowerCase()
    if (mode === 'response_format') {
      upstreamBody.response_format = { type: 'json_object' }
    } else if (mode === 'prompt') {
      messages[messages.length - 1].content += '\n\nReturn only a valid JSON object.'
    }
  }

  const timeoutMs = upstreamTimeoutMs(env)
  const abortController = new AbortController()
  let timedOut = false
  let clientAborted = false
  const onClientAbort = () => {
    clientAborted = true
    abortController.abort()
  }
  if (requestSignal) requestSignal.addEventListener('abort', onClientAbort, { once: true })
  const detachRequest = () => {
    if (requestSignal) requestSignal.removeEventListener('abort', onClientAbort)
  }
  const timer = setTimeout(() => {
    timedOut = true
    abortController.abort()
  }, timeoutMs)
  const cleanup = () => {
    clearTimeout(timer)
    detachRequest()
  }
  let upstream: Response
  try {
    const upstreamHeaders: Record<string, string> = {
      'Content-Type': 'application/json',
      Accept: payload.stream ? 'text/event-stream' : 'application/json'
    }
    if (authMode === 'bearer') {
      upstreamHeaders.Authorization = `Bearer ${apiKey}`
    }
    const upstreamInit: RequestInit = {
      method: 'POST',
      headers: upstreamHeaders,
      body: JSON.stringify(upstreamBody),
      signal: abortController.signal
    }
    const targetUrl = upstreamUrl(env)
    const binding = env.AI_UPSTREAM
    upstream = binding
      ? await binding.fetch(targetUrl, upstreamInit)
      : await fetch(targetUrl, upstreamInit)
  } catch (error) {
    cleanup()
    if (clientAborted || requestSignal?.aborted) {
      return errorResponse('aborted', 'Request aborted', 499, cors)
    }
    if (timedOut || (error instanceof Error && error.name === 'AbortError')) {
      return errorResponse('upstream_timeout', upstreamErrorMessage('upstream_timeout'), 504, cors)
    }
    return errorResponse('upstream_unreachable', upstreamErrorMessage('upstream_unreachable'), 502, cors)
  }

  if (!upstream.ok) {
    const detail = await readUpstreamErrorDetail(upstream)
    cleanup()
    const code = classifyHttpStatus(upstream.status, detail)
    return errorResponse(code, upstreamErrorMessage(code), upstreamErrorStatus(code), cors)
  }

  const contentType = (upstream.headers.get('content-type') || '').toLowerCase()
  if (payload.stream && contentType.includes('text/event-stream') && upstream.body) {
    cleanup()
    return transformUpstreamSse(
      upstream,
      meta,
      cors,
      abortController,
      timeoutMs,
      requestSignal
    )
  }

  let raw: string
  try {
    raw = await upstream.text()
  } catch (error) {
    cleanup()
    if (clientAborted || requestSignal?.aborted) {
      return errorResponse('aborted', 'Request aborted', 499, cors)
    }
    if (timedOut || (error instanceof Error && error.name === 'AbortError')) {
      return errorResponse('upstream_timeout', upstreamErrorMessage('upstream_timeout'), 504, cors)
    }
    return errorResponse('upstream_unreachable', 'Unable to read upstream response', 502, cors)
  } finally {
    cleanup()
  }

  let parsed: unknown
  try {
    parsed = JSON.parse(raw)
  } catch {
    return errorResponse('upstream_error', 'Upstream returned invalid JSON', 502, cors)
  }
  const upstreamError = extractUpstreamError(parsed)
  if (upstreamError !== undefined) {
    const code = classifyUpstreamError(upstreamError)
    return errorResponse(code, upstreamErrorMessage(code), upstreamErrorStatus(code), cors)
  }
  const text = extractContent(parsed)
  const truncated = isRecord(parsed) && Array.isArray(parsed.choices)
    ? parsed.choices.some((choice) => isRecord(choice) && isTruncatedFinishReason(choice.finish_reason))
    : false
  if (truncated) {
    return errorResponse('upstream_truncated', upstreamErrorMessage('upstream_truncated'), 502, cors)
  }
  if (!text) {
    return errorResponse('empty_response', upstreamErrorMessage('empty_response'), 502, cors)
  }

  if (payload.stream) {
    return streamTextResponse(text, meta, cors)
  }

  let parsedJson: unknown
  let hasJson = false
  if (payload.wantsJson) {
    const parsed = parseJsonText(text)
    if (parsed !== undefined) {
      parsedJson = parsed
      hasJson = true
    }
  }
  return jsonResponse(
    {
      text,
      ...(hasJson ? { json: parsedJson } : {}),
      mock: false,
      mode: 'live',
      model
    },
    200,
    cors
  )
}

type BodyReadResult =
  | { ok: true; text: string }
  | { ok: false; reason: 'too_large' | 'read_error' }

async function readRequestBodyLimited(request: Request, limit: number): Promise<BodyReadResult> {
  const body = request.body
  if (!body) return { ok: true, text: '' }
  const reader = body.getReader()
  const chunks: Uint8Array[] = []
  let size = 0
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      if (!value || !value.byteLength) continue
      if (size + value.byteLength > limit) {
        try {
          await reader.cancel()
        } catch {}
        return { ok: false, reason: 'too_large' }
      }
      chunks.push(value)
      size += value.byteLength
    }
  } catch {
    return { ok: false, reason: 'read_error' }
  } finally {
    try {
      reader.releaseLock()
    } catch {}
  }
  if (!chunks.length) return { ok: true, text: '' }
  const merged = new Uint8Array(size)
  let offset = 0
  for (const chunk of chunks) {
    merged.set(chunk, offset)
    offset += chunk.byteLength
  }
  return { ok: true, text: new TextDecoder().decode(merged) }
}

async function handleChat(request: Request, env: Env, cors: Record<string, string>): Promise<Response> {
  if (request.signal.aborted) {
    return errorResponse('aborted', 'Request aborted', 499, cors)
  }
  const declaredLength = Number(request.headers.get('Content-Length') || '0')
  if (Number.isFinite(declaredLength) && declaredLength > MAX_BODY_BYTES) {
    return errorResponse('payload_too_large', 'Request body is too large', 413, cors)
  }

  const bodyResult = await readRequestBodyLimited(request, MAX_BODY_BYTES)
  if (!bodyResult.ok) {
    if (bodyResult.reason === 'too_large') {
      return errorResponse('payload_too_large', 'Request body is too large', 413, cors)
    }
    return errorResponse('bad_request', 'Unable to read request body', 400, cors)
  }
  const raw = bodyResult.text

  let body: unknown
  try {
    body = JSON.parse(raw)
  } catch {
    return errorResponse('bad_request', 'Request body must be valid JSON', 400, cors)
  }
  if (!isRecord(body)) {
    return errorResponse('bad_request', 'Request body must be a JSON object', 400, cors)
  }

  if (typeof body.prompt !== 'string' || !body.prompt.trim()) {
    return errorResponse('bad_request', 'prompt is required', 400, cors)
  }
  const prompt = body.prompt.trim()
  if (prompt.length > MAX_PROMPT_CHARS) {
    return errorResponse('bad_request', `prompt must be at most ${MAX_PROMPT_CHARS} characters`, 400, cors)
  }

  let input = ''
  if (typeof body.input === 'string') input = body.input
  else if (body.input !== undefined && body.input !== null) {
    try {
      input = JSON.stringify(body.input)
    } catch {
      return errorResponse('bad_request', 'input must be serializable', 400, cors)
    }
  }
  if (input.length > MAX_INPUT_CHARS) {
    return errorResponse('payload_too_large', `input must be at most ${MAX_INPUT_CHARS} characters`, 413, cors)
  }

  if (body.system !== undefined && body.system !== null && typeof body.system !== 'string') {
    return errorResponse('bad_request', 'system must be a string', 400, cors)
  }
  const system = typeof body.system === 'string' ? body.system.trim() : ''
  if (system.length > MAX_SYSTEM_CHARS) {
    return errorResponse('bad_request', `system must be at most ${MAX_SYSTEM_CHARS} characters`, 400, cors)
  }

  const history = parseHistory(body.history)
  if (!history) {
    return errorResponse('bad_request', 'history is invalid or exceeds 8 items', 400, cors)
  }
  const maxTokens = parseMaxTokens(body.maxTokens)
  if (!maxTokens) {
    return errorResponse('bad_request', 'maxTokens must be a number', 400, cors)
  }
  if (body.json !== undefined && typeof body.json !== 'boolean') {
    return errorResponse('bad_request', 'json must be a boolean', 400, cors)
  }
  if (body.stream !== undefined && typeof body.stream !== 'boolean') {
    return errorResponse('bad_request', 'stream must be a boolean', 400, cors)
  }
  const wantsJson = Boolean(body.json)
  const stream = Boolean(body.stream)

  if (env.AI_RATE_LIMITER) {
    try {
      const result = await env.AI_RATE_LIMITER.limit({ key: `ai-chat:${getClientKey(request)}` })
      if (!result.success) {
        return errorResponse('rate_limited', 'Too many requests', 429, {
          ...cors,
          'Retry-After': '60'
        })
      }
    } catch {}
  }

  const mock = env.AI_MOCK === '1'
  if (!mock && !hasLiveUpstreamConfig(env)) {
    return errorResponse('no_key', 'AI service is not configured', 503, cors)
  }

  if (mock) {
    const meta = { mode: 'mock', model: 'mock', mock: true }
    const text = buildMockText(prompt, input, system, wantsJson)
    if (stream) return mockSseResponse(text, meta, cors)
    let parsedJson: unknown
    let hasJson = false
    if (wantsJson) {
      const parsed = parseJsonText(text)
      if (parsed !== undefined) {
        parsedJson = parsed
        hasJson = true
      }
    }
    return jsonResponse(
      { text, ...(hasJson ? { json: parsedJson } : {}), ...meta },
      200,
      cors
    )
  }

  const model = resolveModel(env, body.model)
  return handleLive(
    env,
    cors,
    { prompt, input, system, history, maxTokens, model, wantsJson, stream },
    request.signal
  )
}

const worker = {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url)
    const rawPath = url.pathname
    const path = rawPath.length > 1 ? rawPath.replace(/\/+$/, '') : rawPath

    if (!path.startsWith('/api/')) {
      if (env.ASSETS) return env.ASSETS.fetch(request)
      return new Response('Not found', { status: 404 })
    }

    const cors = corsHeaders(request, env)
    if (request.method === 'OPTIONS') {
      if (!cors.allowed) {
        return new Response(null, { status: 403, headers: { Vary: 'Origin' } })
      }
      return new Response(null, { status: 204, headers: cors.headers })
    }
    if (!cors.allowed) {
      return errorResponse('forbidden_origin', 'Origin is not allowed', 403, { Vary: 'Origin' })
    }

    if (path === '/api/ai/health') {
      if (request.method !== 'GET') {
        return errorResponse('method_not_allowed', 'Use GET', 405, {
          ...cors.headers,
          Allow: 'GET, OPTIONS'
        })
      }
      const mock = env.AI_MOCK === '1'
      return jsonResponse(
        {
          ok: true,
          mode: mock ? 'mock' : 'live',
          configured: mock ? true : hasLiveUpstreamConfig(env),
          model: mock ? 'mock' : defaultModel(env),
          models: mock ? ['mock'] : allowedModels(env),
          rateLimit: Boolean(env.AI_RATE_LIMITER),
          vpc: Boolean(env.AI_UPSTREAM),
          time: new Date().toISOString()
        },
        200,
        cors.headers
      )
    }

    if (path === '/api/ai/chat') {
      if (request.method !== 'POST') {
        return errorResponse('method_not_allowed', 'Use POST', 405, {
          ...cors.headers,
          Allow: 'POST, OPTIONS'
        })
      }
      return handleChat(request, env, cors.headers)
    }

    return errorResponse('not_found', 'API route not found', 404, cors.headers)
  }
}

export default worker
