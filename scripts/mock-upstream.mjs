import http from 'node:http'

const PORT = Number(process.env.MOCK_UPSTREAM_PORT || 9999)
const EXPECTED_KEY = process.env.MOCK_UPSTREAM_KEY || 'test-local-key'

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = []
    req.on('data', (chunk) => chunks.push(chunk))
    req.on('end', () => resolve(Buffer.concat(chunks).toString('utf8')))
    req.on('error', reject)
  })
}

function json(res, status, payload) {
  const body = JSON.stringify(payload)
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body)
  })
  res.end(body)
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms))
}

const onceCounters = new Map()
function consumeOnce(marker) {
  const count = onceCounters.get(marker) || 0
  onceCounters.set(marker, count + 1)
  return count === 0
}

const server = http.createServer(async (req, res) => {
  res.on('error', () => {})
  if (req.method === 'GET' && req.url === '/__health') {
    return json(res, 200, { ok: true })
  }
  if (req.method !== 'POST' || req.url !== '/v1/chat/completions') {
    return json(res, 404, { error: { message: 'Not found' } })
  }

  let body
  try {
    body = JSON.parse(await readBody(req))
  } catch {
    return json(res, 400, { error: { message: 'Invalid JSON' } })
  }

  const messages = Array.isArray(body.messages) ? body.messages : []
  const last = messages[messages.length - 1]
  const lastContent = typeof last?.content === 'string' ? last.content : ''
  const auth = req.headers.authorization || ''
  const logEntry = {
    model: body.model,
    stream: Boolean(body.stream),
    max_tokens: body.max_tokens,
    response_format: body.response_format || null,
    roles: messages.map((message) => message.role),
    system: messages.find((message) => message.role === 'system')?.content?.slice(0, 80) || '',
    user_chars: lastContent.length,
    user_has_context: lastContent.includes('---'),
    auth_ok: auth === `Bearer ${EXPECTED_KEY}`
  }
  console.log(JSON.stringify(logEntry))

  if (!logEntry.auth_ok) {
    return json(res, 401, { error: { message: 'Invalid API key' } })
  }
  if (lastContent.includes('__force_fail_once__') && consumeOnce('__force_fail_once__')) {
    return json(res, 500, { error: { message: 'Forced one-time server error' } })
  }
  if (lastContent.includes('__force_401__')) {
    return json(res, 401, { error: { message: 'Forced unauthorized' } })
  }
  if (lastContent.includes('__force_429__')) {
    return json(res, 429, { error: { message: 'Forced rate limit' } })
  }
  if (lastContent.includes('__force_500__')) {
    return json(res, 500, { error: { message: 'Forced server error' } })
  }

  if (body.stream) {
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache',
      Connection: 'keep-alive'
    })
    const send = (payload) => {
      if (!res.destroyed) res.write(`data: ${JSON.stringify(payload)}\n\n`)
    }
    const comment = (text) => {
      if (!res.destroyed) res.write(`: ${text}\n\n`)
    }
    const end = (text) => {
      if (!res.destroyed) res.write(`data: ${text}\n\n`)
      if (!res.destroyed) res.end()
    }
    const wait = async (ms) => {
      await sleep(ms)
      return res.destroyed || res.writableEnded
    }

    comment('OPENROUTER PROCESSING')
    send({ choices: [{ delta: { role: 'assistant' } }] })

    if (lastContent.includes('__force_stream_error__')) {
      await wait(20)
      send({ choices: [{ delta: { content: '部分回答' } }] })
      await wait(20)
      end(JSON.stringify({ error: { code: 429, message: 'Mock upstream stream rate limit' } }))
      return
    }
    if (lastContent.includes('__force_finish_error__')) {
      await wait(20)
      send({ choices: [{ delta: { content: '部分回答' } }] })
      await wait(20)
      send({ choices: [{ delta: {}, finish_reason: 'error' }] })
      res.end()
      return
    }
    if (lastContent.includes('__force_truncate__')) {
      await wait(20)
      send({ choices: [{ delta: { content: '被截断的回答' } }] })
      await wait(20)
      res.end()
      return
    }

    const slowOnce =
      lastContent.includes('__force_slow_once__') && consumeOnce('__force_slow_once__')
    const slow = lastContent.includes('__force_slow__') || slowOnce
    const keepalive = lastContent.includes('__force_keepalive__')
    const pieces = slow
      ? ['慢速', '流式', '传输', '测试', '。']
      : ['这是', '来自本地', '模拟上游', '的流式回答。']
    const delay = slow ? 320 : keepalive ? 40 : 60

    for (const piece of pieces) {
      if (await wait(delay)) return
      if (keepalive) comment('OPENROUTER PROCESSING')
      send({ choices: [{ delta: { content: piece } }] })
    }
    if (await wait(slow ? 120 : 30)) return
    send({ choices: [{ delta: {}, finish_reason: 'stop' }] })
    end('[DONE]')
    return
  }

  if (lastContent.includes('__force_stream_error__')) {
    return json(res, 200, {
      error: { code: 429, message: 'Mock upstream rate limit' }
    })
  }

  const wantsJson = Boolean(body.response_format)
  const content = wantsJson
    ? JSON.stringify({ ok: true, source: 'local-openai-compatible-mock', model: body.model })
    : `非流式回答：已收到 ${lastContent.length} 个字符的上下文。`
  return json(res, 200, {
    id: 'chatcmpl-local-mock',
    object: 'chat.completion',
    model: body.model,
    choices: [
      {
        index: 0,
        message: { role: 'assistant', content },
        finish_reason: 'stop'
      }
    ]
  })
})

server.listen(PORT, '127.0.0.1', () => {
  console.log(`mock upstream listening on http://127.0.0.1:${PORT}`)
})
