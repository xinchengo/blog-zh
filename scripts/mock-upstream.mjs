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

const server = http.createServer(async (req, res) => {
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
    const send = (payload) => res.write(`data: ${JSON.stringify(payload)}\n\n`)
    send({ choices: [{ delta: { role: 'assistant' } }] })
    for (const piece of ['这是', '来自本地', '模拟上游', '的流式回答。']) {
      await sleep(60)
      send({ choices: [{ delta: { content: piece } }] })
    }
    send({ choices: [{ delta: {}, finish_reason: 'stop' }] })
    res.write('data: [DONE]\n\n')
    res.end()
    return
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
