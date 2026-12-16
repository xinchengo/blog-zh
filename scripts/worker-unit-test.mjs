import assert from 'node:assert/strict'
import worker from '../worker/index.ts'

const ORIGIN = 'https://blog.example'
const chatRequest = (body, headers = {}) =>
  new Request(`${ORIGIN}/api/ai/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body: JSON.stringify(body)
  })

{
  const response = await worker.fetch(chatRequest({ prompt: 'hello' }), {})
  assert.equal(response.status, 503)
  const payload = await response.json()
  assert.equal(payload.error.code, 'no_key')
  console.log('PASS missing OPENAI_API_KEY without mock -> 503 no_key')
}

{
  const response = await worker.fetch(
    chatRequest({ prompt: '你好' }),
    { AI_MOCK: '1' }
  )
  assert.equal(response.status, 200)
  const payload = await response.json()
  assert.equal(payload.mock, true)
  assert.equal(payload.mode, 'mock')
  assert.ok(payload.text.includes('Mock'))
  console.log('PASS mock mode works without OPENAI_API_KEY')
}

{
  let seenKey = ''
  const response = await worker.fetch(
    chatRequest({ prompt: 'hello' }, { 'CF-Connecting-IP': '203.0.113.7' }),
    {
      AI_MOCK: '1',
      AI_RATE_LIMITER: {
        async limit({ key }) {
          seenKey = key
          return { success: false }
        }
      }
    }
  )
  assert.equal(response.status, 429)
  assert.equal(response.headers.get('Retry-After'), '60')
  const payload = await response.json()
  assert.equal(payload.error.code, 'rate_limited')
  assert.equal(seenKey, 'ai-chat:203.0.113.7')
  console.log('PASS injected rate limiter -> 429 rate_limited with per-IP key')
}

{
  const env = { AI_MOCK: '1', ALLOWED_ORIGINS: 'https://allowed.example' }
  const sameOrigin = await worker.fetch(
    chatRequest({ prompt: 'hi' }, { Origin: ORIGIN, 'Sec-Fetch-Site': 'same-origin' }),
    env
  )
  assert.equal(sameOrigin.status, 200)
  assert.equal(sameOrigin.headers.get('Access-Control-Allow-Origin'), ORIGIN)

  const allowed = await worker.fetch(
    chatRequest({ prompt: 'hi' }, { Origin: 'https://allowed.example', 'Sec-Fetch-Site': 'cross-site' }),
    env
  )
  assert.equal(allowed.status, 200)
  assert.equal(allowed.headers.get('Access-Control-Allow-Origin'), 'https://allowed.example')

  const denied = await worker.fetch(
    chatRequest({ prompt: 'hi' }, { Origin: 'https://denied.example', 'Sec-Fetch-Site': 'cross-site' }),
    env
  )
  assert.equal(denied.status, 403)
  assert.equal(denied.headers.get('Access-Control-Allow-Origin'), null)
  const payload = await denied.json()
  assert.equal(payload.error.code, 'forbidden_origin')

  const forgedFetchSite = await worker.fetch(
    chatRequest({ prompt: 'hi' }, { Origin: ORIGIN, 'Sec-Fetch-Site': 'cross-site' }),
    env
  )
  assert.equal(forgedFetchSite.status, 403)

  const crossSiteNoOrigin = await worker.fetch(
    chatRequest({ prompt: 'hi' }, { 'Sec-Fetch-Site': 'cross-site' }),
    env
  )
  assert.equal(crossSiteNoOrigin.status, 403)

  const sameSiteNoOrigin = await worker.fetch(
    chatRequest({ prompt: 'hi' }, { 'Sec-Fetch-Site': 'same-site' }),
    env
  )
  assert.equal(sameSiteNoOrigin.status, 403)

  const curlLike = await worker.fetch(chatRequest({ prompt: 'hi' }), env)
  assert.equal(curlLike.status, 200)

  const preflightDenied = await worker.fetch(
    new Request(`${ORIGIN}/api/ai/chat`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://denied.example', 'Sec-Fetch-Site': 'cross-site' }
    }),
    env
  )
  assert.equal(preflightDenied.status, 403)

  console.log('PASS Origin allowlist and Sec-Fetch-Site validation')
}

{
  const response = await worker.fetch(new Request(`${ORIGIN}/blog/example`), {
    ASSETS: { fetch: async (request) => new Response(`asset:${new URL(request.url).pathname}`) }
  })
  assert.equal(response.status, 200)
  assert.equal(await response.text(), 'asset:/blog/example')
  console.log('PASS non-API requests fall back to ASSETS binding')
}

{
  const realFetch = globalThis.fetch
  const calls = []
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), init })
    return new Response(
      JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'upstream ok' } }] }),
      { status: 200, headers: { 'Content-Type': 'application/json' } }
    )
  }
  try {
    const env = {
      OPENAI_API_KEY: 'unit-key',
      OPENAI_BASE_URL: 'https://upstream.example',
      OPENAI_MODEL: 'unit-model'
    }
    const response = await worker.fetch(
      chatRequest(
        {
          prompt: 'hello',
          system: 'sys',
          history: [{ role: 'user', content: 'prev' }],
          input: 'body'
        },
        { Origin: ORIGIN, 'Sec-Fetch-Site': 'same-origin' }
      ),
      env
    )
    assert.equal(response.status, 200)
    const payload = await response.json()
    assert.equal(payload.text, 'upstream ok')
    assert.equal(payload.mode, 'live')
    assert.equal(payload.model, 'unit-model')
    assert.equal(calls.length, 1)
    assert.equal(calls[0].url, 'https://upstream.example/v1/chat/completions')
    assert.equal(calls[0].init.headers.Authorization, 'Bearer unit-key')
    const sent = JSON.parse(calls[0].init.body)
    assert.equal(sent.model, 'unit-model')
    assert.deepEqual(sent.messages.map((message) => message.role), ['system', 'user', 'user'])
    assert.equal(sent.messages[2].content, 'body\n\n---\n\nhello')
    assert.ok(!JSON.stringify(payload).includes('unit-key'))

    await worker.fetch(chatRequest({ prompt: 'hi' }), { ...env, OPENAI_BASE_URL: 'https://upstream.example/v1/' })
    assert.equal(calls[1].url, 'https://upstream.example/v1/chat/completions')

    await worker.fetch(chatRequest({ prompt: 'hi' }), {
      ...env,
      OPENAI_BASE_URL: 'https://upstream.example/v1/chat/completions'
    })
    assert.equal(calls[2].url, 'https://upstream.example/v1/chat/completions')

    console.log('PASS OpenAI-compatible forwarding URL, auth header, messages, no key in response')
  } finally {
    globalThis.fetch = realFetch
  }
}
