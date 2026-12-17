import assert from 'node:assert/strict'
import worker from '../worker/index.ts'

const ORIGIN = 'https://blog.example'
const encoder = new TextEncoder()
const decoder = new TextDecoder()
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

const chatRequest = (body, headers = {}) =>
  new Request(`${ORIGIN}/api/ai/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...headers },
    body: JSON.stringify(body)
  })

const liveEnv = {
  OPENAI_API_KEY: 'unit-key',
  OPENAI_BASE_URL: 'https://upstream.example',
  OPENAI_MODEL: 'unit-model'
}

async function withFetch(handler, fn) {
  const realFetch = globalThis.fetch
  globalThis.fetch = handler
  try {
    return await fn()
  } finally {
    globalThis.fetch = realFetch
  }
}

function sseBlock(event) {
  return `data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`
}

function makeSseResponse(produce, signal) {
  const stream = new ReadableStream({
    async start(controller) {
      const send = (text) => controller.enqueue(encoder.encode(text))
      const abort = () => {
        try {
          controller.error(new DOMException('Aborted', 'AbortError'))
        } catch {}
      }
      if (signal) {
        if (signal.aborted) return abort()
        signal.addEventListener('abort', abort, { once: true })
      }
      try {
        await produce(send, controller)
        if (!signal?.aborted) {
          try {
            controller.close()
          } catch {}
        }
      } catch (error) {
        if (!signal?.aborted) {
          try {
            controller.error(error)
          } catch {}
        }
      }
    },
    cancel() {}
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
  })
}

function openSseResponse(firstChunk, signal) {
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode(firstChunk))
      signal?.addEventListener(
        'abort',
        () => {
          try {
            controller.error(new DOMException('Aborted', 'AbortError'))
          } catch {}
        },
        { once: true }
      )
    },
    cancel() {}
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
  })
}

async function readEvents(response) {
  const text = await response.text()
  const events = []
  for (const block of text.split(/\r?\n\r?\n/)) {
    const data = block
      .split(/\r?\n/)
      .filter((line) => line.startsWith('data:'))
      .map((line) => line.slice(5).trimStart())
      .join('\n')
      .trim()
    if (!data) continue
    if (data === '[DONE]') {
      events.push('[DONE]')
      continue
    }
    events.push(JSON.parse(data))
  }
  return events
}

function timeoutRace(promise, ms, label) {
  return Promise.race([
    promise,
    sleep(ms).then(() => {
      throw new Error(`timed out waiting for ${label}`)
    })
  ])
}

{
  const response = await worker.fetch(chatRequest({ prompt: 'hello' }), {})
  assert.equal(response.status, 503)
  const payload = await response.json()
  assert.equal(payload.error.code, 'no_key')
  const health = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), {})
  assert.equal(health.status, 200)
  const healthPayload = await health.json()
  assert.equal(healthPayload.mode, 'live')
  assert.equal(healthPayload.configured, false)
  assert.equal(healthPayload.vpc, false)
  console.log('PASS missing OPENAI_API_KEY without mock -> 503 no_key and health configured=false')
}

{
  const response = await worker.fetch(chatRequest({ prompt: '你好' }), { AI_MOCK: '1' })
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
    chatRequest(
      { prompt: 'hi' },
      { Origin: 'https://allowed.example', 'Sec-Fetch-Site': 'cross-site' }
    ),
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
  const calls = []
  await withFetch(
    async (url, init) => {
      calls.push({ url: String(url), init })
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'upstream ok' } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const env = liveEnv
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
      assert.deepEqual(
        sent.messages.map((message) => message.role),
        ['system', 'user', 'user']
      )
      assert.equal(sent.messages[2].content, 'body\n\n---\n\nhello')
      assert.ok(!JSON.stringify(payload).includes('unit-key'))

      await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...env,
        OPENAI_BASE_URL: 'https://upstream.example/v1/'
      })
      assert.equal(calls[1].url, 'https://upstream.example/v1/chat/completions')

      await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...env,
        OPENAI_BASE_URL: 'https://upstream.example/v1/chat/completions'
      })
      assert.equal(calls[2].url, 'https://upstream.example/v1/chat/completions')

      await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...env,
        OPENAI_BASE_URL: 'https://openrouter.ai/api/v1',
        OPENAI_MODEL: 'nvidia/nemotron-3.5-lightning:free'
      })
      assert.equal(calls[3].url, 'https://openrouter.ai/api/v1/chat/completions')

      await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...env,
        OPENAI_BASE_URL: 'https://api.cloudflare.com/client/v4/accounts/acc123/ai/v1',
        OPENAI_MODEL: '@cf/zai-org/glm-4.7-flash'
      })
      assert.equal(calls[4].url, 'https://api.cloudflare.com/client/v4/accounts/acc123/ai/v1/chat/completions')

      console.log('PASS OpenAI-compatible forwarding URL, auth header, messages, no key in response')
      console.log('PASS OpenRouter and Cloudflare Workers AI compatible base URLs resolve to /chat/completions')
    }
  )
}

{
  const bindingCalls = []
  let globalCalled = false
  await withFetch(
    async () => {
      globalCalled = true
      throw new Error('global fetch must not be used when AI_UPSTREAM binding is configured')
    },
    async () => {
      const env = {
        ...liveEnv,
        AI_UPSTREAM: {
          async fetch(url, init) {
            bindingCalls.push({ url: String(url), init })
            if (JSON.parse(init.body).stream) {
              return makeSseResponse(async (send) => {
                send(sseBlock({ choices: [{ delta: { content: '私有' } }] }))
                send(sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }) + sseBlock('[DONE]'))
              }, init.signal)
            }
            return new Response(
              JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'vpc ok' } }] }),
              { status: 200, headers: { 'Content-Type': 'application/json' } }
            )
          }
        }
      }
      const health = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), env)
      const healthPayload = await health.json()
      assert.equal(healthPayload.configured, true)
      assert.equal(healthPayload.vpc, true)
      const response = await worker.fetch(chatRequest({ prompt: 'hello' }), env)
      assert.equal(response.status, 200)
      const payload = await response.json()
      assert.equal(payload.text, 'vpc ok')
      assert.equal(payload.mode, 'live')
      const streamed = await worker.fetch(chatRequest({ prompt: 'hello', stream: true }), env)
      const events = await readEvents(streamed)
      assert.equal(events.at(-2).type, 'done')
      assert.equal(events.at(-2).text, '私有')
    }
  )
  assert.equal(globalCalled, false)
  assert.equal(bindingCalls.length, 2)
  for (const call of bindingCalls) {
    assert.equal(call.url, 'https://upstream.example/v1/chat/completions')
    assert.equal(call.init.method, 'POST')
    assert.equal(call.init.headers.Authorization, 'Bearer unit-key')
    assert.ok(call.init.signal)
  }
  assert.equal(JSON.parse(bindingCalls[0].init.body).model, 'unit-model')
  console.log('PASS AI_UPSTREAM binding handles JSON and SSE upstream calls without global fetch')
}

{
  const env = {
    ...liveEnv,
    AI_UPSTREAM: {
      async fetch() {
        throw new Error('vpc tunnel unavailable')
      }
    }
  }
  const response = await worker.fetch(chatRequest({ prompt: 'hi' }), env)
  assert.equal(response.status, 502)
  const payload = await response.json()
  assert.equal(payload.error.code, 'upstream_unreachable')
  assert.ok(!JSON.stringify(payload).includes('vpc tunnel unavailable'))
  console.log('PASS AI_UPSTREAM binding failures map to 502 upstream_unreachable without leaking details')
}

{
  const env = {
    OPENAI_AUTH_MODE: 'none',
    OPENAI_BASE_URL: 'https://keyless.example/v1',
    OPENAI_MODEL: 'keyless-model'
  }
  const health = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), env)
  assert.equal(health.status, 200)
  const healthPayload = await health.json()
  assert.equal(healthPayload.mode, 'live')
  assert.equal(healthPayload.configured, true)
  assert.equal(healthPayload.model, 'keyless-model')

  const calls = []
  await withFetch(
    async (url, init) => {
      calls.push({ url: String(url), init })
      const body = JSON.parse(init.body)
      if (body.stream) {
        return makeSseResponse(async (send) => {
          send(sseBlock({ choices: [{ delta: { content: '无鉴权' } }] }))
          send(sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }) + sseBlock('[DONE]'))
        }, init.signal)
      }
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'keyless ok' } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hello' }), env)
      assert.equal(response.status, 200)
      const payload = await response.json()
      assert.equal(payload.text, 'keyless ok')
      const streamed = await worker.fetch(chatRequest({ prompt: 'hello', stream: true }), env)
      const events = await readEvents(streamed)
      assert.equal(events.at(-2).type, 'done')
      assert.equal(events.at(-2).text, '无鉴权')
      assert.equal(calls.length, 2)
      for (const call of calls) {
        assert.equal(call.url, 'https://keyless.example/v1/chat/completions')
        const keys = Object.keys(call.init.headers).map((key) => key.toLowerCase())
        assert.ok(!keys.includes('authorization'))
        assert.ok(!JSON.stringify(call.init.headers).includes('Bearer'))
      }
    }
  )
  console.log('PASS OPENAI_AUTH_MODE=none calls upstream without key and omits Authorization')
}

{
  const partial = { OPENAI_AUTH_MODE: 'none' }
  const health = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), partial)
  assert.equal((await health.json()).configured, false)
  const missing = await worker.fetch(chatRequest({ prompt: 'hi' }), partial)
  assert.equal(missing.status, 503)
  assert.equal((await missing.json()).error.code, 'no_key')
  const baseOnly = await worker.fetch(chatRequest({ prompt: 'hi' }), {
    ...partial,
    OPENAI_BASE_URL: 'https://keyless.example/v1'
  })
  assert.equal(baseOnly.status, 503)
  const modelOnly = await worker.fetch(chatRequest({ prompt: 'hi' }), {
    ...partial,
    OPENAI_MODEL: 'keyless-model'
  })
  assert.equal(modelOnly.status, 503)

  let seenHeaders = null
  await withFetch(
    async (url, init) => {
      seenHeaders = init.headers
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'ok' } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi' }), {
        OPENAI_AUTH_MODE: 'none',
        OPENAI_BASE_URL: 'https://keyless.example/v1',
        OPENAI_MODEL: 'keyless-model',
        OPENAI_API_KEY: 'unit-key'
      })
      assert.equal(response.status, 200)
    }
  )
  assert.ok(seenHeaders)
  const keys = Object.keys(seenHeaders).map((key) => key.toLowerCase())
  assert.ok(!keys.includes('authorization'))
  assert.ok(!JSON.stringify(seenHeaders).includes('unit-key'))
  console.log('PASS OPENAI_AUTH_MODE=none requires base/model config and ignores key')
}

{
  const calls = []
  await withFetch(
    async (url, init) => {
      calls.push(init)
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'ok' } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...liveEnv,
        OPENAI_AUTH_MODE: 'basic'
      })
      assert.equal(response.status, 200)
      assert.equal(calls[0].headers.Authorization, 'Bearer unit-key')

      const unknownNoKey = await worker.fetch(chatRequest({ prompt: 'hi' }), {
        OPENAI_AUTH_MODE: 'basic',
        OPENAI_BASE_URL: 'https://upstream.example',
        OPENAI_MODEL: 'unit-model'
      })
      assert.equal(unknownNoKey.status, 503)
      assert.equal((await unknownNoKey.json()).error.code, 'no_key')

      const explicitBearer = await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...liveEnv,
        OPENAI_AUTH_MODE: 'bearer'
      })
      assert.equal(explicitBearer.status, 200)
      assert.equal(calls[1].headers.Authorization, 'Bearer unit-key')

      const upperNone = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), {
        OPENAI_AUTH_MODE: ' NONE ',
        OPENAI_BASE_URL: 'https://keyless.example/v1',
        OPENAI_MODEL: 'keyless-model'
      })
      assert.equal((await upperNone.json()).configured, true)
      await worker.fetch(chatRequest({ prompt: 'hi' }), {
        OPENAI_AUTH_MODE: ' NONE ',
        OPENAI_BASE_URL: 'https://keyless.example/v1',
        OPENAI_MODEL: 'keyless-model'
      })
      assert.ok(
        !Object.keys(calls[2].headers).some((key) => key.toLowerCase() === 'authorization')
      )
    }
  )
  console.log('PASS unknown OPENAI_AUTH_MODE falls back to bearer and none is case-insensitive')
}

{
  await withFetch(
    async (url, init) =>
      makeSseResponse(async (send) => {
        send(': OPENROUTER PROCESSING\n\n')
        send(sseBlock({ choices: [{ delta: { role: 'assistant' } }] }))
        send(': OPENROUTER PROCESSING\n\n')
        send(`data: {"choices":[{"delta":{"content":"你"}}]}\n\ndata: {"choices":[{"delta":{"content":"`)
        await sleep(5)
        send('好"}}]}\n\ndata: {"choices":[{"delta":{"content":"！"},"finish_reason":"stop"}]}\n\n')
        send('data: [DONE]\n\n')
      }, init.signal),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      assert.equal(response.status, 200)
      assert.equal(response.headers.get('content-type'), 'text/event-stream; charset=utf-8')
      assert.ok((response.headers.get('cache-control') || '').includes('no-transform'))
      assert.equal(response.headers.get('x-accel-buffering'), 'no')
      const events = await readEvents(response)
      assert.deepEqual(events[0], { type: 'meta', mode: 'live', model: 'unit-model', mock: false })
      assert.deepEqual(
        events.filter((event) => event.type === 'delta').map((event) => event.text),
        ['你', '好', '！']
      )
      assert.equal(events.at(-2).type, 'done')
      assert.equal(events.at(-2).text, '你好！')
      assert.equal(events.at(-1), '[DONE]')
      assert.ok(!events.some((event) => event.type === 'error'))
      console.log('PASS SSE ignores keepalive comments, handles split chunks, emits meta/delta/done/[DONE]')
    }
  )
}

{
  let upstreamController = null
  await withFetch(
    async (url, init) => {
      const stream = new ReadableStream({
        start(controller) {
          upstreamController = controller
          controller.enqueue(
            encoder.encode(sseBlock({ choices: [{ delta: { content: '第一段' } }] }))
          )
        },
        cancel() {}
      })
      init.signal?.addEventListener('abort', () => {
        try {
          upstreamController?.error(new DOMException('Aborted', 'AbortError'))
        } catch {}
      })
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
      })
    },
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const reader = response.body.getReader()
      let collected = ''
      while (!collected.includes('第一段')) {
        const { value, done } = await timeoutRace(reader.read(), 1000, 'first SSE delta')
        assert.equal(done, false)
        collected += decoder.decode(value, { stream: true })
      }
      assert.ok(collected.includes('第一段'))
      upstreamController.enqueue(
        encoder.encode(
          sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }) + sseBlock('[DONE]')
        )
      )
      upstreamController.close()
      while (true) {
        const { value, done } = await timeoutRace(reader.read(), 1000, 'remaining SSE events')
        if (done) break
        collected += decoder.decode(value, { stream: true })
      }
      collected += decoder.decode()
      assert.ok(collected.includes('"type":"done"'))
      assert.ok(collected.includes('data: [DONE]'))
      console.log('PASS SSE forwards delta before upstream finishes (no buffering)')
    }
  )
}

{
  await withFetch(
    async (url, init) =>
      makeSseResponse(async (send) => {
        send(sseBlock({ choices: [{ delta: { content: '部分' } }] }))
        send(sseBlock({ error: { code: 429, message: 'Rate limit exceeded for openrouter-key' } }))
      }, init.signal),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      assert.equal(response.status, 200)
      const events = await readEvents(response)
      assert.deepEqual(
        events.map((event) => event.type),
        ['meta', 'delta', 'error']
      )
      assert.equal(events[2].code, 'upstream_rate_limited')
      assert.ok(!JSON.stringify(events).includes('openrouter-key'))
      assert.ok(!events.some((event) => event.type === 'done'))
      console.log('PASS SSE error object chunk -> normalized error event (upstream_rate_limited)')
    }
  )
}

{
  await withFetch(
    async (url, init) =>
      makeSseResponse(async (send) => {
        send(sseBlock({ choices: [{ delta: { content: 'X' } }] }))
        send(sseBlock({ choices: [{ delta: {}, finish_reason: 'error' }] }))
      }, init.signal),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const events = await readEvents(response)
      assert.equal(events.at(-1).type, 'error')
      assert.equal(events.at(-1).code, 'upstream_error')
      console.log('PASS SSE finish_reason "error" chunk -> normalized error event')
    }
  )
}

{
  await withFetch(
    async (url, init) =>
      makeSseResponse(async (send) => {
        send(sseBlock({ choices: [{ delta: { content: '{"blocks":["partial' } }] }))
        send(sseBlock({ choices: [{ delta: {}, finish_reason: 'length' }] }))
        send(sseBlock('[DONE]'))
      }, init.signal),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const events = await readEvents(response)
      assert.equal(events.at(-1).type, 'error')
      assert.equal(events.at(-1).code, 'upstream_truncated')
      assert.ok(!events.some((event) => event.type === 'done'))
      assert.equal(JSON.stringify(events).includes('partial'), true)
      console.log('PASS SSE finish_reason length -> upstream_truncated error event (no done)')
    }
  )
}

{
  await withFetch(
    async (url, init) =>
      makeSseResponse(async (send) => {
        for (let i = 0; i < 4; i += 1) {
          if (i === 0) send(': OPENROUTER PROCESSING\n\n')
          send(sseBlock({ choices: [{ delta: { content: `${i}` } }] }))
          await sleep(80)
        }
        send(sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }) + sseBlock('[DONE]'))
      }, init.signal),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), {
        ...liveEnv,
        UPSTREAM_TIMEOUT_MS: '250'
      })
      const events = await readEvents(response)
      assert.equal(events.at(-1), '[DONE]')
      assert.equal(events.at(-2).type, 'done')
      assert.equal(events.at(-2).text, '0123')
      console.log('PASS slow stream resets idle timeout and completes')
    }
  )
}

{
  const started = Date.now()
  await withFetch(
    async (url, init) =>
      openSseResponse(
        sseBlock({ choices: [{ delta: { content: '卡住' } }] }),
        init.signal
      ),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), {
        ...liveEnv,
        UPSTREAM_TIMEOUT_MS: '80'
      })
      const events = await readEvents(response)
      assert.equal(events[0].type, 'meta')
      assert.ok(events.some((event) => event.type === 'delta' && event.text === '卡住'))
      assert.equal(events.at(-1).type, 'error')
      assert.equal(events.at(-1).code, 'upstream_timeout')
      assert.ok(Date.now() - started < 2000)
      console.log('PASS stalled stream -> upstream_timeout error event')
    }
  )
}

{
  await withFetch(
    async () =>
      new Response(
        new ReadableStream({
          start(controller) {
            controller.enqueue(
              encoder.encode(sseBlock({ choices: [{ delta: { content: '开头' } }] }))
            )
            setTimeout(() => controller.error(new Error('socket hang up')), 10)
          }
        }),
        { status: 200, headers: { 'Content-Type': 'text/event-stream; charset=utf-8' } }
      ),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const events = await readEvents(response)
      assert.ok(events.some((event) => event.type === 'delta' && event.text === '开头'))
      assert.equal(events.at(-1).type, 'error')
      assert.equal(events.at(-1).code, 'upstream_unreachable')
      console.log('PASS upstream network interruption mid-stream -> upstream_unreachable error event')
    }
  )
}

{
  await withFetch(
    async (url, init) =>
      makeSseResponse(async (send) => {
        send(sseBlock({ choices: [{ delta: { content: '截断' } }] }))
      }, init.signal),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const events = await readEvents(response)
      assert.equal(events.at(-1).type, 'error')
      assert.equal(events.at(-1).code, 'upstream_unreachable')
      console.log('PASS truncated stream without finish_reason/[DONE] -> upstream_unreachable')
    }
  )
}

{
  await withFetch(
    async (url, init) =>
      makeSseResponse(async (send) => {
        send(sseBlock({ choices: [{ delta: { content: '无DONE' } }] }))
        send(sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }))
      }, init.signal),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const events = await readEvents(response)
      assert.equal(events.at(-2).type, 'done')
      assert.equal(events.at(-2).text, '无DONE')
      assert.equal(events.at(-1), '[DONE]')
      console.log('PASS stream ending with finish_reason but no [DONE] still emits done')
    }
  )
}

{
  const realFetch = globalThis.fetch
  let abortObserved = false
  globalThis.fetch = async (url, init) => {
    init.signal?.addEventListener('abort', () => {
      abortObserved = true
    })
    return openSseResponse(
      sseBlock({ choices: [{ delta: { content: '开始' } }] }),
      init.signal
    )
  }
  try {
    const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
    const reader = response.body.getReader()
    let text = ''
    while (!text.includes('开始')) {
      const { value, done } = await timeoutRace(reader.read(), 1000, 'first delta before abort')
      assert.equal(done, false)
      text += decoder.decode(value, { stream: true })
    }
    await reader.cancel()
    await sleep(20)
    assert.equal(abortObserved, true)
    console.log('PASS client abort cancels upstream request')
  } finally {
    globalThis.fetch = realFetch
  }
}

{
  await withFetch(
    (url, init) =>
      new Promise((resolve, reject) => {
        init.signal?.addEventListener('abort', () =>
          reject(new DOMException('Aborted', 'AbortError'))
        )
      }),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...liveEnv,
        UPSTREAM_TIMEOUT_MS: '80'
      })
      assert.equal(response.status, 504)
      const payload = await response.json()
      assert.equal(payload.error.code, 'upstream_timeout')
      console.log('PASS upstream connect timeout -> 504 upstream_timeout')
    }
  )
}

{
  const cases = [
    {
      upstreamStatus: 429,
      upstreamBody: { error: { message: 'secret detail 429', code: 429 } },
      expectedStatus: 503,
      expectedCode: 'upstream_rate_limited'
    },
    {
      upstreamStatus: 500,
      upstreamBody: { error: { message: 'secret detail 500', type: 'server_error' } },
      expectedStatus: 502,
      expectedCode: 'upstream_error'
    },
    {
      upstreamStatus: 401,
      upstreamBody: { error: { message: 'secret detail auth' } },
      expectedStatus: 502,
      expectedCode: 'upstream_auth'
    },
    {
      upstreamStatus: 400,
      upstreamBody: { error: { message: 'secret detail model not found' } },
      expectedStatus: 502,
      expectedCode: 'upstream_error'
    }
  ]
  for (const testCase of cases) {
    await withFetch(
      async () =>
        new Response(JSON.stringify(testCase.upstreamBody), {
          status: testCase.upstreamStatus,
          headers: { 'Content-Type': 'application/json' }
        }),
      async () => {
        const response = await worker.fetch(chatRequest({ prompt: 'hi' }), liveEnv)
        assert.equal(response.status, testCase.expectedStatus)
        const payload = await response.json()
        assert.equal(payload.error.code, testCase.expectedCode)
        assert.ok(!JSON.stringify(payload).includes('secret detail'))
        assert.ok(!JSON.stringify(payload).includes('unit-key'))
      }
    )
  }
  await withFetch(
    async () =>
      new Response(JSON.stringify({ error: { code: 429, message: 'secret detail quota' } }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      }),
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...liveEnv,
        OPENAI_BASE_URL: 'https://openrouter.ai/api/v1'
      })
      assert.equal(response.status, 503)
      const payload = await response.json()
      assert.equal(payload.error.code, 'upstream_rate_limited')
      assert.ok(!JSON.stringify(payload).includes('secret detail'))
    }
  )
  console.log('PASS upstream non-2xx JSON errors (429/500/401/400) and HTTP 200 error body map without leaking details')
}

{
  const env = { AI_MOCK: '1' }
  const health = await worker.fetch(
    new Request(`${ORIGIN}/api/ai/health`, { method: 'GET', headers: { Origin: ORIGIN } }),
    env
  )
  assert.equal(health.status, 200)
  const healthPayload = await health.json()
  assert.equal(healthPayload.ok, true)
  assert.equal(healthPayload.mode, 'mock')

  const badChatMethod = await worker.fetch(
    new Request(`${ORIGIN}/api/ai/chat`, { method: 'GET' }),
    env
  )
  assert.equal(badChatMethod.status, 405)
  assert.equal(badChatMethod.headers.get('allow'), 'POST, OPTIONS')
  assert.equal((await badChatMethod.json()).error.code, 'method_not_allowed')

  const badHealthMethod = await worker.fetch(
    new Request(`${ORIGIN}/api/ai/health`, { method: 'POST' }),
    env
  )
  assert.equal(badHealthMethod.status, 405)
  assert.equal(badHealthMethod.headers.get('allow'), 'GET, OPTIONS')

  const preflight = await worker.fetch(
    new Request(`${ORIGIN}/api/ai/chat`, {
      method: 'OPTIONS',
      headers: { Origin: ORIGIN, 'Sec-Fetch-Site': 'same-origin' }
    }),
    env
  )
  assert.equal(preflight.status, 204)
  assert.equal(preflight.headers.get('access-control-allow-origin'), ORIGIN)
  assert.equal(preflight.headers.get('access-control-allow-methods'), 'GET, POST, OPTIONS')

  const unknown = await worker.fetch(
    new Request(`${ORIGIN}/api/ai/unknown`, { method: 'POST' }),
    env
  )
  assert.equal(unknown.status, 404)
  assert.equal((await unknown.json()).error.code, 'not_found')
  console.log('PASS method constraints, OPTIONS preflight headers, and unknown API routes')
}

{
  const env = { AI_MOCK: '1' }
  const rawRequest = (body, headers = {}) =>
    new Request(`${ORIGIN}/api/ai/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', ...headers },
      body
    })

  for (const raw of ['', 'not json', '[]', 'null', '{}']) {
    const response = await worker.fetch(rawRequest(raw), env)
    assert.equal(response.status, 400, `expected 400 for body ${JSON.stringify(raw)}`)
    assert.equal((await response.json()).error.code, 'bad_request')
  }

  const missingPrompt = await worker.fetch(rawRequest(JSON.stringify({ input: 'x' })), env)
  assert.equal(missingPrompt.status, 400)

  const tooLongInput = await worker.fetch(
    chatRequest({ prompt: 'hi', input: 'a'.repeat(48001) }),
    env
  )
  assert.equal(tooLongInput.status, 413)
  assert.equal((await tooLongInput.json()).error.code, 'payload_too_large')

  const declaredTooLarge = await worker.fetch(
    rawRequest('{}', { 'Content-Length': '600000' }),
    env
  )
  assert.equal(declaredTooLarge.status, 413)
  assert.equal((await declaredTooLarge.json()).error.code, 'payload_too_large')

  const multibyteWithinLimit = await worker.fetch(
    chatRequest({ prompt: 'hi', input: '中'.repeat(40000) }),
    env
  )
  assert.equal(multibyteWithinLimit.status, 200)
  await multibyteWithinLimit.text()

  let chunkCancelled = false
  const chunked = new ReadableStream({
    start(controller) {
      controller.enqueue(encoder.encode('{"prompt":"'))
      controller.enqueue(new Uint8Array(600000).fill(97))
    },
    cancel() {
      chunkCancelled = true
    }
  })
  const chunkedTooLarge = await worker.fetch(
    new Request(`${ORIGIN}/api/ai/chat`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: chunked,
      duplex: 'half'
    }),
    env
  )
  assert.equal(chunkedTooLarge.status, 413)
  assert.equal((await chunkedTooLarge.json()).error.code, 'payload_too_large')
  assert.equal(chunkCancelled, true)
  console.log('PASS empty/invalid JSON, input size, Content-Length, and streamed body limits')
}

{
  const controller = new AbortController()
  const request = new Request(`${ORIGIN}/api/ai/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: 'hi' }),
    signal: controller.signal
  })
  controller.abort()
  let fetchCalled = false
  await withFetch(
    async () => {
      fetchCalled = true
      throw new Error('should not be called')
    },
    async () => {
      const response = await worker.fetch(request, liveEnv)
      assert.equal(response.status, 499)
      assert.equal((await response.json()).error.code, 'aborted')
    }
  )
  assert.equal(fetchCalled, false)

  const racing = new AbortController()
  const racingRequest = new Request(`${ORIGIN}/api/ai/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: 'hi' }),
    signal: racing.signal
  })
  let upstreamStarted = false
  let upstreamAborted = false
  await withFetch(
    (url, init) =>
      new Promise((resolve, reject) => {
        upstreamStarted = true
        init.signal?.addEventListener('abort', () => {
          upstreamAborted = true
          reject(new DOMException('Aborted', 'AbortError'))
        })
      }),
    async () => {
      const pending = worker.fetch(racingRequest, liveEnv)
      while (!upstreamStarted) await sleep(1)
      racing.abort()
      const response = await timeoutRace(pending, 1000, 'worker response after client abort')
      assert.equal(response.status, 499)
      assert.equal((await response.json()).error.code, 'aborted')
    }
  )
  assert.equal(upstreamAborted, true)
  console.log('PASS already-aborted and mid-flight client abort stop upstream work')
}

{
  const started = Date.now()
  let upstreamAborted = false
  await withFetch(
    async (url, init) => {
      let streamController = null
      const stream = new ReadableStream({
        start(controller) {
          streamController = controller
          controller.enqueue(encoder.encode('{'))
        },
        cancel() {}
      })
      init.signal?.addEventListener('abort', () => {
        upstreamAborted = true
        try {
          streamController?.error(new DOMException('Aborted', 'AbortError'))
        } catch {}
      })
      return new Response(stream, {
        status: 500,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      const response = await timeoutRace(
        worker.fetch(chatRequest({ prompt: 'hi' }), {
          ...liveEnv,
          UPSTREAM_TIMEOUT_MS: '80'
        }),
        2000,
        'upstream error body timeout'
      )
      assert.equal(response.status, 502)
      assert.equal((await response.json()).error.code, 'upstream_error')
      assert.ok(Date.now() - started < 1500)
    }
  )
  assert.equal(upstreamAborted, true)
  console.log('PASS stalled upstream error body is bounded by timeout and aborted')
}

{
  let upstreamAborted = false
  await withFetch(
    async (url, init) => {
      init.signal?.addEventListener('abort', () => {
        upstreamAborted = true
      })
      return makeSseResponse(async (send) => {
        send(sseBlock({ choices: [{ delta: { content: '完成' } }] }))
        send(sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }) + sseBlock('[DONE]'))
      }, init.signal)
    },
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const events = await readEvents(response)
      assert.equal(events.at(-2).type, 'done')
      assert.equal(events.at(-1), '[DONE]')
      await sleep(20)
    }
  )
  assert.equal(upstreamAborted, true)
  console.log('PASS SSE completion aborts upstream request for cleanup')
}

{
  const controller = new AbortController()
  const request = new Request(`${ORIGIN}/api/ai/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ prompt: 'hi', stream: true }),
    signal: controller.signal
  })
  let upstreamAborted = false
  await withFetch(
    async (url, init) => {
      init.signal?.addEventListener('abort', () => {
        upstreamAborted = true
      })
      return openSseResponse(
        sseBlock({ choices: [{ delta: { content: '开始' } }] }),
        init.signal
      )
    },
    async () => {
      const response = await worker.fetch(request, liveEnv)
      const reader = response.body.getReader()
      let text = ''
      while (!text.includes('开始')) {
        const { value, done } = await timeoutRace(reader.read(), 1000, 'first delta before request abort')
        assert.equal(done, false)
        text += decoder.decode(value, { stream: true })
      }
      controller.abort()
      await sleep(20)
      assert.equal(upstreamAborted, true)
      while (true) {
        const { done } = await timeoutRace(reader.read(), 1000, 'response stream close after abort')
        if (done) break
      }
    }
  )
  console.log('PASS client abort during SSE aborts upstream and closes response stream')
}

{
  const upstreamBodies = []
  await withFetch(
    async (url, init) => {
      if (init?.body) upstreamBodies.push(JSON.parse(init.body))
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'ok' } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      await worker.fetch(chatRequest({ prompt: 'hi' }), liveEnv)
      await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: 10 }), liveEnv)
      await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: 5000 }), liveEnv)
      await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: 4096 }), liveEnv)
      await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: null }), liveEnv)
      await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: 20000 }), liveEnv)
      await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: 16384 }), liveEnv)
      assert.equal(upstreamBodies[0].max_tokens, 400)
      assert.equal(upstreamBodies[1].max_tokens, 64)
      assert.equal(upstreamBodies[2].max_tokens, 5000)
      assert.equal(upstreamBodies[3].max_tokens, 4096)
      assert.equal(upstreamBodies[4].max_tokens, 400)
      assert.equal(upstreamBodies[5].max_tokens, 16384)
      assert.equal(upstreamBodies[6].max_tokens, 16384)

      const invalidString = await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: '300' }), liveEnv)
      assert.equal(invalidString.status, 400)
      assert.equal((await invalidString.json()).error.code, 'bad_request')
      const invalidInfinity = await worker.fetch(chatRequest({ prompt: 'hi', maxTokens: -5 }), liveEnv)
      assert.equal(invalidInfinity.status, 200)
      assert.equal(upstreamBodies[7].max_tokens, 64)
    }
  )
  console.log('PASS maxTokens defaults to 400, clamps to 64..16384, and rejects non-numeric values')
}

{
  const calls = []
  await withFetch(
    async (url, init) => {
      calls.push(JSON.parse(init.body))
      const content =
        calls.length === 1
          ? '```json\n{"a":1}\n```'
          : calls.length === 2
            ? '{"b":2}'
            : 'not-json'
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const fenced = await worker.fetch(chatRequest({ prompt: 'hi', json: true }), liveEnv)
      assert.equal(fenced.status, 200)
      const fencedPayload = await fenced.json()
      assert.deepEqual(fencedPayload.json, { a: 1 })
      assert.ok(fencedPayload.text.includes('```json'))
      assert.deepEqual(calls[0].response_format, { type: 'json_object' })

      const plain = await worker.fetch(chatRequest({ prompt: 'hi', json: true }), liveEnv)
      const plainPayload = await plain.json()
      assert.deepEqual(plainPayload.json, { b: 2 })
      assert.deepEqual(calls[1].response_format, { type: 'json_object' })

      const broken = await worker.fetch(chatRequest({ prompt: 'hi', json: true }), liveEnv)
      const brokenPayload = await broken.json()
      assert.equal('json' in brokenPayload, false)
      assert.equal(brokenPayload.text, 'not-json')
    }
  )
  console.log('PASS json requests use response_format, parse plain/fenced JSON into json field, omit json when invalid')
}

{
  const calls = []
  await withFetch(
    async (url, init) => {
      calls.push(JSON.parse(init.body))
      const content = JSON.stringify({ answer: calls.length })
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const prompted = await worker.fetch(chatRequest({ prompt: 'hi', json: true }), {
        ...liveEnv,
        OPENAI_JSON_MODE: 'prompt'
      })
      assert.equal(prompted.status, 200)
      assert.deepEqual((await prompted.json()).json, { answer: 1 })
      assert.equal('response_format' in calls[0], false)
      const lastMessage = calls[0].messages[calls[0].messages.length - 1]
      assert.ok(lastMessage.content.endsWith('\n\nReturn only a valid JSON object.'))
      assert.ok(lastMessage.content.startsWith('hi'))

      const off = await worker.fetch(chatRequest({ prompt: 'hi', json: true }), {
        ...liveEnv,
        OPENAI_JSON_MODE: 'off'
      })
      assert.equal(off.status, 200)
      assert.deepEqual((await off.json()).json, { answer: 2 })
      assert.equal('response_format' in calls[1], false)
      assert.equal(calls[1].messages.at(-1).content, 'hi')

      const nonJson = await worker.fetch(chatRequest({ prompt: 'hi' }), {
        ...liveEnv,
        OPENAI_JSON_MODE: 'prompt'
      })
      assert.equal(nonJson.status, 200)
      assert.equal(calls[2].messages.at(-1).content, 'hi')
      assert.equal('response_format' in calls[2], false)
    }
  )
  console.log('PASS OPENAI_JSON_MODE prompt appends JSON instruction without response_format; off leaves request untouched')
}

{
  const baseEnv = {
    OPENAI_API_KEY: 'unit-key',
    OPENAI_BASE_URL: 'https://upstream.example',
    OPENAI_MODEL: 'deepseek-flash',
    AI_ALLOWED_MODELS: ' deepseek-flash, qwen-flash ,qwen-flash,glm-5.3-flash,bad-model '
  }
  const health = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), baseEnv)
  const healthPayload = await health.json()
  assert.equal(healthPayload.model, 'deepseek-flash')
  assert.deepEqual(healthPayload.models, [
    'deepseek-flash',
    'qwen-flash',
    'glm-5.3-flash',
    'bad-model'
  ])

  const defaultOnly = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), {
    ...baseEnv,
    AI_ALLOWED_MODELS: ''
  })
  assert.deepEqual((await defaultOnly.json()).models, ['deepseek-flash'])

  const fallbackModel = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), {
    OPENAI_API_KEY: 'unit-key'
  })
  const fallbackPayload = await fallbackModel.json()
  assert.equal(fallbackPayload.model, 'gpt-4o-mini')
  assert.deepEqual(fallbackPayload.models, ['gpt-4o-mini'])

  const models = []
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      models.push(body.model)
      if (body.stream) {
        return makeSseResponse(async (send) => {
          send(sseBlock({ choices: [{ delta: { content: '选' } }] }))
          send(sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }) + sseBlock('[DONE]'))
        }, init.signal)
      }
      return new Response(
        JSON.stringify({ choices: [{ message: { role: 'assistant', content: 'ok' } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const allowed = await worker.fetch(chatRequest({ prompt: 'hi', model: 'qwen-flash' }), baseEnv)
      assert.equal((await allowed.json()).model, 'qwen-flash')

      const streamed = await worker.fetch(
        chatRequest({ prompt: 'hi', model: 'qwen-flash', stream: true }),
        baseEnv
      )
      const events = await readEvents(streamed)
      assert.equal(events[0].type, 'meta')
      assert.equal(events[0].model, 'qwen-flash')
      assert.equal(events.at(-2).model, 'qwen-flash')

      const denied = await worker.fetch(chatRequest({ prompt: 'hi', model: 'qwen-chat' }), baseEnv)
      assert.equal((await denied.json()).model, 'deepseek-flash')

      const missing = await worker.fetch(chatRequest({ prompt: 'hi' }), baseEnv)
      assert.equal((await missing.json()).model, 'deepseek-flash')

      const wrongType = await worker.fetch(chatRequest({ prompt: 'hi', model: 123 }), baseEnv)
      assert.equal((await wrongType.json()).model, 'deepseek-flash')

      const noList = await worker.fetch(chatRequest({ prompt: 'hi', model: 'qwen-flash' }), {
        ...baseEnv,
        AI_ALLOWED_MODELS: ''
      })
      assert.equal((await noList.json()).model, 'deepseek-flash')
    }
  )
  assert.deepEqual(models, [
    'qwen-flash',
    'qwen-flash',
    'deepseek-flash',
    'deepseek-flash',
    'deepseek-flash',
    'deepseek-flash'
  ])

  const mockHealth = await worker.fetch(new Request(`${ORIGIN}/api/ai/health`), { AI_MOCK: '1' })
  assert.deepEqual((await mockHealth.json()).models, ['mock'])
  console.log('PASS model allowlist, fallback to default, SSE meta model, and health.models')
}

{
  const calls = []
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      calls.push(body)
      if (body.stream) {
        return makeSseResponse(async (send) => {
          send(sseBlock({ error: null, choices: [{ delta: { content: '流' } }] }))
          send(
            sseBlock({
              error: null,
              choices: [{ delta: { content: '式' }, finish_reason: 'stop' }]
            })
          )
          send(sseBlock('[DONE]'))
        }, init.signal)
      }
      return new Response(
        JSON.stringify({ error: null, choices: [{ message: { content: '普通' } }] }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const response = await worker.fetch(chatRequest({ prompt: 'hi' }), liveEnv)
      assert.equal(response.status, 200)
      assert.equal((await response.json()).text, '普通')

      const streamed = await worker.fetch(chatRequest({ prompt: 'hi', stream: true }), liveEnv)
      const events = await readEvents(streamed)
      assert.equal(events.at(-2).type, 'done')
      assert.equal(events.at(-2).text, '流式')
      assert.ok(!events.some((event) => event.type === 'error'))
    }
  )
  assert.equal(calls.length, 2)
  console.log('PASS upstream error:null is ignored for JSON and SSE responses')
}

{
  const controllers = {}
  const upstreamText = { a: '汉字🚀', b: '数学🙂' }
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      const prompt = body.messages.at(-1).content
      const stream = new ReadableStream({
        start(controller) {
          controllers[prompt] = controller
        }
      })
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
      })
    },
    async () => {
      const responses = await Promise.all([
        worker.fetch(chatRequest({ prompt: 'a', stream: true }), liveEnv),
        worker.fetch(chatRequest({ prompt: 'b', stream: true }), liveEnv)
      ])
      assert.ok(controllers.a)
      assert.ok(controllers.b)
      const payloadFor = (text) =>
        encoder.encode(
          sseBlock({ choices: [{ delta: { content: text } }] }) +
            sseBlock({ choices: [{ delta: {}, finish_reason: 'stop' }] }) +
            sseBlock('[DONE]')
        )
      const a = payloadFor(upstreamText.a)
      const b = payloadFor(upstreamText.b)
      const split = (bytes) => bytes.findIndex((byte) => byte >= 0x80) + 1
      const aSplit = split(a)
      const bSplit = split(b)
      controllers.a.enqueue(a.slice(0, aSplit))
      controllers.b.enqueue(b.slice(0, bSplit))
      await sleep(5)
      controllers.a.enqueue(a.slice(aSplit))
      controllers.b.enqueue(b.slice(bSplit))
      controllers.a.close()
      controllers.b.close()

      const eventsA = await readEvents(responses[0])
      const eventsB = await readEvents(responses[1])
      assert.equal(eventsA.at(-2).type, 'done')
      assert.equal(eventsA.at(-2).text, upstreamText.a)
      assert.equal(eventsB.at(-2).type, 'done')
      assert.equal(eventsB.at(-2).text, upstreamText.b)
      assert.ok(!eventsA.some((event) => event.type === 'error'))
      assert.ok(!eventsB.some((event) => event.type === 'error'))
    }
  )
  console.log('PASS concurrent SSE streams use isolated UTF-8 decoders across split chunks')
}

