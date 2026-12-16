import assert from 'node:assert/strict'
import { register } from 'node:module'

register(new URL('./ts-extension-loader.mjs', import.meta.url))

const { ask, AiError, errorText, cached } = await import('../src/scripts/ai.ts')

const encoder = new TextEncoder()
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))
const block = (event) =>
  `data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`

async function withFetch(handler, fn) {
  const realFetch = globalThis.fetch
  globalThis.fetch = handler
  try {
    return await fn()
  } finally {
    globalThis.fetch = realFetch
  }
}

function sseResponse(chunks, { signal } = {}) {
  const stream = new ReadableStream({
    async start(controller) {
      const abort = () => {
        try {
          controller.error(new DOMException('Aborted', 'AbortError'))
        } catch {}
      }
      signal?.addEventListener('abort', abort, { once: true })
      try {
        for (const chunk of chunks) {
          if (chunk && typeof chunk === 'object' && chunk.delay) await sleep(chunk.delay)
          if (signal?.aborted) return
          controller.enqueue(encoder.encode(typeof chunk === 'string' ? chunk : chunk.text))
        }
        if (!signal?.aborted) controller.close()
      } catch (error) {
        try {
          controller.error(error)
        } catch {}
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
      signal?.addEventListener('abort', () => {
        try {
          controller.error(new DOMException('Aborted', 'AbortError'))
        } catch {}
      })
    },
    cancel() {}
  })
  return new Response(stream, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
  })
}

async function expectAiError(fn, code) {
  try {
    await fn()
  } catch (error) {
    assert.ok(error instanceof AiError, `expected AiError, got ${String(error)}`)
    assert.equal(error.code, code)
    return error
  }
  assert.fail(`expected AiError(${code}) but call succeeded`)
}

{
  const deltas = []
  let meta = null
  await withFetch(
    async () =>
      sseResponse([
        ': OPENROUTER PROCESSING\n\n',
        block({ type: 'meta', mode: 'live', model: 'openrouter/free', mock: false }),
        ': OPENROUTER PROCESSING\n\n',
        `data: {"type":"delta","text":"你"}\n\ndata: {"type":"delta","text":"`,
        '好"}\n\n',
        block({ type: 'done', text: '你好', mode: 'live', model: 'openrouter/free', mock: false }),
        'data: [DONE]\n\n'
      ]),
    async () => {
      const result = await ask('hi', 'article', {
        stream: (delta) => deltas.push(delta),
        onMeta: (value) => {
          meta = value
        }
      })
      assert.equal(result, '你好')
    }
  )
  assert.deepEqual(deltas, ['你', '好'])
  assert.deepEqual(meta, { mode: 'live', model: 'openrouter/free', mock: false })
  console.log('PASS client SSE parser ignores keepalive comments, handles split chunks, collects deltas')
}

{
  const partial = []
  await withFetch(
    async () =>
      sseResponse([
        block({ type: 'meta', mode: 'live', model: 'm', mock: false }),
        block({ type: 'delta', text: '部分' }),
        block({ type: 'error', code: 'upstream_rate_limited', message: 'Upstream AI rate limit reached' })
      ]),
    async () => {
      const error = await expectAiError(
        () => ask('hi', null, { stream: (delta) => partial.push(delta) }),
        'upstream_rate_limited'
      )
      assert.ok(errorText(error).includes('繁忙'))
    }
  )
  assert.deepEqual(partial, ['部分'])
  console.log('PASS client surfaces SSE error event with mapped Chinese message')
}

{
  const partial = []
  await withFetch(
    async () =>
      sseResponse([
        block({ type: 'meta', mode: 'live', model: 'm', mock: false }),
        block({ type: 'delta', text: '截断内容' })
      ]),
    async () => {
      const error = await expectAiError(
        () => ask('hi', null, { stream: (delta) => partial.push(delta) }),
        'stream_interrupted'
      )
      assert.ok(errorText(error).includes('中断'))
    }
  )
  assert.deepEqual(partial, ['截断内容'])
  console.log('PASS client detects missing done/[DONE] terminal marker -> stream_interrupted')
}

{
  await withFetch(
    async () =>
      new Response(JSON.stringify({ error: { code: 'rate_limited', message: 'Too many requests' } }), {
        status: 429,
        headers: { 'Content-Type': 'application/json' }
      }),
    async () => {
      await expectAiError(() => ask('hi'), 'rate_limited')
    }
  )
  console.log('PASS client maps non-2xx JSON error body -> AiError code')
}

{
  await withFetch(
    async () => new Response('<html>bad gateway</html>', { status: 502 }),
    async () => {
      await expectAiError(() => ask('hi'), 'upstream_error')
      await expectAiError(() => ask('hi', null, { stream: () => {} }), 'upstream_error')
    }
  )
  console.log('PASS client maps non-JSON 502 -> upstream_error')
}

{
  await withFetch(
    async () => {
      throw new TypeError('fetch failed')
    },
    async () => {
      await expectAiError(() => ask('hi'), 'network')
    }
  )
  console.log('PASS client maps fetch rejection -> network')
}

{
  let fetchCalled = false
  await withFetch(
    async () => {
      fetchCalled = true
      return sseResponse([])
    },
    async () => {
      const controller = new AbortController()
      controller.abort()
      await expectAiError(() => ask('hi', null, { signal: controller.signal }), 'aborted')
    }
  )
  assert.equal(fetchCalled, false)
  console.log('PASS client respects already-aborted signal before fetch')
}

{
  const controller = new AbortController()
  const partial = []
  await withFetch(
    async (url, init) =>
      openSseResponse(
        block({ type: 'meta', mode: 'live', model: 'm', mock: false }) +
          block({ type: 'delta', text: '已输出' }),
        init.signal
      ),
    async () => {
      const promise = ask('hi', null, {
        signal: controller.signal,
        stream: (delta) => {
          partial.push(delta)
          controller.abort()
        }
      })
      await expectAiError(() => promise, 'aborted')
    }
  )
  assert.deepEqual(partial, ['已输出'])
  console.log('PASS client abort mid-stream -> aborted while preserving partial output')
}

{
  const streamed = []
  await withFetch(
    async () =>
      new Response(JSON.stringify({ text: 'fallback', mode: 'live', model: 'm' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      }),
    async () => {
      const result = await ask('hi', null, { stream: (delta) => streamed.push(delta) })
      assert.equal(result, 'fallback')
    }
  )
  assert.deepEqual(streamed, ['fallback'])
  console.log('PASS client handles JSON fallback for streaming requests')
}

{
  const partial = []
  let cancelled = false
  const stream = new ReadableStream({
    start(controller) {
      controller.enqueue(
        encoder.encode(
          block({ type: 'meta', mode: 'live', model: 'm', mock: false }) +
            block({ type: 'delta', text: '部分' }) +
            block({ type: 'error', code: 'upstream_error', message: 'Upstream failed' })
        )
      )
    },
    cancel() {
      cancelled = true
    }
  })
  await withFetch(
    async () =>
      new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'text/event-stream; charset=utf-8' }
      }),
    async () => {
      await expectAiError(
        () => ask('hi', null, { stream: (delta) => partial.push(delta) }),
        'upstream_error'
      )
    }
  )
  assert.deepEqual(partial, ['部分'])
  assert.equal(cancelled, true)
  console.log('PASS client cancels response reader after SSE error event')
}

{
  const controller = new AbortController()
  let streamController = null
  await withFetch(
    async (url, init) => {
      const stream = new ReadableStream({
        start(controller) {
          streamController = controller
        },
        cancel() {}
      })
      init.signal?.addEventListener(
        'abort',
        () => {
          try {
            streamController?.error(new DOMException('Aborted', 'AbortError'))
          } catch {}
        },
        { once: true }
      )
      return new Response(stream, {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      const promise = ask('hi', null, { signal: controller.signal })
      await sleep(5)
      controller.abort()
      await expectAiError(() => promise, 'aborted')
    }
  )
  console.log('PASS client maps abort during JSON response body read -> aborted')
}

{
  const original = globalThis.sessionStorage
  try {
    const store = new Map()
    let getThrows = false
    let setThrows = false
    globalThis.sessionStorage = {
      getItem(key) {
        if (getThrows) throw new Error('storage denied')
        return store.get(key) ?? null
      },
      setItem(key, value) {
        if (setThrows) throw new Error('QuotaExceededError')
        store.set(key, value)
      }
    }
    store.set('ai:bad', '{not valid json')
    let calls = 0
    const recovered = await cached('bad', async () => {
      calls += 1
      return { value: 1 }
    })
    assert.deepEqual(recovered, { value: 1 })
    assert.equal(calls, 1)
    assert.equal(store.get('ai:bad'), JSON.stringify({ value: 1 }))

    const hit = await cached('bad', async () => {
      calls += 1
      return { value: 2 }
    })
    assert.deepEqual(hit, { value: 1 })
    assert.equal(calls, 1)

    getThrows = true
    const unreadable = await cached('missing', async () => ({ value: 3 }))
    assert.deepEqual(unreadable, { value: 3 })
    getThrows = false

    setThrows = true
    const quota = await cached('quota', async () => ({ value: 4 }))
    assert.deepEqual(quota, { value: 4 })
    assert.equal(store.has('ai:quota'), false)
    console.log('PASS cached handles malformed JSON, storage read errors, and quota write failures')
  } finally {
    if (original === undefined) delete globalThis.sessionStorage
    else globalThis.sessionStorage = original
  }
}
