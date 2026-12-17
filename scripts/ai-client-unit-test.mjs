import assert from 'node:assert/strict'
import { register } from 'node:module'

register(new URL('./ts-extension-loader.mjs', import.meta.url))

const {
  ask,
  AiError,
  errorText,
  cached,
  cacheKey,
  getSelectedModel,
  setSelectedModel,
  getEffectiveModel,
  bindModelSelect,
  parseJsonLoose,
  hashText
} = await import('../src/scripts/ai.ts')
const { defaultAiConfig } = await import('../src/ai.config.ts')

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
        () => ask('hi', null, { stream: (delta) => partial.push(delta), retries: 0 }),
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
        () => ask('hi', null, { stream: (delta) => partial.push(delta), retries: 0 }),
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
      await expectAiError(() => ask('hi', null, { retries: 0 }), 'rate_limited')
    }
  )
  console.log('PASS client maps non-2xx JSON error body -> AiError code')
}

{
  await withFetch(
    async () => new Response('<html>bad gateway</html>', { status: 502 }),
    async () => {
      await expectAiError(() => ask('hi', null, { retries: 0 }), 'upstream_error')
      await expectAiError(() => ask('hi', null, { stream: () => {}, retries: 0 }), 'upstream_error')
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
      await expectAiError(() => ask('hi', null, { retries: 0 }), 'network')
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
        () => ask('hi', null, { stream: (delta) => partial.push(delta), retries: 0 }),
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
  const original = globalThis.localStorage
  const prefix = 'pai:cache:v1:'
  try {
    const store = new Map()
    let getThrows = false
    let setThrows = false
    globalThis.localStorage = {
      get length() {
        return store.size
      },
      key(index) {
        return [...store.keys()][index] ?? null
      },
      getItem(key) {
        if (getThrows) throw new Error('storage denied')
        return store.get(key) ?? null
      },
      setItem(key, value) {
        if (setThrows) throw new Error('QuotaExceededError')
        store.set(key, String(value))
      },
      removeItem(key) {
        store.delete(key)
      }
    }

    store.set(prefix + 'bad', '{not valid json')
    let calls = 0
    const recovered = await cached('bad', async () => {
      calls += 1
      return { value: 1 }
    })
    assert.deepEqual(recovered, { value: 1 })
    assert.equal(calls, 1)
    const savedEntry = JSON.parse(store.get(prefix + 'bad'))
    assert.deepEqual(savedEntry.v, { value: 1 })
    assert.equal(typeof savedEntry.t, 'number')
    assert.ok(savedEntry.e > savedEntry.t)

    const hit = await cached('bad', async () => {
      calls += 1
      return { value: 2 }
    })
    assert.deepEqual(hit, { value: 1 })
    assert.equal(calls, 1)

    store.set(prefix + 'expired', JSON.stringify({ t: 1, e: 2, v: { old: true } }))
    const refreshed = await cached('expired', async () => ({ fresh: true }))
    assert.deepEqual(refreshed, { fresh: true })
    assert.equal(JSON.parse(store.get(prefix + 'expired')).v.fresh, true)

    store.set(prefix + 'ttl', JSON.stringify({ t: Date.now(), e: Date.now() - 1, v: 'old' }))
    const ttlValue = await cached('ttl', async () => 'new', { ttlMs: 5000 })
    assert.equal(ttlValue, 'new')
    assert.ok(JSON.parse(store.get(prefix + 'ttl')).e > Date.now())

    const skipped = await cached(
      'skip',
      async () => [],
      { shouldCache: (value) => value.length > 0 }
    )
    assert.deepEqual(skipped, [])
    assert.equal(store.has(prefix + 'skip'), false)

    await cached('nullish', async () => null)
    assert.equal(store.has(prefix + 'nullish'), false)

    await expectAiError(
      () =>
        cached('err', async () => {
          throw new AiError('bad_json')
        }),
      'bad_json'
    )
    assert.equal(store.has(prefix + 'err'), false)
    assert.equal(await cached('err', async () => 'ok'), 'ok')

    getThrows = true
    const unreadable = await cached('missing', async () => ({ value: 3 }))
    assert.deepEqual(unreadable, { value: 3 })
    getThrows = false

    setThrows = true
    const quota = await cached('quota', async () => ({ value: 4 }))
    assert.deepEqual(quota, { value: 4 })
    assert.equal(store.has(prefix + 'quota'), false)
    setThrows = false

    store.clear()
    for (let i = 0; i < 85; i += 1) {
      store.set(prefix + 'old' + i, JSON.stringify({ t: i, e: Date.now() + 60000, v: i }))
    }
    await cached('new', async () => 'fresh')
    let count = 0
    for (const key of store.keys()) if (key.startsWith(prefix)) count += 1
    assert.ok(count <= 80, `expected at most 80 cached entries, got ${count}`)
    assert.equal(store.has(prefix + 'old0'), false)
    assert.ok(store.has(prefix + 'new'))
    console.log(
      'PASS cached uses localStorage envelope, handles malformed/expired/ttl/shouldCache/errors/quota and prunes entries'
    )
  } finally {
    if (original === undefined) delete globalThis.localStorage
    else globalThis.localStorage = original
  }
}

{
  const same = cacheKey('tldr', 2, { maxTokens: 600 }, 'same text')
  assert.equal(same, cacheKey('tldr', 2, { maxTokens: 600 }, 'same text'))
  assert.equal(
    same,
    cacheKey('tldr', 2, { maxTokens: 600 }, 'same text', defaultAiConfig.defaultModel)
  )
  assert.notEqual(same, cacheKey('tldr', 3, { maxTokens: 600 }, 'same text'))
  assert.notEqual(same, cacheKey('tldr', 2, { maxTokens: 601 }, 'same text'))
  assert.notEqual(same, cacheKey('tldr', 2, { maxTokens: 600 }, 'same text!'))
  assert.notEqual(same, cacheKey('quiz', 2, { maxTokens: 600 }, 'same text'))
  assert.notEqual(same, cacheKey('tldr', 2, { maxTokens: 600 }, ['same', 'text']))
  const modelA = cacheKey('tldr', 2, { maxTokens: 600 }, 'same text', 'qwen-flash')
  const modelB = cacheKey('tldr', 2, { maxTokens: 600 }, 'same text', 'deepseek-flash')
  assert.notEqual(modelA, modelB)
  assert.ok(modelA.startsWith('tldr:v2:qwen-flash:'))
  assert.ok(!modelA.includes('same text'))
  console.log('PASS cacheKey isolates task/version/model/options/content without embedding content')
}

{
  const original = globalThis.localStorage
  const store = new Map()
  globalThis.localStorage = {
    getItem: (key) => store.get(key) ?? null,
    setItem: (key, value) => store.set(key, String(value)),
    removeItem: (key) => store.delete(key)
  }
  const previousModels = defaultAiConfig.models
  const previousDefault = defaultAiConfig.defaultModel
  try {
    defaultAiConfig.models = [
      { id: 'deepseek-flash', label: 'DeepSeek Flash' },
      { id: 'qwen-flash', label: 'Qwen Flash' }
    ]
    defaultAiConfig.defaultModel = 'deepseek-flash'
    assert.equal(getSelectedModel(), '')
    assert.equal(getEffectiveModel(), 'deepseek-flash')
    const defaultKey = cacheKey('tldr', 2, {}, 'text')
    assert.ok(defaultKey.startsWith('tldr:v2:deepseek-flash:'))

    store.set('ai:model', 'qwen-flash')
    assert.equal(getSelectedModel(), 'qwen-flash')
    assert.equal(getEffectiveModel(), 'qwen-flash')
    assert.equal(getEffectiveModel('deepseek-flash'), 'deepseek-flash')
    const selectedKey = cacheKey('tldr', 2, {}, 'text')
    assert.ok(selectedKey.startsWith('tldr:v2:qwen-flash:'))
    assert.notEqual(defaultKey, selectedKey)

    store.set('ai:model', 'not-allowed')
    assert.equal(getSelectedModel(), '')
    assert.equal(getEffectiveModel(), 'deepseek-flash')

    setSelectedModel('qwen-flash')
    assert.equal(store.get('ai:model'), 'qwen-flash')
    assert.equal(getEffectiveModel(), 'qwen-flash')
    assert.equal(cacheKey('tldr', 2, {}, 'text'), selectedKey)

    setSelectedModel('')
    assert.equal(store.has('ai:model'), false)
    assert.equal(getEffectiveModel(), 'deepseek-flash')

    const sentModels = []
    await withFetch(
      async (url, init) => {
        sentModels.push(JSON.parse(init.body).model)
        return new Response(JSON.stringify({ text: 'ok', mode: 'live', model: 'default' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
      },
      async () => {
        await ask('hi')
        setSelectedModel('qwen-flash')
        await ask('hi')
        await ask('hi', null, { model: 'deepseek-flash' })
      }
    )
    assert.deepEqual(sentModels, ['deepseek-flash', 'qwen-flash', 'deepseek-flash'])

    defaultAiConfig.models = [
      { id: 'deepseek-flash', label: 'DeepSeek Flash' },
      { id: 'qwen-flash', label: 'Qwen Flash' },
      { id: 'glm-5.3-flash', label: 'GLM 5.3 Flash' }
    ]
    const windowListeners = new Map()
    const dispatched = []
    const previousWindow = globalThis.window
    const mockWindow = {
      addEventListener(type, listener) {
        if (!windowListeners.has(type)) windowListeners.set(type, new Set())
        windowListeners.get(type).add(listener)
      },
      removeEventListener(type, listener) {
        windowListeners.get(type)?.delete(listener)
      },
      dispatchEvent(event) {
        dispatched.push(event)
        for (const listener of [...(windowListeners.get(event.type) || [])]) listener(event)
        return true
      }
    }
    const makeSelect = () => {
      const listeners = new Map()
      return {
        value: '',
        options: [{ value: '' }, { value: 'qwen-flash' }, { value: 'glm-5.3-flash' }],
        addEventListener(type, listener) {
          if (!listeners.has(type)) listeners.set(type, new Set())
          listeners.get(type).add(listener)
        },
        removeEventListener(type, listener) {
          listeners.get(type)?.delete(listener)
        }
      }
    }
    const fireStorage = (key) => {
      for (const listener of [...(windowListeners.get('storage') || [])]) listener({ key })
    }
    globalThis.window = mockWindow
    try {
      store.clear()
      store.set('ai:model', 'qwen-flash')
      const selectA = makeSelect()
      const selectB = makeSelect()
      const unbindA = bindModelSelect(selectA)
      const unbindB = bindModelSelect(selectB)
      assert.equal(selectA.value, 'qwen-flash')
      assert.equal(selectB.value, 'qwen-flash')
      assert.equal(windowListeners.get('storage').size, 1)
      let writes = 0
      const origSet = globalThis.localStorage.setItem
      const origRemove = globalThis.localStorage.removeItem
      globalThis.localStorage.setItem = (...args) => {
        writes += 1
        return origSet(...args)
      }
      globalThis.localStorage.removeItem = (...args) => {
        writes += 1
        return origRemove(...args)
      }
      dispatched.length = 0
      store.set('ai:model', 'glm-5.3-flash')
      fireStorage('ai:model')
      assert.equal(selectA.value, 'glm-5.3-flash')
      assert.equal(selectB.value, 'glm-5.3-flash')
      assert.equal(dispatched.length, 1)
      assert.equal(dispatched[0].type, 'ai:model-changed')
      assert.equal(dispatched[0].detail.model, 'glm-5.3-flash')
      assert.equal(writes, 0)

      store.set('ai:model', 'not-allowed')
      fireStorage('ai:model')
      assert.equal(selectA.value, '')
      assert.equal(selectB.value, '')
      assert.equal(dispatched[dispatched.length - 1].detail.model, '')
      assert.equal(writes, 0)

      store.delete('ai:model')
      fireStorage('ai:model')
      assert.equal(selectA.value, '')
      assert.equal(selectB.value, '')
      assert.equal(dispatched[dispatched.length - 1].detail.model, '')
      assert.equal(writes, 0)

      store.set('ai:model', 'qwen-flash')
      fireStorage('ai:model')
      assert.equal(selectA.value, 'qwen-flash')
      assert.equal(selectB.value, 'qwen-flash')
      const beforeUnrelated = dispatched.length
      fireStorage('unrelated-key')
      assert.equal(dispatched.length, beforeUnrelated)
      assert.equal(selectA.value, 'qwen-flash')
      assert.equal(selectB.value, 'qwen-flash')

      store.delete('ai:model')
      windowListeners.get('storage').forEach((listener) => listener({ key: null }))
      assert.equal(selectA.value, '')
      assert.equal(selectB.value, '')
      assert.equal(dispatched[dispatched.length - 1].detail.model, '')
      assert.equal(writes, 0)
      globalThis.localStorage.setItem = origSet
      globalThis.localStorage.removeItem = origRemove
      unbindA()
      unbindB()
    } finally {
      if (previousWindow === undefined) delete globalThis.window
      else globalThis.window = previousWindow
    }
  } finally {
    defaultAiConfig.models = previousModels
    defaultAiConfig.defaultModel = previousDefault
    if (original === undefined) delete globalThis.localStorage
    else globalThis.localStorage = original
  }
  console.log('PASS model selection stores in localStorage, falls back to default, and ask sends effective model')
}

{
  assert.deepEqual(parseJsonLoose('{"a":1}'), { a: 1 })
  assert.deepEqual(parseJsonLoose('```json\n{"a":[1,2]}\n```'), { a: [1, 2] })
  assert.deepEqual(parseJsonLoose('```\n{"b":true}\n```'), { b: true })
  assert.throws(() => parseJsonLoose('not json'))
  console.log('PASS client parseJsonLoose handles plain and fenced JSON')
}

{
  let capturedBody = null
  await withFetch(
    async (url, init) => {
      capturedBody = JSON.parse(init.body)
      return new Response(JSON.stringify({ text: '```json\n{"blocks":["a","b"]}\n```' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      const result = await ask('prompt', { blocks: ['a', 'b'] }, { json: true })
      assert.deepEqual(result, { blocks: ['a', 'b'] })
    }
  )
  assert.equal(capturedBody.stream, true)
  const deltas = []
  await withFetch(
    async () =>
      sseResponse([
        block({ type: 'meta', mode: 'live', model: 'm', mock: false }),
        block({ type: 'delta', text: '```json\n{"a":2}\n```' }),
        block({ type: 'done', text: '```json\n{"a":2}\n```', mode: 'live', model: 'm', mock: false }),
        'data: [DONE]\n\n'
      ]),
    async () => {
      const result = await ask('prompt', null, {
        json: true,
        stream: (delta) => deltas.push(delta)
      })
      assert.deepEqual(result, { a: 2 })
    }
  )
  assert.deepEqual(deltas, ['```json\n{"a":2}\n```'])
  await withFetch(
    async () =>
      sseResponse([
        block({ type: 'meta', mode: 'live', model: 'm', mock: false }),
        block({ type: 'delta', text: '{"a":3}' }),
        block({ type: 'done', text: '{"a":3}', mode: 'live', model: 'm', mock: false }),
        'data: [DONE]\n\n'
      ]),
    async () => {
      const result = await ask('prompt', null, { json: true })
      assert.deepEqual(result, { a: 3 })
    }
  )
  console.log('PASS client ask json parses fenced JSON from JSON fallback and SSE done text')
}

{
  assert.equal(errorText(new AiError('upstream_truncated')), 'AI 返回内容过长被截断，请重试。')
  console.log('PASS errorText maps upstream_truncated to a user-facing message')
}

{
  const first = hashText('hello world')
  const second = hashText('hello world')
  const other = hashText('hello worlds')
  assert.equal(first, second)
  assert.notEqual(first, other)
  assert.ok(/^[a-z0-9]+$/.test(first))
  console.log('PASS client hashText is deterministic and content-sensitive')
}

{
  let calls = 0
  const infos = []
  await withFetch(
    async () => {
      calls += 1
      if (calls === 1) throw new TypeError('fetch failed')
      if (calls === 2)
        return new Response(
          JSON.stringify({ error: { code: 'upstream_unreachable', message: 'temporary' } }),
          { status: 502, headers: { 'Content-Type': 'application/json' } }
        )
      return new Response(JSON.stringify({ text: 'ok', mode: 'live', model: 'm' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      const result = await ask('hi', null, {
        retryDelayMs: 5,
        onRetry: (info) => infos.push({ ...info, code: info.error?.code })
      })
      assert.equal(result, 'ok')
    }
  )
  assert.equal(calls, 3)
  assert.equal(infos.length, 2)
  assert.equal(infos[0].attempt, 2)
  assert.equal(infos[0].maxAttempts, 3)
  assert.equal(infos[0].delayMs, 5)
  assert.equal(infos[0].code, 'network')
  assert.equal(infos[1].attempt, 3)
  assert.equal(infos[1].maxAttempts, 3)
  assert.equal(infos[1].delayMs, 10)
  assert.equal(infos[1].code, 'upstream_unreachable')
  console.log('PASS client ask retries transient errors with exponential backoff and reports attempts')
}

{
  let calls = 0
  const attempts = []
  await withFetch(
    async () => {
      calls += 1
      return new Response(
        JSON.stringify({ error: { code: 'upstream_unreachable', message: 'down' } }),
        { status: 502, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const error = await expectAiError(
        () =>
          ask('hi', null, {
            retryDelayMs: 1,
            onRetry: (info) => attempts.push(info.attempt)
          }),
        'upstream_unreachable'
      )
      assert.ok(errorText(error).includes('上游'))
    }
  )
  assert.equal(calls, 3)
  assert.deepEqual(attempts, [2, 3])
  console.log('PASS client ask stops after exhausting retries and preserves the last error')
}

{
  const cases = [
    { status: 400, body: { error: { code: 'bad_request' } }, code: 'bad_request' },
    { status: 413, body: { error: { code: 'payload_too_large' } }, code: 'payload_too_large' },
    { status: 429, body: { error: { code: 'rate_limited' } }, code: 'rate_limited' },
    { status: 502, body: { error: { code: 'upstream_auth' } }, code: 'upstream_auth' },
    { status: 502, body: { error: { code: 'quota_exceeded' } }, code: 'quota_exceeded' }
  ]
  for (const item of cases) {
    let calls = 0
    const retries = []
    await withFetch(
      async () => {
        calls += 1
        return new Response(JSON.stringify(item.body), {
          status: item.status,
          headers: { 'Content-Type': 'application/json' }
        })
      },
      async () => {
        await expectAiError(
          () =>
            ask('hi', null, {
              retryDelayMs: 1,
              onRetry: (info) => retries.push(info)
            }),
          item.code
        )
      }
    )
    assert.equal(calls, 1, `${item.code} must not be retried`)
    assert.equal(retries.length, 0)
  }
  console.log('PASS client ask does not retry 4xx, rate limits, auth or quota errors')
}

{
  let calls = 0
  await withFetch(
    async () => {
      calls += 1
      if (calls === 1) {
        return new Response(JSON.stringify({ text: 'not-json' }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
      }
      if (calls === 2) {
        return new Response('{}', {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
      }
      return new Response(JSON.stringify({ text: '{"ok":true}' }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      const result = await ask('hi', null, { json: true, retryDelayMs: 1 })
      assert.deepEqual(result, { ok: true })
    }
  )
  assert.equal(calls, 3)
  console.log('PASS client ask retries bad_json and empty_response parsing failures')
}

{
  const controller = new AbortController()
  let calls = 0
  let retrySeen = 0
  const started = Date.now()
  await withFetch(
    async () => {
      calls += 1
      throw new TypeError('fetch failed')
    },
    async () => {
      await expectAiError(
        () =>
          ask('hi', null, {
            retryDelayMs: 60000,
            signal: controller.signal,
            onRetry: () => {
              retrySeen += 1
              controller.abort()
            }
          }),
        'aborted'
      )
    }
  )
  assert.equal(calls, 1)
  assert.equal(retrySeen, 1)
  assert.ok(Date.now() - started < 1000, 'abort should interrupt the retry delay immediately')
  console.log('PASS client abort interrupts retry backoff without another request')
}
