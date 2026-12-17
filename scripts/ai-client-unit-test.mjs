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
  refreshToc,
  parseJsonLoose,
  sanitizeHtml,
  rewriteBlocks,
  restoreBlocks,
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
  const dirty =
    '<p>Hi<script>alert(1)</script><img src="javascript:alert(1)" onerror="x()"><a href="https://ok.example" title="t">link</a><a href="javascript:bad">bad</a><iframe src="https://evil.example"></iframe><span style="width:10px" onclick="y()">s</span></p>'
  const clean = sanitizeHtml(dirty)
  assert.ok(!clean.includes('<script'))
  assert.ok(!clean.includes('alert(1)'))
  assert.ok(!clean.includes('onerror'))
  assert.ok(!clean.includes('onclick'))
  assert.ok(!clean.includes('javascript:'))
  assert.ok(!clean.includes('<iframe'))
  assert.ok(clean.includes('<a href="https://ok.example" title="t">link</a>'))
  assert.ok(clean.includes('<span style="width:10px">s</span>'))
  assert.equal(sanitizeHtml('<p>safe</p>'), '<p>safe</p>')
  console.log('PASS client sanitizeHtml removes active tags, handlers and javascript/data URLs')
}

{
  const rootHtml = '<p>Hello <code>x</code></p><p>Second</p>'
  const blocks = [
    {
      innerHTML: '<p>Hello <code>x</code></p>',
      textContent: 'Hello x',
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    },
    {
      innerHTML: '<p>Second</p>',
      textContent: 'Second',
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    }
  ]
  const events = []
  const root = {
    innerHTML: rootHtml,
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: (event) => {
      events.push(event)
      return true
    }
  }
  const progress = []
  const calls = []
  await withFetch(
    async (url, init) => {
      calls.push({ url: String(url), init })
      return new Response(
        JSON.stringify({
          text: JSON.stringify({
            blocks: [
              '<p>你好 <code>x</code><script>alert(1)</script></p>',
              '<p onclick="evil()">第二<a href="javascript:alert(1)">ok</a></p>'
            ]
          })
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      await rewriteBlocks(
        root,
        'Translate to Chinese.',
        (done, total) => progress.push([done, total]),
        { endpoint: '/custom/chat', maxTokens: 2048 }
      )
    }
  )
  assert.equal(calls.length, 1)
  assert.equal(calls[0].url, '/custom/chat')
  const sent = JSON.parse(calls[0].init.body)
  assert.equal(sent.json, true)
  assert.equal(sent.stream, true)
  assert.equal(sent.maxTokens, 2048)
  assert.ok(sent.prompt.startsWith('Translate to Chinese.'))
  assert.ok(sent.prompt.includes('same number of items'))
  assert.deepEqual(sent.input, {
    blocks: ['<p>Hello <code>x</code></p>', '<p>Second</p>']
  })
  assert.deepEqual(progress, [[2, 2]])
  assert.equal(root.dataset.original, rootHtml)
  assert.equal(blocks[0].innerHTML, '<p>你好 <code>x</code></p>')
  assert.equal(blocks[1].innerHTML, '<p>第二<a>ok</a></p>')
  assert.equal(blocks[0].innerHTML.includes('script'), false)
  assert.equal(blocks[1].innerHTML.includes('onclick'), false)
  assert.equal(blocks[1].innerHTML.includes('javascript:'), false)
  assert.equal(events.length, 1)
  assert.equal(events[0].type, 'ai:content-updated')
  assert.equal(events[0].bubbles, true)

  restoreBlocks(root)
  assert.equal(root.innerHTML, rootHtml)
  assert.equal(blocks[0].innerHTML, '<p>Hello <code>x</code></p>')
  assert.equal(blocks[1].innerHTML, '<p>Second</p>')
  assert.equal(root.dataset.original, undefined)
  assert.equal(root.dataset.rewritten, undefined)
  assert.equal(events.length, 2)
  assert.equal(events[1].type, 'ai:content-restored')
  assert.equal(events[1].bubbles, true)
  restoreBlocks(root)
  assert.equal(events.length, 2)
  console.log('PASS rewriteBlocks sanitizes model HTML, reports progress, restores blocks in place and emits events')
}

{
  const big = 'x'.repeat(5000)
  const makeRoot = () => {
    const blocks = [0, 1, 2].map((index) => ({
      innerHTML: `<p>${String(index)}${big}</p>`,
      textContent: `${index}${big}`,
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    }))
    return {
      blocks,
      root: {
        innerHTML: blocks.map((block) => block.innerHTML).join(''),
        dataset: {},
        querySelectorAll: () => blocks,
        dispatchEvent: () => true
      }
    }
  }
  const payloads = []
  const progress = []
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      payloads.push(body.input.blocks.length)
      const parsed = { blocks: body.input.blocks.map((html) => html.replace('>', '>译')) }
      return new Response(
        JSON.stringify({ text: JSON.stringify(parsed), json: parsed }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const { root } = makeRoot()
      await rewriteBlocks(root, 'tr', (done, total) => progress.push([done, total]), {
        concurrency: 1
      })
      assert.deepEqual(payloads, [2, 1])
      assert.deepEqual(progress, [
        [2, 3],
        [3, 3]
      ])
    }
  )

  const configuredPayloads = []
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      configuredPayloads.push(body.input.blocks.length)
      const parsed = { blocks: body.input.blocks.map((html) => html.replace('>', '>译')) }
      return new Response(
        JSON.stringify({ text: JSON.stringify(parsed), json: parsed }),
        { status: 200, headers: { 'Content-Type': 'application/json' } }
      )
    },
    async () => {
      const { blocks, root } = makeRoot()
      await rewriteBlocks(root, 'tr', undefined, { batchChars: 6000, concurrency: 1 })
      assert.deepEqual(configuredPayloads, [1, 1, 1])
      assert.ok(blocks.every((block) => block.innerHTML.startsWith('<p>译')))
    }
  )
  console.log('PASS rewriteBlocks batches at configurable translateBatchChars (default 12000) and applies batchChars override')
}

{
  const blocks = Array.from({ length: 121 }, (_, index) => ({
    innerHTML: `<p>b${index}</p>`,
    textContent: `b${index}`,
    closest: () => null,
    matches: () => false,
    querySelector: () => null
  }))
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  }
  const sizes = []
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      const list = body.input.blocks
      sizes.push(list.length)
      const parsed = { blocks: list }
      return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      await rewriteBlocks(root, 'tr', undefined, { concurrency: 1 })
    }
  )
  assert.deepEqual(sizes, [60, 60, 1])
  console.log('PASS rewriteBlocks caps each batch at 60 blocks to keep model output bounded')
}

{
  const makeBlocks = (tag) =>
    [0, 1, 2, 3].map((index) => ({
      innerHTML: `<p>${tag} block ${index} ${'x'.repeat(700)}</p>`,
      textContent: `${tag} block ${index} ${'x'.repeat(700)}`,
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    }))
  const makeRoot = (blocks) => ({
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  })
  const delays = [40, 5, 25, 10]
  const runConcurrent = async (tag, concurrency) => {
    const blocks = makeBlocks(tag)
    const root = makeRoot(blocks)
    let active = 0
    let maxActive = 0
    let calls = 0
    const started = []
    const progress = []
    await withFetch(
      async (url, init) => {
        const body = JSON.parse(init.body)
        const match = new RegExp(`${tag} block (\\d+)`).exec(body.input.blocks[0])
        const id = match ? Number(match[1]) : -1
        calls += 1
        started.push(id)
        active += 1
        maxActive = Math.max(maxActive, active)
        await sleep(delays[id] ?? 5)
        active -= 1
        const parsed = {
          blocks: body.input.blocks.map((html) =>
            html.replace(`${tag} block ${id}`, `译文 ${id}`)
          )
        }
        return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
      },
      async () => {
        await rewriteBlocks(root, 'tr', (done, total) => progress.push([done, total]), {
          batchChars: 1400,
          concurrency
        })
      }
    )
    assert.equal(calls, 4)
    assert.equal(maxActive, Math.min(concurrency, 4))
    assert.deepEqual(started.slice(0, 2), [0, 1])
    assert.equal(progress.length, 4)
    assert.deepEqual(progress.at(-1), [4, 4])
    for (let i = 1; i < progress.length; i += 1) {
      assert.ok(progress[i][0] >= progress[i - 1][0])
      assert.equal(progress[i][1], 4)
    }
    blocks.forEach((block, index) => {
      assert.ok(block.innerHTML.includes(`译文 ${index}`), `block ${index} should keep order`)
    })
  }
  await runConcurrent('alpha', 2)
  await runConcurrent('beta', 3)
  console.log(
    'PASS rewriteBlocks runs batches with limited configurable concurrency, preserves block order and monotonic progress'
  )
}

{
  const blocks = [0, 1, 2, 3].map((index) => ({
    innerHTML: `<p>fail block ${index} ${'x'.repeat(700)}</p>`,
    textContent: `fail block ${index} ${'x'.repeat(700)}`,
    closest: () => null,
    matches: () => false,
    querySelector: () => null
  }))
  let events = 0
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => {
      events += 1
      return true
    }
  }
  let calls = 0
  let aborted = 0
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      const match = /fail block (\d+)/.exec(body.input.blocks[0])
      const id = match ? Number(match[1]) : -1
      calls += 1
      if (id === 0) {
        await sleep(5)
        return new Response(
          JSON.stringify({ error: { code: 'rate_limited', message: 'Too many requests' } }),
          { status: 429, headers: { 'Content-Type': 'application/json' } }
        )
      }
      return await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          const parsed = { blocks: body.input.blocks }
          resolve(
            new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
              status: 200,
              headers: { 'Content-Type': 'application/json' }
            })
          )
        }, 500)
        init.signal?.addEventListener(
          'abort',
          () => {
            clearTimeout(timer)
            aborted += 1
            reject(new DOMException('Aborted', 'AbortError'))
          },
          { once: true }
        )
      })
    },
    async () => {
      await expectAiError(
        () => rewriteBlocks(root, 'tr', undefined, { batchChars: 1400, concurrency: 2 }),
        'rate_limited'
      )
    }
  )
  assert.equal(calls, 2)
  assert.equal(aborted, 1)
  assert.equal(events, 0)
  assert.ok(blocks.every((block, index) => block.innerHTML.includes(`fail block ${index}`)))
  console.log(
    'PASS rewriteBlocks cancels in-flight batches and stops scheduling after a fatal error'
  )
}

{
  const blocks = [0, 1, 2, 3].map((index) => ({
    innerHTML: `<p>abort block ${index} ${'x'.repeat(700)}</p>`,
    textContent: `abort block ${index} ${'x'.repeat(700)}`,
    closest: () => null,
    matches: () => false,
    querySelector: () => null
  }))
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  }
  const controller = new AbortController()
  let calls = 0
  let aborted = 0
  await withFetch(
    async (url, init) => {
      calls += 1
      return await new Promise((resolve, reject) => {
        const timer = setTimeout(() => {
          const parsed = { blocks: [] }
          resolve(
            new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
              status: 200,
              headers: { 'Content-Type': 'application/json' }
            })
          )
        }, 500)
        init.signal?.addEventListener(
          'abort',
          () => {
            clearTimeout(timer)
            aborted += 1
            reject(new DOMException('Aborted', 'AbortError'))
          },
          { once: true }
        )
      })
    },
    async () => {
      const promise = rewriteBlocks(root, 'tr', undefined, {
        batchChars: 1400,
        concurrency: 2,
        signal: controller.signal
      })
      await sleep(5)
      controller.abort()
      await expectAiError(() => promise, 'aborted')
    }
  )
  assert.equal(calls, 2)
  assert.equal(aborted, 2)
  assert.ok(blocks.every((block, index) => block.innerHTML.includes(`abort block ${index}`)))
  console.log('PASS rewriteBlocks aborts all concurrent batches when the caller aborts')
}

{
  const blocks = [0, 1].map((index) => ({
    innerHTML: `<p>retry block ${index} ${'x'.repeat(700)}</p>`,
    textContent: `retry block ${index} ${'x'.repeat(700)}`,
    closest: () => null,
    matches: () => false,
    querySelector: () => null
  }))
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  }
  const attempts = {}
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      const match = /retry block (\d+)/.exec(body.input.blocks[0])
      const id = match ? Number(match[1]) : -1
      attempts[id] = (attempts[id] || 0) + 1
      if (id === 0 && attempts[id] === 1) {
        return new Response(
          JSON.stringify({ error: { code: 'upstream_unreachable', message: 'temporary' } }),
          { status: 502, headers: { 'Content-Type': 'application/json' } }
        )
      }
      const parsed = {
        blocks: body.input.blocks.map((html) =>
          html.replace(`retry block ${id}`, `重试成功 ${id}`)
        )
      }
      return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      await rewriteBlocks(root, 'tr', undefined, { batchChars: 1400, concurrency: 2 })
    }
  )
  assert.deepEqual(attempts, { 0: 2, 1: 1 })
  assert.ok(blocks[0].innerHTML.includes('重试成功 0'))
  assert.ok(blocks[1].innerHTML.includes('重试成功 1'))
  console.log('PASS rewriteBlocks keeps transient retries working inside concurrent batches')
}

{
  const original = globalThis.localStorage
  const store = new Map()
  globalThis.localStorage = {
    get length() {
      return store.size
    },
    key(index) {
      return [...store.keys()][index] ?? null
    },
    getItem(key) {
      return store.get(key) ?? null
    },
    setItem(key, value) {
      store.set(key, String(value))
    },
    removeItem(key) {
      store.delete(key)
    }
  }
  try {
    const blocks = [0, 1, 2, 3].map((index) => ({
      innerHTML: `<p>cache block ${index} ${'x'.repeat(700)}</p>`,
      textContent: `cache block ${index} ${'x'.repeat(700)}`,
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    }))
    const root = {
      innerHTML: blocks.map((block) => block.innerHTML).join(''),
      dataset: {},
      querySelectorAll: () => blocks,
      dispatchEvent: () => true
    }
    let calls = 0
    await withFetch(
      async (url, init) => {
        const body = JSON.parse(init.body)
        const match = /cache block (\d+)/.exec(body.input.blocks[0])
        const id = match ? Number(match[1]) : -1
        calls += 1
        await sleep(id === 0 ? 20 : 5)
        const parsed = {
          blocks: body.input.blocks.map((html) =>
            html.replace(`cache block ${id}`, `缓存译文 ${id}`)
          )
        }
        return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
      },
      async () => {
        await rewriteBlocks(root, 'tr', undefined, { batchChars: 1400, concurrency: 2 })
        assert.equal(calls, 4)
        assert.equal(
          [...store.keys()].filter((key) => key.startsWith('pai:cache:v1:rewrite:')).length,
          4
        )
        restoreBlocks(root)
        await rewriteBlocks(root, 'tr', undefined, { batchChars: 1400, concurrency: 2 })
        assert.equal(calls, 4)
        blocks.forEach((block, index) => {
          assert.ok(block.innerHTML.includes(`缓存译文 ${index}`))
        })
      }
    )
  } finally {
    if (original === undefined) delete globalThis.localStorage
    else globalThis.localStorage = original
  }
  console.log('PASS rewriteBlocks reuses per-batch cache with concurrent batches')
}

{
  const svg = '<svg aria-hidden="true" width="22" height="22"><path d="m12.593 23.258l-.011.002"/></svg>'
  const blocks = [
    {
      innerHTML: `<p class="aside-title">${svg}提示</p>`,
      textContent: '提示',
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    },
    {
      innerHTML: '<p>第二段</p>',
      textContent: '第二段',
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    }
  ]
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  }
  let sentBlocks = null
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      sentBlocks = body.input.blocks
      const parsed = {
        blocks: [
          '<p class="aside-title"><span data-pai-keep="0"></span>Notice</p>',
          '<p>Second paragraph</p>'
        ]
      }
      return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      await rewriteBlocks(root, 'tr')
    }
  )
  assert.equal(sentBlocks[0].includes('<svg'), false)
  assert.ok(sentBlocks[0].includes('<span data-pai-keep="0"></span>'))
  assert.equal(blocks[0].innerHTML, `<p class="aside-title">${svg}Notice</p>`)
  assert.equal(blocks[1].innerHTML, '<p>Second paragraph</p>')
  console.log('PASS rewriteBlocks masks opaque svg/media markup in payloads and restores it after translation')

  const fallbackBlocks = [
    {
      innerHTML: `<p class="aside-title">${svg}提示</p>`,
      textContent: '提示',
      closest: () => null,
      matches: () => false,
      querySelector: () => null
    }
  ]
  const fallbackRoot = {
    innerHTML: fallbackBlocks[0].innerHTML,
    dataset: {},
    querySelectorAll: () => fallbackBlocks,
    dispatchEvent: () => true
  }
  await withFetch(
    async () => {
      const parsed = { blocks: ['<p class="aside-title">Notice</p>'] }
      return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      await rewriteBlocks(fallbackRoot, 'tr')
    }
  )
  assert.equal(fallbackBlocks[0].innerHTML, `<p class="aside-title">${svg}提示</p>`)
  console.log('PASS rewriteBlocks keeps the original block when the model drops a placeholder')
}

{
  const blocks = [0, 1, 2, 3].map((index) => ({
    innerHTML: `<p>block ${index}</p>`,
    textContent: `block ${index}`,
    closest: () => null,
    matches: () => false,
    querySelector: () => null
  }))
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  }
  const sizes = []
  let calls = 0
  const progress = []
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      const list = body.input.blocks
      sizes.push(list.length)
      calls += 1
      if (calls === 1) {
        const parsed = { blocks: ['<p>truncated</p>'] }
        return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        })
      }
      const parsed = { blocks: list.map((html) => html.replace('block', '译文')) }
      return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      await rewriteBlocks(root, 'tr', (done) => progress.push(done))
    }
  )
  assert.deepEqual(sizes, [4, 2, 2])
  assert.deepEqual(progress, [2, 4])
  assert.ok(blocks.every((block) => block.innerHTML.includes('译文')))
  console.log('PASS rewriteBlocks splits a failed batch in half and retries on truncation/bad_json')
}

{
  const blocks = [0, 1].map((index) => ({
    innerHTML: `<p>block ${index}</p>`,
    textContent: `block ${index}`,
    closest: () => null,
    matches: () => false,
    querySelector: () => null
  }))
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  }
  const sizes = []
  let calls = 0
  await withFetch(
    async (url, init) => {
      const body = JSON.parse(init.body)
      const list = body.input.blocks
      sizes.push(list.length)
      calls += 1
      if (calls === 1) {
        return new Response(
          JSON.stringify({ error: { code: 'upstream_unreachable', message: 'temporary' } }),
          { status: 502, headers: { 'Content-Type': 'application/json' } }
        )
      }
      const parsed = { blocks: list.map((html) => html.replace('block', '译文')) }
      return new Response(JSON.stringify({ text: JSON.stringify(parsed), json: parsed }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      })
    },
    async () => {
      await rewriteBlocks(root, 'tr')
    }
  )
  assert.deepEqual(sizes, [2, 2])
  assert.ok(blocks.every((block) => block.innerHTML.includes('译文')))
  console.log('PASS rewriteBlocks retries transient upstream failures before giving up')
}

{
  assert.equal(errorText(new AiError('upstream_truncated')), 'AI 返回内容过长被截断，请重试。')
  console.log('PASS errorText maps upstream_truncated to a user-facing message')
}

{
  const blocks = [0, 1].map((index) => ({
    innerHTML: `<p>block ${index}</p>`,
    textContent: `block ${index}`,
    closest: () => null,
    matches: () => false,
    querySelector: () => null
  }))
  const root = {
    innerHTML: blocks.map((block) => block.innerHTML).join(''),
    dataset: {},
    querySelectorAll: () => blocks,
    dispatchEvent: () => true
  }
  await withFetch(
    async () =>
      new Response(
        JSON.stringify({
          text: '{"blocks":["<p>one</p>","<p>two</p>","<p>three</p>"]}',
          json: { blocks: ['<p>one</p>', '<p>two</p>', '<p>three</p>'] }
        }),
        {
          status: 200,
          headers: { 'Content-Type': 'application/json' }
        }
      ),
    async () => {
      await expectAiError(() => rewriteBlocks(root, 'tr'), 'bad_json')
    }
  )
  assert.equal(blocks[0].innerHTML, '<p>block 0</p>')
  console.log('PASS rewriteBlocks rejects mismatched block counts with bad_json and keeps content unchanged')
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
  const originalDocument = globalThis.document
  const headings = [{ id: 'intro' }, { id: 'next' }]
  const toc = {
    headings: [],
    headingProgress: { intro: 100, stale: 50 },
    updates: 0,
    updatePositionAndStyle() {
      this.updates += 1
    }
  }
  globalThis.document = {
    querySelector: (selector) => (selector === 'toc-heading' ? toc : null),
    querySelectorAll: (selector) => (selector.includes('article h1') ? headings : [])
  }
  try {
    refreshToc()
    assert.deepEqual(toc.headings, headings)
    assert.equal(toc.headings.length, 2)
    assert.equal(toc.updates, 1)
    assert.equal(toc.headingProgress.intro, 100)
    assert.equal('stale' in toc.headingProgress, false)
    globalThis.document.querySelector = () => null
    refreshToc()
  } finally {
    if (originalDocument === undefined) delete globalThis.document
    else globalThis.document = originalDocument
  }
  console.log('PASS refreshToc rebuilds heading cache, clears stale progress and recomputes scroll spy')
}

{
  function makeHeadingBlock() {
    let html = '原标题<a class="anchor" href="#intro">#</a>'
    let anchors = []
    const parse = (value) => {
      const match = value.match(/<a[^>]*class="anchor"[^>]*>.*?<\/a>/)
      return match
        ? [
            {
              outerHTML: match[0],
              remove() {
                html = html.replace(match[0], '')
                anchors = anchors.filter((item) => item !== this)
              }
            }
          ]
        : []
    }
    anchors = parse(html)
    return {
      id: 'intro',
      get innerHTML() {
        return html
      },
      set innerHTML(value) {
        html = String(value)
        anchors = parse(html)
      },
      textContent: '原标题',
      closest: () => null,
      matches: (selector) => selector.includes('h1'),
      querySelector: (selector) => (selector === 'a.anchor' ? anchors[0] ?? null : null),
      querySelectorAll: (selector) => (selector === 'a.anchor' ? [...anchors] : [])
    }
  }
  const heading = makeHeadingBlock()
  const root = {
    innerHTML: heading.innerHTML,
    dataset: {},
    querySelectorAll: () => [heading],
    dispatchEvent: () => true
  }
  const payload = JSON.stringify({
    blocks: ['新标题<a class="anchor" href="#wrong">x</a>']
  })
  await withFetch(
    async () =>
      new Response(JSON.stringify({ text: payload, json: JSON.parse(payload) }), {
        status: 200,
        headers: { 'Content-Type': 'application/json' }
      }),
    async () => {
      await rewriteBlocks(root, 'tr')
    }
  )
  assert.equal(heading.id, 'intro')
  assert.ok(heading.innerHTML.startsWith('新标题'))
  assert.equal(heading.innerHTML.includes('#wrong'), false)
  assert.equal(heading.innerHTML.includes('<a'), false)
  console.log('PASS rewriteBlocks keeps heading id and removes model-injected heading anchors')
}
