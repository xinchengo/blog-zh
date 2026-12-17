import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises'
import { existsSync, readdirSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { spawn } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import {
  cacheDir,
  getScriptConfig,
  hasField,
  parseArgs,
  parseJsonLoose,
  splitFrontmatter,
  yamlString
} from './lib.mjs'

const scriptDir = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(scriptDir, '..')
const envKeys = [
  'OPENAI_API_KEY',
  'OPENAI_BASE_URL',
  'OPENAI_MODEL',
  'OPENAI_AUTH_MODE',
  'OPENAI_JSON_MODE'
]
const savedEnv = Object.fromEntries(envKeys.map((key) => [key, process.env[key]]))

function restoreEnv() {
  for (const key of envKeys) {
    if (savedEnv[key] === undefined) delete process.env[key]
    else process.env[key] = savedEnv[key]
  }
}

function setEnv(values) {
  restoreEnv()
  for (const [key, value] of Object.entries(values)) {
    if (value === undefined) delete process.env[key]
    else process.env[key] = value
  }
}

async function withFetch(handler, fn) {
  const realFetch = globalThis.fetch
  globalThis.fetch = handler
  try {
    return await fn()
  } finally {
    globalThis.fetch = realFetch
    restoreEnv()
  }
}

function chatResponse(content, status = 200) {
  return new Response(
    JSON.stringify({ choices: [{ message: { role: 'assistant', content } }] }),
    { status, headers: { 'Content-Type': 'application/json' } }
  )
}

{
  assert.deepEqual(
    {
      authMode: getScriptConfig({ OPENAI_API_KEY: 'unit-key' }).authMode,
      key: getScriptConfig({ OPENAI_API_KEY: 'unit-key' }).key,
      baseUrl: getScriptConfig({ OPENAI_API_KEY: 'unit-key' }).baseUrl,
      model: getScriptConfig({ OPENAI_API_KEY: 'unit-key' }).model,
      jsonMode: getScriptConfig({ OPENAI_API_KEY: 'unit-key' }).jsonMode
    },
    {
      authMode: 'bearer',
      key: 'unit-key',
      baseUrl: 'https://api.openai.com/v1',
      model: 'gpt-4o-mini',
      jsonMode: 'response_format'
    }
  )
  assert.throws(() => getScriptConfig({}), /missing OPENAI_API_KEY/)
  assert.throws(
    () => getScriptConfig({ OPENAI_AUTH_MODE: 'none', OPENAI_MODEL: 'm' }),
    /missing OPENAI_BASE_URL\/OPENAI_MODEL/
  )
  assert.throws(
    () => getScriptConfig({ OPENAI_AUTH_MODE: 'none', OPENAI_BASE_URL: 'https://x/v1' }),
    /missing OPENAI_BASE_URL\/OPENAI_MODEL/
  )
  const keyless = getScriptConfig({
    OPENAI_AUTH_MODE: ' NONE ',
    OPENAI_BASE_URL: 'https://x/v1',
    OPENAI_MODEL: 'keyless-model',
    OPENAI_JSON_MODE: ' Prompt '
  })
  assert.equal(keyless.authMode, 'none')
  assert.equal(keyless.model, 'keyless-model')
  assert.equal(keyless.jsonMode, 'prompt')
  const fallback = getScriptConfig({ OPENAI_AUTH_MODE: 'basic', OPENAI_API_KEY: 'k' })
  assert.equal(fallback.authMode, 'bearer')
  assert.throws(() => getScriptConfig({ OPENAI_AUTH_MODE: 'basic' }), /missing OPENAI_API_KEY/)
  console.log('PASS scripts config defaults, bearer key requirement, auth=none and json mode parsing')
}

{
  assert.deepEqual(parseJsonLoose('{"a":1}'), { a: 1 })
  assert.deepEqual(parseJsonLoose('```json\n{"a":[1,2]}\n```'), { a: [1, 2] })
  assert.deepEqual(parseJsonLoose('```\n{"b":true}\n```'), { b: true })
  assert.throws(() => parseJsonLoose('not json'))
  console.log('PASS scripts parseJsonLoose handles plain and fenced JSON')
}

{
  const src = '---\ntitle: Hello\ndescription: x\n---\nBody\n'
  const split = splitFrontmatter(src)
  assert.equal(split.fm, 'title: Hello\ndescription: x')
  assert.equal(split.body, 'Body\n')
  assert.equal(split.raw, '---\ntitle: Hello\ndescription: x\n---\n')
  assert.ok(src.endsWith(split.body))
  const crlf = splitFrontmatter('---\r\ntitle: Hello\r\n---\r\nBody\r\nMore\r\n')
  assert.equal(crlf.body, 'Body\r\nMore\r\n')
  assert.equal(splitFrontmatter('no frontmatter').body, 'no frontmatter')
  assert.equal(splitFrontmatter('no frontmatter').fm, '')
  assert.equal(hasField(split.fm, 'title'), true)
  assert.equal(hasField(split.fm, 'tags'), false)
  assert.equal(hasField('tags:\n  - a', 'tags'), true)
  assert.equal(hasField('description_long: x', 'description'), false)
  assert.equal(yamlString('a "b"\nc'), JSON.stringify('a "b"\nc'))
  console.log('PASS scripts frontmatter helpers preserve body bytes and detect existing fields')
}

{
  const args = parseArgs(['--dry', '--takeaways', '--dir', 'docs/blog'])
  assert.equal(args.dry, true)
  assert.equal(args.takeaways, true)
  assert.equal(args.dir, path.resolve(process.cwd(), 'docs/blog'))
  const eq = parseArgs(['--dir=/tmp/posts'])
  assert.equal(eq.dir, path.resolve(process.cwd(), '/tmp/posts'))
  assert.equal(eq.dry, false)
  assert.equal(eq.takeaways, false)
  assert.deepEqual(parseArgs([]), { dry: false, takeaways: false, dir: null })
  console.log('PASS scripts parseArgs handles --dry, --takeaways, --dir and --dir=')
}

const { ask } = await import('./lib.mjs')

{
  await withFetch(
    async (url, init) => chatResponse('```json\n{"ok":true}\n```'),
    async () => {
      setEnv({
        OPENAI_API_KEY: 'unit-key',
        OPENAI_BASE_URL: 'https://upstream.example/v1',
        OPENAI_MODEL: 'unit-model'
      })
      const calls = []
      globalThis.fetch = async (url, init) => {
        calls.push({ url: String(url), init })
        return chatResponse('```json\n{"ok":true}\n```')
      }
      const value = await ask('hello', 'body', {
        json: true,
        maxTokens: 321,
        cache: false,
        system: 'sys'
      })
      assert.deepEqual(value, { ok: true })
      assert.equal(calls.length, 1)
      assert.equal(calls[0].url, 'https://upstream.example/v1/chat/completions')
      assert.equal(calls[0].init.method, 'POST')
      assert.equal(calls[0].init.headers.Authorization, 'Bearer unit-key')
      const sent = JSON.parse(calls[0].init.body)
      assert.equal(sent.model, 'unit-model')
      assert.equal(sent.max_tokens, 321)
      assert.equal(sent.stream, false)
      assert.deepEqual(sent.response_format, { type: 'json_object' })
      assert.deepEqual(
        sent.messages.map((message) => message.role),
        ['system', 'user']
      )
      assert.equal(sent.messages[1].content, 'body\n\n---\n\nhello')
      assert.equal(JSON.stringify(value).includes('unit-key'), false)
    }
  )
  console.log('PASS scripts ask bearer forwarding, JSON mode response_format and fenced JSON parsing')
}

{
  await withFetch(
    async () => chatResponse('{"ok":1}'),
    async () => {
      setEnv({
        OPENAI_API_KEY: 'unit-key',
        OPENAI_BASE_URL: 'https://upstream.example/v1',
        OPENAI_MODEL: 'unit-model',
        OPENAI_JSON_MODE: 'prompt'
      })
      let sent = null
      globalThis.fetch = async (url, init) => {
        sent = JSON.parse(init.body)
        return chatResponse('{"ok":1}')
      }
      assert.deepEqual(await ask('hello', null, { json: true, cache: false }), { ok: 1 })
      assert.equal('response_format' in sent, false)
      assert.equal(sent.messages[0].content, 'hello\n\nReturn only a valid JSON object.')
      assert.equal(sent.messages.at(-1).content.endsWith('Return only a valid JSON object.'), true)
    }
  )
  await withFetch(
    async () => chatResponse('{"ok":2}'),
    async () => {
      setEnv({
        OPENAI_API_KEY: 'unit-key',
        OPENAI_BASE_URL: 'https://upstream.example/v1',
        OPENAI_MODEL: 'unit-model',
        OPENAI_JSON_MODE: 'off'
      })
      let sent = null
      globalThis.fetch = async (url, init) => {
        sent = JSON.parse(init.body)
        return chatResponse('{"ok":2}')
      }
      assert.deepEqual(await ask('hello', null, { json: true, cache: false }), { ok: 2 })
      assert.equal('response_format' in sent, false)
      assert.equal(sent.messages[0].content, 'hello')
    }
  )
  console.log('PASS scripts ask OPENAI_JSON_MODE prompt/off behavior')
}

{
  await withFetch(
    async () => chatResponse('ok'),
    async () => {
      setEnv({
        OPENAI_AUTH_MODE: 'none',
        OPENAI_BASE_URL: 'https://keyless.example/v1',
        OPENAI_MODEL: 'keyless-model',
        OPENAI_API_KEY: 'should-not-send'
      })
      let init = null
      globalThis.fetch = async (url, opts) => {
        init = opts
        return chatResponse('keyless ok')
      }
      assert.equal(await ask('hello', undefined, { cache: false }), 'keyless ok')
      const keys = Object.keys(init.headers).map((key) => key.toLowerCase())
      assert.equal(keys.includes('authorization'), false)
      assert.equal(JSON.stringify(init.headers).includes('Bearer'), false)
      assert.equal(JSON.stringify(init.headers).includes('should-not-send'), false)
    }
  )
  console.log('PASS scripts ask auth=none omits Authorization header')
}

{
  const parts = [
    { type: 'text', text: 'context' },
    { type: 'image_url', image_url: { url: 'data:image/png;base64,AAAA' } }
  ]
  await withFetch(
    async () => chatResponse('alt text'),
    async () => {
      setEnv({
        OPENAI_API_KEY: 'unit-key',
        OPENAI_BASE_URL: 'https://upstream.example/v1/chat/completions',
        OPENAI_MODEL: 'unit-model'
      })
      let sent = null
      globalThis.fetch = async (url, init) => {
        sent = JSON.parse(init.body)
        return chatResponse('alt text')
      }
      assert.equal(await ask('describe', parts, { cache: false, maxTokens: 300 }), 'alt text')
      assert.equal(Array.isArray(sent.messages[0].content), true)
      assert.equal(sent.messages[0].content.length, 3)
      assert.deepEqual(sent.messages[0].content[2], { type: 'text', text: 'describe' })
      assert.equal(sent.max_tokens, 300)
    }
  )
  console.log('PASS scripts ask multimodal array input appends prompt part and accepts full completions URL')
}

{
  await withFetch(
    async () => {
      throw new Error('unused')
    },
    async () => {
      setEnv({
        OPENAI_API_KEY: 'unit-secret-key',
        OPENAI_BASE_URL: 'https://upstream.example/v1',
        OPENAI_MODEL: 'unit-model'
      })
      globalThis.fetch = async () =>
        new Response(JSON.stringify({ error: { message: 'secret detail for unit-secret-key' } }), {
          status: 429,
          headers: { 'Content-Type': 'application/json' }
        })
      await assert.rejects(
        () => ask('hello', null, { cache: false }),
        (error) => {
          assert.equal(error.message, 'upstream HTTP 429')
          assert.equal(error.message.includes('secret detail'), false)
          assert.equal(error.message.includes('unit-secret-key'), false)
          return true
        }
      )
      globalThis.fetch = async () => chatResponse('not json')
      await assert.rejects(
        () => ask('hello', null, { json: true, cache: false }),
        /invalid JSON response/
      )
      globalThis.fetch = async () => chatResponse('   ')
      await assert.rejects(() => ask('hello', null, { cache: false }), /empty response/)
      globalThis.fetch = async (url, init) =>
        new Promise((resolve, reject) => {
          init.signal.addEventListener('abort', () =>
            reject(new DOMException('Aborted', 'AbortError'))
          )
        })
      await assert.rejects(
        () => ask('hello', null, { cache: false, timeoutMs: 20 }),
        /upstream timeout/
      )
    }
  )
  console.log('PASS scripts ask errors hide upstream detail/key and report HTTP status or timeout')
}

{
  let serverCalls = 0
  const server = createServer(async (req, res) => {
    let raw = ''
    for await (const chunk of req) raw += chunk
    serverCalls += 1
    const body = JSON.parse(raw || '{}')
    const wantsJson = body.response_format?.type === 'json_object'
    const content = wantsJson
      ? JSON.stringify({
          description: '测试描述',
          tags: ['#Astro', 'ai blog'],
          takeaways: ['要点一', '要点二', '要点三']
        })
      : '一张示例图片'
    res.writeHead(200, { 'Content-Type': 'application/json' })
    res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content } }] }))
  })
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
  const port = server.address().port
  const dir = await mkdtemp(path.join(tmpdir(), 'ai-scripts-'))
  try {
    const nonce = `${Date.now()}-${Math.random()}`
    const post = `---\ntitle: 示例文章 ${nonce}\n---\n\n这是中文正文，介绍 Astro 博客。${nonce}\n\n![](./missing.png)\n`
    await writeFile(path.join(dir, 'post.md'), post)
    const png = Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==',
      'base64'
    )
    await writeFile(path.join(dir, 'pic.png'), Buffer.concat([png, Buffer.from(nonce)]))
    await writeFile(
      path.join(dir, 'post2.md'),
      '---\ntitle: With image\n---\n\n![](./pic.png)\n'
    )
    const run = (script, extra = []) =>
      new Promise((resolve, reject) => {
        const child = spawn(
          process.execPath,
          [path.join(repoRoot, 'scripts', script), '--dry', '--dir', dir, ...extra],
          {
            cwd: repoRoot,
            env: {
              ...process.env,
              OPENAI_API_KEY: 'unit-key',
              OPENAI_BASE_URL: `http://127.0.0.1:${port}/v1`,
              OPENAI_MODEL: 'unit-model',
              OPENAI_JSON_MODE: 'response_format',
              OPENAI_AUTH_MODE: 'bearer'
            },
            stdio: ['ignore', 'pipe', 'pipe']
          }
        )
        let stdout = ''
        let stderr = ''
        child.stdout.on('data', (chunk) => (stdout += chunk))
        child.stderr.on('data', (chunk) => (stderr += chunk))
        child.on('error', reject)
        child.on('close', (code) => resolve({ code, stdout, stderr }))
      })

    const cacheBefore = existsSync(cacheDir) ? new Set(readdirSync(cacheDir)) : new Set()
    const meta = await run('ai-meta.mjs', ['--takeaways'])
    assert.equal(meta.code, 0, meta.stderr)
    assert.match(meta.stdout, /description: "测试描述"/)
    assert.match(meta.stdout, /tags: \["astro", "ai-blog"\]/)
    assert.match(meta.stdout, /takeaways:/)
    assert.match(meta.stdout, /would change/)
    assert.equal((await readFile(path.join(dir, 'post.md'), 'utf8')).startsWith('---\ntitle:'), true)
    assert.equal((await readFile(path.join(dir, 'post.md'), 'utf8')).includes('description:'), false)

    const alt = await run('ai-alt.mjs')
    assert.equal(alt.code, 0, alt.stderr)
    assert.match(alt.stdout, /pic\.png → "一张示例图片"/)
    assert.match(alt.stdout, /skip \.\/missing\.png/)
    assert.equal((await readFile(path.join(dir, 'post2.md'), 'utf8')).includes('![一张示例图片]'), false)
    assert.ok(serverCalls >= 2)
    assert.equal(
      [meta.stdout, meta.stderr, alt.stdout, alt.stderr].join('\n').includes('unit-key'),
      false
    )
    if (existsSync(cacheDir)) {
      for (const name of readdirSync(cacheDir)) {
        if (!cacheBefore.has(name)) rmSync(path.join(cacheDir, name), { force: true })
      }
      if (!cacheBefore.size && readdirSync(cacheDir).length === 0) rmSync(cacheDir, { recursive: true, force: true })
    }
  } finally {
    server.close()
    await rm(dir, { recursive: true, force: true })
  }
  console.log('PASS ai:meta / ai:alt --dry run against a mock OpenAI-compatible server without writing files')
}

restoreEnv()
