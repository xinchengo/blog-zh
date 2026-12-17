import assert from 'node:assert/strict'
import { defaultAiConfig, defineAiConfig } from '../src/ai.config.ts'

assert.equal(defaultAiConfig.endpoint, '/api/ai/chat')
assert.ok(defaultAiConfig.siteName.length > 0)
assert.ok(defaultAiConfig.author.name.length > 0)
assert.ok(defaultAiConfig.author.persona.length > 0)
assert.deepEqual(defaultAiConfig.maxTokens, { tldr: 600, author: 700, askBlog: 700 })

const custom = defineAiConfig({
  siteName: 'Example Blog',
  author: { name: 'Example Author' }
})
assert.equal(custom.siteName, 'Example Blog')
assert.equal(custom.author.name, 'Example Author')
assert.equal(custom.author.persona, defaultAiConfig.author.persona)
assert.equal(custom.endpoint, '/api/ai/chat')
assert.deepEqual(custom.maxTokens, defaultAiConfig.maxTokens)

const partial = defineAiConfig({ siteName: undefined, endpoint: '/custom/chat' })
assert.equal(partial.siteName, defaultAiConfig.siteName)
assert.equal(partial.endpoint, '/custom/chat')
assert.deepEqual(partial.maxTokens, defaultAiConfig.maxTokens)

const raised = defineAiConfig({ maxTokens: { tldr: 1024, askBlog: 900 } })
assert.equal(raised.maxTokens.tldr, 1024)
assert.equal(raised.maxTokens.author, defaultAiConfig.maxTokens.author)
assert.equal(raised.maxTokens.askBlog, 900)

console.log('PASS ai.config defaults and overrides')
