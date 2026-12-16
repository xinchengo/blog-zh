import assert from 'node:assert/strict'
import { defaultAiConfig, defineAiConfig } from '../src/ai.config.ts'

assert.equal(defaultAiConfig.endpoint, '/api/ai/chat')
assert.ok(defaultAiConfig.siteName.length > 0)
assert.ok(defaultAiConfig.author.name.length > 0)
assert.ok(defaultAiConfig.author.persona.length > 0)

const custom = defineAiConfig({
  siteName: 'Example Blog',
  author: { name: 'Example Author' }
})
assert.equal(custom.siteName, 'Example Blog')
assert.equal(custom.author.name, 'Example Author')
assert.equal(custom.author.persona, defaultAiConfig.author.persona)
assert.equal(custom.endpoint, '/api/ai/chat')

const partial = defineAiConfig({ siteName: undefined, endpoint: '/custom/chat' })
assert.equal(partial.siteName, defaultAiConfig.siteName)
assert.equal(partial.endpoint, '/custom/chat')

console.log('PASS ai.config defaults and overrides')
