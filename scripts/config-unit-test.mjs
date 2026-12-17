import assert from 'node:assert/strict'
import { aiModelChoices, defaultAiConfig, defineAiConfig } from '../src/ai.config.ts'

assert.equal(defaultAiConfig.endpoint, '/api/ai/chat')
assert.ok(defaultAiConfig.siteName.length > 0)
assert.ok(defaultAiConfig.author.name.length > 0)
assert.ok(defaultAiConfig.author.persona.length > 0)
assert.equal(defaultAiConfig.defaultModel, 'deepseek-flash')
assert.equal(defaultAiConfig.translateBatchChars, 12000)
assert.equal(defaultAiConfig.translateConcurrency, 2)
assert.deepEqual(
  defaultAiConfig.models.map((model) => model.id),
  ['deepseek-flash', 'qwen-flash', 'glm-5.3-flash']
)
assert.ok(defaultAiConfig.models.some((model) => model.id === 'deepseek-flash'))
assert.ok(defaultAiConfig.models.some((model) => model.id === 'qwen-flash'))
assert.ok(defaultAiConfig.models.some((model) => model.id === 'glm-5.3-flash'))
assert.ok(!defaultAiConfig.models.some((model) => model.id === 'deepseek-flash-2'))
assert.ok(!defaultAiConfig.models.some((model) => model.id === 'qwen3.8-flash-next'))
assert.ok(!defaultAiConfig.models.some((model) => model.id === 'qwen3.8-flash-next-2'))
assert.ok(!defaultAiConfig.models.some((model) => model.id === 'qwen-chat'))
assert.ok(defaultAiConfig.models.every((model) => model.id && model.label))
assert.deepEqual(defaultAiConfig.maxTokens, {
  tldr: 2048,
  author: 700,
  askBlog: 700,
  share: 4000,
  translate: 8000,
  explainSelection: 1000,
  explainCode: 1000,
  quiz: 4000,
  readNext: 4000,
  readerFit: 4000
})
assert.equal(defaultAiConfig.languages.length, 7)
assert.deepEqual(
  defaultAiConfig.languages.map((language) => language.code),
  ['en', 'zh-Hans', 'es', 'ja', 'de', 'fr', 'pt-BR']
)
assert.equal(defaultAiConfig.languages.find((language) => language.code === 'zh-Hans').label, '中文')

const custom = defineAiConfig({
  siteName: 'Example Blog',
  author: { name: 'Example Author' }
})
assert.equal(custom.siteName, 'Example Blog')
assert.equal(custom.author.name, 'Example Author')
assert.equal(custom.author.persona, defaultAiConfig.author.persona)
assert.equal(custom.endpoint, '/api/ai/chat')
assert.equal(custom.defaultModel, 'deepseek-flash')
assert.deepEqual(custom.models, defaultAiConfig.models)
assert.notEqual(custom.models, defaultAiConfig.models)
assert.equal(custom.translateBatchChars, 12000)
assert.equal(custom.translateConcurrency, 2)
assert.deepEqual(custom.maxTokens, defaultAiConfig.maxTokens)
assert.deepEqual(custom.languages, defaultAiConfig.languages)
console.log('PASS ai.config defaults and partial overrides')

const partial = defineAiConfig({ siteName: undefined, endpoint: '/custom/chat' })
assert.equal(partial.siteName, defaultAiConfig.siteName)
assert.equal(partial.endpoint, '/custom/chat')
assert.deepEqual(partial.maxTokens, defaultAiConfig.maxTokens)
console.log('PASS ai.config keeps defaults for undefined overrides')

const raised = defineAiConfig({
  maxTokens: {
    tldr: 4096,
    askBlog: 900,
    share: 1100,
    translate: 3500,
    explainSelection: 300,
    explainCode: 450,
    quiz: 1000,
    readNext: 650,
    readerFit: 620
  }
})
assert.equal(raised.maxTokens.tldr, 4096)
assert.equal(raised.maxTokens.author, defaultAiConfig.maxTokens.author)
assert.equal(raised.maxTokens.askBlog, 900)
assert.equal(raised.maxTokens.share, 1100)
assert.equal(raised.maxTokens.translate, 3500)
assert.equal(raised.maxTokens.explainSelection, 300)
assert.equal(raised.maxTokens.explainCode, 450)
assert.equal(raised.maxTokens.quiz, 1000)
assert.equal(raised.maxTokens.readNext, 650)
assert.equal(raised.maxTokens.readerFit, 620)
console.log('PASS ai.config partial maxTokens overrides keep other defaults')

const customLanguages = [{ code: 'ko', label: '한국어' }]
const languageOverride = defineAiConfig({ languages: customLanguages })
assert.deepEqual(languageOverride.languages, customLanguages)
assert.notEqual(languageOverride.languages, customLanguages)
assert.notEqual(languageOverride.languages[0], customLanguages[0])
languageOverride.languages[0].label = 'changed'
assert.equal(customLanguages[0].label, '한국어')
assert.equal(defineAiConfig().languages[0].label, defaultAiConfig.languages[0].label)
console.log('PASS ai.config languages override and clone isolation')

const modelModels = [
  { id: 'deepseek-flash', label: 'DeepSeek Flash' },
  { id: 'qwen-flash', label: 'Qwen Flash' },
  { id: 'glm-5.3-flash', label: 'GLM 5.3 Flash' }
]
const modelConfig = defineAiConfig({
  defaultModel: 'deepseek-flash',
  models: modelModels,
  translateBatchChars: 16000,
  translateConcurrency: 3
})
assert.equal(modelConfig.defaultModel, 'deepseek-flash')
assert.equal(modelConfig.translateBatchChars, 16000)
assert.equal(modelConfig.translateConcurrency, 3)
assert.deepEqual(modelConfig.models, modelModels)
assert.notEqual(modelConfig.models, modelModels)
assert.notEqual(modelConfig.models[0], modelModels[0])
assert.deepEqual(aiModelChoices(modelConfig), [
  { id: 'qwen-flash', label: 'Qwen Flash' },
  { id: 'glm-5.3-flash', label: 'GLM 5.3 Flash' }
])
const siteChoices = aiModelChoices(defaultAiConfig)
assert.equal(siteChoices.length, defaultAiConfig.models.length - 1)
assert.equal(siteChoices.length, 2)
assert.ok(siteChoices.some((model) => model.id === 'qwen-flash'))
assert.ok(siteChoices.some((model) => model.id === 'glm-5.3-flash'))
assert.ok(!siteChoices.some((model) => model.id === 'deepseek-flash'))
assert.deepEqual(aiModelChoices(defineAiConfig({ models: modelModels })), [
  { id: 'qwen-flash', label: 'Qwen Flash' },
  { id: 'glm-5.3-flash', label: 'GLM 5.3 Flash' }
])
modelConfig.models[1].label = 'changed'
assert.equal(modelModels[1].label, 'Qwen Flash')
assert.equal(defineAiConfig().defaultModel, 'deepseek-flash')
assert.equal(defineAiConfig().translateConcurrency, 2)
assert.deepEqual(defineAiConfig().models, defaultAiConfig.models)
console.log('PASS ai.config models, defaultModel, translateBatchChars, translateConcurrency overrides and aiModelChoices')
