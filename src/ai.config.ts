export type AiLanguage = {
  code: string
  label: string
}

export type AiAuthorConfig = {
  name: string
  persona: string
}

export type AiModel = {
  id: string
  label: string
}

export type AiMaxTokensConfig = {
  tldr: number
  author: number
  askBlog: number
  share: number
  translate: number
  explainSelection: number
  explainCode: number
  quiz: number
  readNext: number
  readerFit: number
}

export type AiConfig = {
  siteName: string
  endpoint: string
  author: AiAuthorConfig
  languages: AiLanguage[]
  defaultModel: string
  models: AiModel[]
  translateBatchChars: number
  translateConcurrency: number
  maxTokens: AiMaxTokensConfig
}

export type AiConfigOverrides = {
  siteName?: string
  endpoint?: string
  author?: Partial<AiAuthorConfig>
  languages?: AiLanguage[]
  defaultModel?: string
  models?: AiModel[]
  translateBatchChars?: number
  translateConcurrency?: number
  maxTokens?: Partial<AiMaxTokensConfig>
}

export const defaultAiConfig: AiConfig = {
  siteName: '铝行车空间',
  endpoint: '/api/ai/chat',
  author: {
    name: '铝行者1号',
    persona:
      '你是「铝行者1号」，是这个博客的作者。请只根据提供的当前文章，用第一人称、简洁地回答（2 到 4 句）。如果文章没有提到，直接说明，并建议读者查看文中哪一部分；不要编造文章之外的信息。'
  },
  languages: [
    { code: 'en', label: 'English' },
    { code: 'zh-Hans', label: '中文' },
    { code: 'es', label: 'Español' },
    { code: 'ja', label: '日本語' },
    { code: 'de', label: 'Deutsch' },
    { code: 'fr', label: 'Français' },
    { code: 'pt-BR', label: 'Português' }
  ],
  defaultModel: 'deepseek-flash',
  models: [
    { id: 'deepseek-flash', label: 'DeepSeek Flash' },
    { id: 'qwen-flash', label: 'Qwen Flash' },
    { id: 'glm-5.3-flash', label: 'GLM 5.3 Flash' }
  ],
  translateBatchChars: 12000,
  translateConcurrency: 2,
  maxTokens: {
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
  }
}

export function defineAiConfig(overrides: AiConfigOverrides = {}): AiConfig {
  return {
    siteName: overrides.siteName ?? defaultAiConfig.siteName,
    endpoint: overrides.endpoint ?? defaultAiConfig.endpoint,
    author: {
      name: overrides.author?.name ?? defaultAiConfig.author.name,
      persona: overrides.author?.persona ?? defaultAiConfig.author.persona
    },
    languages: (overrides.languages ?? defaultAiConfig.languages).map((language) => ({
      ...language
    })),
    defaultModel: overrides.defaultModel ?? defaultAiConfig.defaultModel,
    models: (overrides.models ?? defaultAiConfig.models).map((model) => ({ ...model })),
    translateBatchChars: overrides.translateBatchChars ?? defaultAiConfig.translateBatchChars,
    translateConcurrency:
      overrides.translateConcurrency ?? defaultAiConfig.translateConcurrency,
    maxTokens: {
      tldr: overrides.maxTokens?.tldr ?? defaultAiConfig.maxTokens.tldr,
      author: overrides.maxTokens?.author ?? defaultAiConfig.maxTokens.author,
      askBlog: overrides.maxTokens?.askBlog ?? defaultAiConfig.maxTokens.askBlog,
      share: overrides.maxTokens?.share ?? defaultAiConfig.maxTokens.share,
      translate: overrides.maxTokens?.translate ?? defaultAiConfig.maxTokens.translate,
      explainSelection:
        overrides.maxTokens?.explainSelection ?? defaultAiConfig.maxTokens.explainSelection,
      explainCode: overrides.maxTokens?.explainCode ?? defaultAiConfig.maxTokens.explainCode,
      quiz: overrides.maxTokens?.quiz ?? defaultAiConfig.maxTokens.quiz,
      readNext: overrides.maxTokens?.readNext ?? defaultAiConfig.maxTokens.readNext,
      readerFit: overrides.maxTokens?.readerFit ?? defaultAiConfig.maxTokens.readerFit
    }
  }
}

export const aiConfig: AiConfig = defaultAiConfig

export function aiModelChoices(config: AiConfig = defaultAiConfig): AiModel[] {
  const fallback = (config.defaultModel || '').trim()
  return config.models.map((model) => ({ ...model })).filter((model) => model.id && model.id !== fallback)
}
