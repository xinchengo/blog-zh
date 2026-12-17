export type AiAuthorConfig = {
  name: string
  persona: string
}

export type AiMaxTokensConfig = {
  tldr: number
  author: number
  askBlog: number
}

export type AiConfig = {
  siteName: string
  endpoint: string
  author: AiAuthorConfig
  maxTokens: AiMaxTokensConfig
}

export type AiConfigOverrides = {
  siteName?: string
  endpoint?: string
  author?: Partial<AiAuthorConfig>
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
  maxTokens: {
    tldr: 600,
    author: 700,
    askBlog: 700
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
    maxTokens: {
      tldr: overrides.maxTokens?.tldr ?? defaultAiConfig.maxTokens.tldr,
      author: overrides.maxTokens?.author ?? defaultAiConfig.maxTokens.author,
      askBlog: overrides.maxTokens?.askBlog ?? defaultAiConfig.maxTokens.askBlog
    }
  }
}

export const aiConfig: AiConfig = defaultAiConfig
