export const RANDOM_COVER_APIS = ['https://t.alcy.cc/fj']
export const RANDOM_COVER_FALLBACK = '/images/social-card.png'

function getSeedHash(seed?: string): number {
  return seed
    ? Math.abs(
        seed.split('').reduce((acc, char) => {
          return ((acc << 5) - acc + char.charCodeAt(0)) | 0
        }, 0)
      )
    : 0
}

function appendSeedParam(apiUrl: string, hash: number): string {
  if (hash === 0) return apiUrl
  const separator = apiUrl.includes('?') ? '&' : '?'
  return `${apiUrl}${separator}v=${hash}`
}

export function getRandomCoverUrls(seed?: string): string[] {
  const hash = getSeedHash(seed)
  return RANDOM_COVER_APIS.map((api) => appendSeedParam(api, hash))
}

export function shouldUseRandomCover(data: {
  heroImage?: unknown
  randomCover?: boolean
}): boolean {
  return data.randomCover !== false && !data.heroImage
}
