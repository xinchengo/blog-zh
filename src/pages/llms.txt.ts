import type { APIContext } from 'astro'
import type { CollectionEntry } from 'astro:content'
import { getBlogCollection, sortMDByDate } from 'astro-pure/server'
import config from '@/site-config'

export async function GET(context: APIContext) {
  const posts = sortMDByDate(await getBlogCollection()) as CollectionEntry<'blog'>[]
  const origin = context.site?.origin ?? new URL(context.request.url).origin
  const lines = [
    `# ${config.title}`,
    '',
    `> ${config.description}`,
    '',
    `Author: ${config.author}`,
    '',
    '## Posts',
    '',
    ...posts.map(
      (post) =>
        `- [${post.data.title}](${origin}/blog/${post.id}): ${post.data.description}${
          post.data.tags.length ? ` (${post.data.tags.join(', ')})` : ''
        }`
    ),
    '',
    '## Full text',
    '',
    `- [llms-full.txt](${origin}/llms-full.txt): every post in one file`
  ]

  return new Response(lines.join('\n'), {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' }
  })
}
