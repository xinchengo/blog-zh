import type { APIContext } from 'astro'
import type { CollectionEntry } from 'astro:content'
import { getBlogCollection, sortMDByDate } from 'astro-pure/server'
import config from '@/site-config'

export async function GET(context: APIContext) {
  const posts = sortMDByDate(await getBlogCollection()) as CollectionEntry<'blog'>[]
  const origin = context.site?.origin ?? new URL(context.request.url).origin
  const parts = [`# ${config.title}\n\n> ${config.description}\n`]

  for (const post of posts) {
    const date = post.data.publishDate.toISOString().slice(0, 10)
    parts.push(
      `\n\n<!-- POST:${post.id} -->\n\n# ${post.data.title}\n\nURL: ${origin}/blog/${post.id}\nDate: ${date}\n\n${
        post.body ?? ''
      }\n`
    )
  }

  return new Response(parts.join(''), {
    headers: { 'Content-Type': 'text/plain; charset=utf-8' }
  })
}
