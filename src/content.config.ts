import { defineCollection } from 'astro:content'
import { glob } from 'astro/loaders'
import { z } from 'astro/zod'

function removeDupsAndLowerCase(array: string[]) {
  if (!array.length) return array
  const lowercaseItems = array.map((str) => str.toLowerCase())
  const distinctItems = new Set(lowercaseItems)
  return Array.from(distinctItems)
}

// Define blog collection
const blog = defineCollection({
  // Load Markdown and MDX files in the `src/content/blog/` directory.
  loader: glob({ base: './src/content/blog', pattern: '**/*.{md,mdx}' }),
  // Required
  schema: ({ image }) =>
    z.object({
      // Required
      title: z.string().max(60),
      description: z.string().max(160),
      publishDate: z.coerce.date(),
      // Optional
      updatedDate: z.coerce.date().optional(),
      heroImage: z
        .object({
          src: image(),
          alt: z.string().optional(),
          inferSize: z.boolean().optional(),
          width: z.number().optional(),
          height: z.number().optional(),
          color: z.string().optional()
        })
        .optional(),
      tags: z.array(z.string()).default([]).transform(removeDupsAndLowerCase),
      language: z.string().optional(),
      draft: z.boolean().default(false),
      pin: z.boolean().optional(),
      randomCover: z.boolean().default(true),
      // Special fields
      comment: z.boolean().default(true),
      // AI extras per post. All default on; turn one off per post when it does not fit.
      ai: z
        .object({
          tldr: z.boolean().default(true),
          askAuthor: z.boolean().default(true),
          translate: z.boolean().default(true),
          quiz: z.boolean().default(false),
          readNext: z.boolean().default(true)
        })
        .default({ tldr: true, askAuthor: true, translate: true, quiz: false, readNext: true }),
      // Filled by `npm run ai:meta` when missing; you can also write them by hand.
      takeaways: z.array(z.string()).optional()
    })
})

export const collections = { blog }
