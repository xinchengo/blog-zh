import { access } from 'node:fs/promises'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

export async function resolve(specifier, context, nextResolve) {
  try {
    return await nextResolve(specifier, context)
  } catch (error) {
    if (
      (specifier.startsWith('./') || specifier.startsWith('../')) &&
      context.parentURL?.startsWith('file:')
    ) {
      const base = path.dirname(fileURLToPath(context.parentURL))
      for (const ext of ['.ts', '.tsx', '.js', '.mjs']) {
        const candidate = path.resolve(base, specifier + ext)
        try {
          await access(candidate)
          return { url: pathToFileURL(candidate).href, shortCircuit: true }
        } catch {}
      }
    }
    throw error
  }
}
