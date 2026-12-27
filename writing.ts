import { readFileSync } from 'node:fs'
import type { AstroIntegration } from 'astro'

export default function writing(): AstroIntegration {
  return {
    name: 'writing-preview',
    hooks: {
      'astro:config:setup'({ command, updateConfig, injectScript }) {
        if (command !== 'dev') return
        updateConfig({ vite: { server: { hmr: false } } })
        injectScript(
          'head-inline',
          readFileSync(new URL('./writing-client.js', import.meta.url), 'utf8')
        )
        injectScript(
          'page',
          "import.meta.hot?.on('writing:refresh', () => window.dispatchEvent(new Event('writing:refresh')))"
        )
      },
      'astro:server:setup'({ server, refreshContent, logger }) {
        let timer: ReturnType<typeof setTimeout> | undefined
        server.httpServer?.once('close', () => clearTimeout(timer))
        const triggerRefresh = (file: string) => {
          if (file.replace(/\\/g, '/').endsWith('/.astro/data-store.json'))
            server.ws.send('writing:refresh', {})
        }
        server.watcher.on('change', (file) => {
          if (refreshContent && /\/src\/content\/blog\/.*\.mdx?$/.test(file)) {
            clearTimeout(timer)
            timer = setTimeout(() => {
              // The glob loader already handles edits. In Astro 6.4 a filtered sync
              // with no matching loaders flushes pending writes without rescanning.
              // If parsing is still in progress, Astro's normal save runs later.
              refreshContent({ loaders: ['writing-preview:flush-only'] }).catch((error) =>
                logger.warn(`Early content sync failed: ${error}`)
              )
            }, 120)
          }
          triggerRefresh(file)
        })
        server.watcher.on('add', triggerRefresh)
      }
    }
  }
}
