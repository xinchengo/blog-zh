document.addEventListener('readystatechange', () => {
  if (document.readyState !== 'interactive') return
  const root = document.querySelector('article #content')
  if (!root || !location.pathname.startsWith('/blog/')) return
  const keys = (node) =>
    Array.from(node.children, (child) =>
      child.outerHTML.replace(/ medium-zoom-image(?=")/g, '')
    )
  let previous = keys(root)
  let queue = Promise.resolve()
  async function refresh() {
    const response = await fetch(location.href, { cache: 'no-store' })
    if (!response.ok) throw Error('Preview unavailable')
    const doc = new DOMParser().parseFromString(
      await response.text(),
      'text/html'
    )
    const next = doc.querySelector('article #content')
    if (!next) return
    const fresh = keys(next)
    let start = 0,
      end = 0
    while (start < previous.length && previous[start] === fresh[start]) start++
    if (start === previous.length && start === fresh.length) return
    while (
      end < Math.min(previous.length, fresh.length) - start &&
      previous.at(-1 - end) === fresh.at(-1 - end)
    )
      end++
    if (root.children.length !== previous.length)
      throw Error('Unexpected content structure')
    const old = Array.from(root.children).slice(start, previous.length - end)
    const added = Array.from(next.children).slice(start, fresh.length - end)
    const anchor = root.children[previous.length - end] || null
    const mj = window.MathJax
    await mj?.startup?.promise
    if (old.length) mj?.typesetClear?.(old)
    old.forEach((n) => n.remove())
    for (const node of added) root.insertBefore(node, anchor)
    previous = fresh
    if (added.length && mj?.typesetPromise) await mj.typesetPromise(added)
  }
  window.addEventListener('writing:refresh', () => {
    queue = queue.then(refresh).catch((e) => console.warn('preview', e))
  })
})
