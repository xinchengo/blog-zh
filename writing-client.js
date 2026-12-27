document.addEventListener('readystatechange', () => {
  if (document.readyState !== 'interactive') return
  const root = document.querySelector('article #content')
  if (!root || !location.pathname.startsWith('/blog/')) return
  const keys = (node) =>
    Array.from(node.children, (child) => child.outerHTML.replace(/ medium-zoom-image(?=")/g, ''))
  const hasMath = (node) => node.matches?.('.arithmatex') || !!node.querySelector?.('.arithmatex')
  const errorSelector = '[data-mjx-error],[data-mml-node="merror"],.mjx-output-error'
  const hasMathError = (node) =>
    node.matches?.(errorSelector) || !!node.querySelector?.(errorSelector)
  const touchesLabels = (html) => /\\(?:label|tag|eqref|ref)\b/.test(html)
  let previous = keys(root)
  let queue = Promise.resolve()
  async function typesetAllMath(mj) {
    const mathBlocks = Array.from(root.children).filter(hasMath)
    mj?.texReset?.()
    mj?.startup?.output?.clearCache?.()
    if (mathBlocks.length && mj?.typesetPromise) await mj.typesetPromise(mathBlocks)
  }
  async function rebuildMath(mj, freshChildren, clear = true) {
    if (clear) mj?.typesetClear?.(Array.from(root.children))
    for (let i = 0; i < freshChildren.length; i++) {
      if (!hasMath(freshChildren[i])) continue
      root.replaceChild(freshChildren[i].cloneNode(true), root.children[i])
    }
    await typesetAllMath(mj)
  }
  async function refresh() {
    const response = await fetch(location.href, { cache: 'no-store' })
    if (!response.ok) throw Error('Preview unavailable')
    const doc = new DOMParser().parseFromString(await response.text(), 'text/html')
    const next = doc.querySelector('article #content')
    if (!next) return
    const freshChildren = Array.from(next.children)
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
    const currentChildren = Array.from(root.children)
    if (currentChildren.length !== previous.length) throw Error('Unexpected content structure')
    const old = currentChildren.slice(start, previous.length - end)
    const added = freshChildren.slice(start, fresh.length - end).map((node) => node.cloneNode(true))
    const anchor = currentChildren[previous.length - end] || null
    const mathRebuild = [
      ...previous.slice(start, previous.length - end),
      ...fresh.slice(start, fresh.length - end)
    ].some(touchesLabels)
    const mj = window.MathJax
    await mj?.startup?.promise
    if (mathRebuild) mj?.typesetClear?.(currentChildren)
    else if (old.length) mj?.typesetClear?.(old)
    old.forEach((n) => n.remove())
    for (const node of added) root.insertBefore(node, anchor)
    previous = fresh
    if (mathRebuild) {
      await rebuildMath(mj, freshChildren, false)
    } else if (added.length && mj?.typesetPromise) {
      await mj.typesetPromise(added)
      if (added.some(hasMathError)) await rebuildMath(mj, freshChildren)
    }
  }
  window.addEventListener('writing:refresh', () => {
    queue = queue.then(refresh).catch((e) => console.warn('preview', e))
  })
})
