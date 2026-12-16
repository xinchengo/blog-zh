type MdNode = {
  type: string
  value?: string
  children?: MdNode[]
}

const escapeHtml = (value: string) =>
  value.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

export default function remarkArithmatex() {
  return (tree: MdNode) => {
    const walk = (node: MdNode) => {
      if (!node.children) return
      for (let i = 0; i < node.children.length; i++) {
        const child = node.children[i]
        if (child.type === 'math' && typeof child.value === 'string') {
          node.children[i] = {
            type: 'html',
            value: `<div class="arithmatex">\\[${escapeHtml(child.value.trim())}\\]</div>`
          }
        } else if (child.type === 'inlineMath' && typeof child.value === 'string') {
          node.children[i] = {
            type: 'html',
            value: `<span class="arithmatex">\\(${escapeHtml(child.value)}\\)</span>`
          }
        } else {
          walk(child)
        }
      }
    }
    walk(tree)
  }
}
