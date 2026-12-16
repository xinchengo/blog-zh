import { visit } from 'unist-util-visit'

const DEFAULT_TITLES: Record<string, string> = {
  note: '注意',
  tip: '提示',
  caution: '警告',
  danger: '危险',
  info: '信息',
  warning: '警告',
  details: '详情'
}

const ALIASES: Record<string, string> = {
  info: 'note',
  warning: 'caution',
  collapse: 'details'
}

const ADMONITION_TYPES = new Set(['note', 'tip', 'caution', 'danger'])

export default function remarkAdmonitions() {
  return (tree: any) => {
    visit(tree, (node: any) => {
      if (node.type !== 'containerDirective') return
      const rawName = String(node.name || '').toLowerCase()
      const name = ALIASES[rawName] || rawName
      if (name !== 'details' && !ADMONITION_TYPES.has(name)) return

      const title = node.attributes?.title ? String(node.attributes.title) : (DEFAULT_TITLES[rawName] || rawName)
      const isDetails = name === 'details'
      const isOpen = node.attributes?.open !== undefined

      node.data = {
        ...node.data,
        hName: isDetails ? 'details' : 'div',
        hProperties: {
          ...(isDetails && isOpen ? { open: true } : {}),
          className: ['admonition', `admonition-${name}`]
        }
      }

      node.children.unshift({
        type: 'paragraph',
        data: {
          hName: isDetails ? 'summary' : 'p',
          hProperties: { className: ['admonition-title'] }
        },
        children: [{ type: 'text', value: title }]
      })
    })
  }
}
