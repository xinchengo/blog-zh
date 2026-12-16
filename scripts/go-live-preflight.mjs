#!/usr/bin/env node
// Read-only go-live preflight: inspects local git state, files, env presence and Forgejo access.
// It never writes files, never pushes, never prints tokens/keys, and never creates repositories.
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { execFileSync } from 'node:child_process'

function parseArgs(argv) {
  const args = {
    plugin: process.env.PLUGIN_DIR || '',
    blog: process.env.BLOG_DIR || '',
    netrc: process.env.NETRC_PATH || '',
    forgejoUrl: process.env.FORGEJO_URL || 'https://git.lixinchen.com',
    owner: process.env.FORGEJO_OWNER || '',
    user: process.env.FORGEJO_USER || '',
    strict: false,
    json: false
  }
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i]
    if (arg === '--strict') args.strict = true
    else if (arg === '--json') args.json = true
    else if (arg === '--plugin') args.plugin = argv[++i] || ''
    else if (arg === '--blog') args.blog = argv[++i] || ''
    else if (arg === '--netrc') args.netrc = argv[++i] || ''
    else if (arg === '--forgejo-url') args.forgejoUrl = argv[++i] || args.forgejoUrl
    else if (arg === '--owner') args.owner = argv[++i] || ''
    else if (arg === '--user') args.user = argv[++i] || ''
    else if (arg === '--help' || arg === '-h') {
      console.log(
        'Usage: node scripts/go-live-preflight.mjs [--plugin DIR] [--blog DIR] [--netrc FILE] [--forgejo-url URL] [--owner NAME] [--strict] [--json]'
      )
      process.exit(0)
    }
  }
  return args
}

function readNetrcEntry(file, host) {
  let text
  try {
    const stat = fs.statSync(file)
    text = fs.readFileSync(file, 'utf8')
    const mode = stat.mode & 0o777
    return { exists: true, mode, worldOrGroupReadable: (mode & 0o077) !== 0, text }
  } catch {
    return { exists: false, mode: null, worldOrGroupReadable: false, text: '' }
  }
}

function parseNetrc(text, host) {
  const tokens = text.split(/\s+/).filter(Boolean)
  let inMachine = false
  let login = ''
  let password = ''
  let matched = false
  for (let i = 0; i < tokens.length; i += 1) {
    const token = tokens[i]
    if (token === 'machine') {
      inMachine = tokens[i + 1] === host
      if (inMachine) matched = true
      i += 1
    } else if (token === 'default') {
      inMachine = false
    } else if (inMachine && token === 'login') {
      login = tokens[i + 1] || ''
      i += 1
    } else if (inMachine && token === 'password') {
      password = tokens[i + 1] || ''
      i += 1
    }
  }
  return { matched, login, password }
}

function runGit(dir, args) {
  try {
    return execFileSync('git', ['-C', dir, ...args], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'ignore'],
      timeout: 10000
    }).trim()
  } catch {
    return null
  }
}

function sanitizeUrl(raw) {
  if (!raw) return raw
  try {
    const url = new URL(raw)
    if (url.username || url.password) {
      url.username = ''
      url.password = ''
      return url.toString().replace(/\/$/, '')
    }
    return raw.replace(/\/$/, '')
  } catch {
    return raw
  }
}

function inspectRepo(dir, label, expectedBranch) {
  const out = { label, dir, exists: false, isGit: false, branch: null, clean: null, dirtyFiles: [], origin: null, head: null, hasDevVars: false, remotes: [] }
  if (!dir) return out
  out.exists = fs.existsSync(dir)
  if (!out.exists) return out
  out.hasDevVars = fs.existsSync(path.join(dir, '.dev.vars'))
  const inside = runGit(dir, ['rev-parse', '--is-inside-work-tree'])
  if (inside !== 'true') return out
  out.isGit = true
  out.branch = runGit(dir, ['rev-parse', '--abbrev-ref', 'HEAD'])
  const status = runGit(dir, ['status', '--porcelain'])
  out.dirtyFiles = status ? status.split('\n').filter(Boolean).slice(0, 20) : []
  out.clean = out.dirtyFiles.length === 0
  out.origin = sanitizeUrl(runGit(dir, ['remote', 'get-url', 'origin']) || null)
  out.remotes = (runGit(dir, ['remote']) || '').split('\n').filter(Boolean)
  out.head = runGit(dir, ['log', '-1', '--format=%h %s'])
  if (expectedBranch && out.branch && out.branch !== expectedBranch) {
    out.branchWarning = `expected branch ${expectedBranch}`
  }
  return out
}

function fileChecks(root, names) {
  if (!root) return []
  return names.map((name) => ({ name, exists: fs.existsSync(path.join(root, name)) }))
}

function checkDevVarsPlaceholder(dir) {
  if (!dir) return 'absent'
  const file = path.join(dir, '.dev.vars')
  if (!fs.existsSync(file)) return 'absent'
  try {
    const text = fs.readFileSync(file, 'utf8')
    const match = text.match(/^\s*OPENAI_API_KEY\s*=\s*(.*)$/m)
    if (!match) return 'present-without-OPENAI_API_KEY'
    const value = match[1].trim().replace(/^['"]|['"]$/g, '')
    if (!value) return 'empty-key'
    if (/replace|your-|example|test-local|mock/i.test(value)) return 'placeholder-key'
    return 'non-placeholder-key-set (value hidden)'
  } catch {
    return 'unreadable'
  }
}

async function forgejoFetch(base, token, pathname) {
  const url = `${base.replace(/\/+$/, '')}${pathname}`
  try {
    const response = await fetch(url, {
      method: 'GET',
      headers: {
        Authorization: `token ${token}`,
        Accept: 'application/json'
      },
      signal: AbortSignal.timeout(10000)
    })
    let body = null
    try {
      body = await response.json()
    } catch {}
    return { status: response.status, ok: response.ok, body }
  } catch (error) {
    return { status: 0, ok: false, body: null, error: error instanceof Error ? error.name : 'fetch error' }
  }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const workspace = process.cwd()
  const firstExisting = (candidates) => candidates.find((candidate) => fs.existsSync(candidate))
  const looksLikeBlog =
    fs.existsSync(path.join(workspace, 'wrangler.jsonc')) &&
    fs.existsSync(path.join(workspace, 'worker', 'index.ts'))
  const looksLikePlugin =
    fs.existsSync(path.join(workspace, 'templates', 'astro-pure')) &&
    fs.existsSync(path.join(workspace, 'src', 'ai.config.ts')) &&
    !fs.existsSync(path.join(workspace, 'wrangler.jsonc'))
  const blogDir = args.blog
    ? path.resolve(args.blog)
    : looksLikeBlog
      ? workspace
      : firstExisting([
          path.resolve(workspace, '..', 'final', 'blog-zh'),
          path.resolve(workspace, '..', 'blog-zh'),
          path.resolve(workspace, '..', '..', 'final', 'blog-zh')
        ]) || workspace
  const pluginDir = args.plugin
    ? path.resolve(args.plugin)
    : looksLikePlugin
      ? workspace
      : firstExisting([
          path.resolve(workspace, '..', '..', 'astro-pure-ai'),
          path.resolve(workspace, '..', 'astro-pure-ai'),
          path.resolve(workspace, 'astro-pure-ai')
        ]) || path.resolve(workspace, '..', 'astro-pure-ai')

  const report = {
    readOnly: true,
    forgejoUrl: args.forgejoUrl,
    netrc: {},
    forgejo: {},
    repos: {
      blog: inspectRepo(blogDir, 'blog', 'feat/astro-ai'),
      plugin: inspectRepo(pluginDir, 'plugin', 'main')
    },
    env: {
      CLOUDFLARE_API_TOKEN: Boolean(process.env.CLOUDFLARE_API_TOKEN),
      CLOUDFLARE_ACCOUNT_ID: Boolean(process.env.CLOUDFLARE_ACCOUNT_ID),
      OPENAI_API_KEY: Boolean(process.env.OPENAI_API_KEY),
      FORGEJO_TOKEN: Boolean(process.env.FORGEJO_TOKEN)
    },
    files: {
      blog: fileChecks(blogDir, [
        'wrangler.jsonc',
        'wrangler.staging.jsonc',
        'worker/index.ts',
        '.forgejo/workflows/deploy.yml',
        '.forgejo/workflows/deploy-staging.yml',
        'scripts/worker-unit-test.mjs',
        'scripts/ai-client-unit-test.mjs',
        'scripts/config-unit-test.mjs',
        'scripts/mock-upstream.mjs',
        'docs/AI_GO_LIVE.md'
      ]),
      plugin: fileChecks(pluginDir, [
        'worker/index.ts',
        'src/ai.config.ts',
        'src/scripts/ai.ts',
        'templates/blog-zh/wrangler.staging.jsonc',
        'templates/providers/openrouter.wrangler-vars.jsonc',
        'templates/providers/cloudflare-workers-ai.wrangler-vars.jsonc',
        'docs/GO_LIVE.md'
      ])
    },
    blockers: [],
    warnings: [],
    nextSteps: []
  }

  const host = new URL(args.forgejoUrl).host
  const netrcCandidates = [args.netrc, path.join(os.homedir(), '.netrc'), '/data/.netrc'].filter(Boolean)
  let netrcPath = null
  for (const candidate of netrcCandidates) {
    if (fs.existsSync(candidate)) {
      netrcPath = candidate
      break
    }
  }
  let netrcEntry = { exists: false, mode: null, worldOrGroupReadable: false, text: '' }
  if (netrcPath) {
    netrcEntry = readNetrcEntry(netrcPath, host)
    const parsed = parseNetrc(netrcEntry.text, host)
    report.netrc = {
      path: netrcPath,
      exists: true,
      mode: netrcEntry.mode !== null ? `0${netrcEntry.mode.toString(8)}` : null,
      permissionsTooOpen: netrcEntry.worldOrGroupReadable,
      machineMatched: parsed.matched,
      login: parsed.login || null,
      passwordPresent: Boolean(parsed.password)
    }
    if (netrcEntry.worldOrGroupReadable) {
      report.warnings.push(`netrc permissions are too open (${report.netrc.mode}); run chmod 600 ${netrcPath}`)
    }
    if (!parsed.matched || !parsed.password) {
      report.warnings.push(`netrc has no credentials for ${host}`)
    }
  } else {
    report.netrc = { path: null, exists: false, machineMatched: false, passwordPresent: false }
    report.warnings.push('no .netrc found; git push / Forgejo API will need another credential source')
  }

  const tokenForApi =
    (netrcPath && parseNetrc(netrcEntry.text, host).password) || process.env.FORGEJO_TOKEN || ''

  if (tokenForApi) {
    const me = await forgejoFetch(args.forgejoUrl, tokenForApi, '/api/v1/user')
    report.forgejo.user = { status: me.status, ok: me.ok, login: me.ok && me.body?.login ? me.body.login : null }
    const owner = args.owner || me.body?.login || args.user || 'xinchengo'
    const reposProbe = await forgejoFetch(args.forgejoUrl, tokenForApi, `/api/v1/users/${encodeURIComponent(owner)}/repos?limit=50`)
    let publicOnly = false
    if (reposProbe.status === 403 && reposProbe.body && typeof reposProbe.body.message === 'string') {
      publicOnly = /public users/i.test(reposProbe.body.message)
    }
    report.forgejo.reposProbe = {
      status: reposProbe.status,
      ok: reposProbe.ok,
      publicOnlyScope: publicOnly
    }
    if (publicOnly) {
      report.blockers.push('Forgejo token scope is limited to public users; need read:repository + write:repository for private blog-zh and new repo push')
    } else if (!reposProbe.ok) {
      report.warnings.push(`Forgejo list-repos probe returned HTTP ${reposProbe.status}; verify token permissions manually`)
    }

    for (const repo of ['blog-zh', 'astro-pure-ai']) {
      const info = await forgejoFetch(
        args.forgejoUrl,
        tokenForApi,
        `/api/v1/repos/${encodeURIComponent(owner)}/${repo}`
      )
      const entry = {
        status: info.status,
        exists: info.ok,
        private: info.ok ? Boolean(info.body?.private) : null,
        canPush: info.ok ? Boolean(info.body?.permissions?.push) : false,
        canPull: info.ok ? Boolean(info.body?.permissions?.pull) : false
      }
      report.forgejo[repo] = entry
      if (repo === 'blog-zh') {
        if (!info.ok) report.blockers.push(`private repo blog-zh is not readable via API (HTTP ${info.status})`)
        else if (!entry.canPush) report.warnings.push('Forgejo blog-zh repo is readable but API reports no push permission')
      }
      if (repo === 'astro-pure-ai') {
        if (!info.ok) {
          report.warnings.push(`remote repo ${owner}/astro-pure-ai is not accessible/does not exist yet (HTTP ${info.status}); create it before pushing plugin main`)
        } else if (!entry.canPush) {
          report.blockers.push(`remote repo ${owner}/astro-pure-ai exists but has no push permission for this token`)
        }
      }
    }
  } else {
    report.forgejo.user = { status: 0, ok: false, login: null }
    report.blockers.push('no Forgejo token available from netrc or FORGEJO_TOKEN env; API permission checks skipped')
  }

  const { blog, plugin } = report.repos
  if (!blog.exists) report.blockers.push(`blog directory not found: ${blogDir}`)
  else if (!blog.isGit) report.warnings.push(`blog directory is not a git repository: ${blogDir}`)
  else {
    if (blog.branchWarning) report.blockers.push(`blog repo ${blog.branchWarning} (must stay on feat/astro-ai; never touch main)`)
    if (blog.clean === false) report.warnings.push(`blog repo has uncommitted changes: ${blog.dirtyFiles.join(', ')}`)
    if (blog.hasDevVars) {
      report.warnings.push(`blog repo contains .dev.vars (${checkDevVarsPlaceholder(blogDir)}); ensure it is ignored and never committed`)
    }
  }
  if (!plugin.exists) report.warnings.push(`plugin directory not found: ${pluginDir}`)
  else if (!plugin.isGit) report.warnings.push(`plugin directory is not a git repository: ${pluginDir}`)
  else {
    if (plugin.branchWarning) report.warnings.push(`plugin repo ${plugin.branchWarning}`)
    if (plugin.clean === false) report.warnings.push(`plugin repo has uncommitted changes: ${plugin.dirtyFiles.join(', ')}`)
    if (!plugin.remotes.length) report.warnings.push('plugin repo has no git remote yet; add origin after creating astro-pure-ai on Forgejo')
  }

  for (const check of report.files.blog) {
    if (!check.exists) report.warnings.push(`blog file missing: ${check.name}`)
  }
  for (const check of report.files.plugin) {
    if (!check.exists) report.warnings.push(`plugin file missing: ${check.name}`)
  }
  if (!report.env.CLOUDFLARE_API_TOKEN) {
    report.warnings.push('CLOUDFLARE_API_TOKEN is not set in this shell (fine for preflight; required for local deploy / Forgejo CI repo secret)')
  }
  if (!report.env.CLOUDFLARE_ACCOUNT_ID) {
    report.warnings.push('CLOUDFLARE_ACCOUNT_ID is not set in this shell (workflows currently inline the account id)')
  }
  if (!report.env.OPENAI_API_KEY) {
    report.warnings.push('OPENAI_API_KEY is not set in this shell (set it later via wrangler secret put, never commit it)')
  }

  report.nextSteps = [
    'If blockers exist, update Forgejo token to read:repository + write:repository and chmod 600 ~/.netrc, then rerun preflight.',
    'Create Forgejo repo xinchengo/astro-pure-ai (web or API), then push plugin main from ' + pluginDir + '.',
    'Fetch origin in ' + blogDir + ', verify/rebase feat/astro-ai onto origin/main (never touch main), then push origin feat/astro-ai.',
    'Deploy staging: npx wrangler@4 deploy --config wrangler.staging.jsonc (or let deploy-staging.yml run).',
    'Put staging secret: npx wrangler@4 secret put OPENAI_API_KEY --config wrangler.staging.jsonc, then verify /api/ai/health and SSE on staging.',
    'Only after explicit approval: sync vars to wrangler.jsonc, put production secret, merge feat/astro-ai to main, verify https://al7ex.top/api/ai/health.'
  ]

  if (args.json) {
    console.log(JSON.stringify(report, null, 2))
  } else {
    console.log('astro-pure-ai go-live preflight (read-only)')
    console.log(`Forgejo: ${args.forgejoUrl}`)
    const netrcStatus = report.netrc.exists
      ? `path=${report.netrc.path} mode=${report.netrc.mode} machine=${report.netrc.machineMatched} password=${report.netrc.passwordPresent}`
      : 'not found'
    console.log(`netrc: ${netrcStatus}`)
    console.log(
      `Forgejo user: ${report.forgejo.user?.ok ? 'OK (' + report.forgejo.user.login + ')' : 'unavailable'} | list repos: HTTP ${report.forgejo.reposProbe?.status ?? 'n/a'}${report.forgejo.reposProbe?.publicOnlyScope ? ' (public-only scope)' : ''}`
    )
    for (const name of ['blog-zh', 'astro-pure-ai']) {
      const info = report.forgejo[name]
      if (!info) continue
      console.log(
        `repo ${name}: HTTP ${info.status}${info.exists ? ` private=${info.private} push=${info.canPush}` : ' (not accessible/not created)'}`
      )
    }
    for (const key of ['blog', 'plugin']) {
      const repo = report.repos[key]
      if (!repo.exists) {
        console.log(`${key} repo: missing (${repo.dir})`)
        continue
      }
      console.log(
        `${key} repo: ${repo.isGit ? `branch=${repo.branch} clean=${repo.clean} head=${repo.head || 'n/a'} origin=${repo.origin || '(none)'}` : 'not a git repo'}`
      )
    }
    console.log(
      `env presence: CLOUDFLARE_API_TOKEN=${report.env.CLOUDFLARE_API_TOKEN ? 'set' : 'unset'} CLOUDFLARE_ACCOUNT_ID=${report.env.CLOUDFLARE_ACCOUNT_ID ? 'set' : 'unset'} OPENAI_API_KEY=${report.env.OPENAI_API_KEY ? 'set' : 'unset'}`
    )
    if (report.blockers.length) {
      console.log('BLOCKERS:')
      for (const item of report.blockers) console.log(`  - ${item}`)
    }
    if (report.warnings.length) {
      console.log('WARNINGS:')
      for (const item of report.warnings) console.log(`  - ${item}`)
    }
    console.log('NEXT STEPS:')
    for (const item of report.nextSteps) console.log(`  - ${item}`)
    console.log(`Summary: ${report.blockers.length} blocker(s), ${report.warnings.length} warning(s)`)
  }

  if (args.strict && report.blockers.length) process.exitCode = 1
}

main().catch((error) => {
  console.error('preflight failed:', error instanceof Error ? error.message : 'unknown error')
  process.exitCode = 2
})
