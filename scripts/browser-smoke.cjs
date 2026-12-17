const { chromium } = require('playwright')
const fs = require('node:fs')
const path = require('node:path')

const BASE_URL = (process.env.BASE_URL || 'http://127.0.0.1:8787').replace(/\/$/, '')
const SCREENSHOT_DIR = process.env.SCREENSHOT_DIR || path.resolve('artifacts/screenshots')
const RESULT_FILE = process.env.RESULT_FILE || ''
const TEST_PATH = process.env.TEST_PATH || '/blog/storage-protocols/'
const TEST_QUESTION = process.env.TEST_QUESTION || '外部存储协议讲了什么？'

fs.mkdirSync(SCREENSHOT_DIR, { recursive: true })

function summarizeChatBody(body) {
  if (!body || typeof body !== 'object') return null
  return {
    promptLength: typeof body.prompt === 'string' ? body.prompt.length : 0,
    inputLength: typeof body.input === 'string' ? body.input.length : 0,
    hasSystem: Boolean(body.system),
    historyLength: Array.isArray(body.history) ? body.history.length : 0,
    stream: Boolean(body.stream),
    json: Boolean(body.json)
  }
}

async function blockExternal(context) {
  const allowedHosts = new Set(['127.0.0.1', 'localhost', 'cdn.jsdelivr.net', 't.alcy.cc'])
  await context.route('**/*', (route) => {
    const host = new URL(route.request().url()).hostname
    if (allowedHosts.has(host)) return route.continue()
    return route.abort()
  })
}

;(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_PATH || undefined,
    args: ['--no-sandbox']
  })
  const pageErrors = []
  const consoleErrors = []
  const chatRequests = []
  const retrievalRequests = []
  const screenshots = []

  const context = await browser.newContext({
    viewport: { width: 1280, height: 900 },
    locale: 'zh-CN',
    colorScheme: 'light'
  })
  await blockExternal(context)
  const page = await context.newPage()

  page.on('pageerror', (error) => pageErrors.push(String(error)))
  page.on('console', (message) => {
    if (message.type() !== 'error') return
    consoleErrors.push({ text: message.text(), url: message.location()?.url || '' })
  })
  page.on('request', (request) => {
    const url = request.url()
    if (url.includes('/api/ai/chat')) {
      let body = null
      try {
        body = JSON.parse(request.postData() || 'null')
      } catch {}
      chatRequests.push({ url, body: summarizeChatBody(body) })
    }
    if (url.includes('/pagefind/') || url.includes('/llms-full.txt')) {
      retrievalRequests.push(url)
    }
  })

  await page.goto(`${BASE_URL}${TEST_PATH}`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(
    () => Boolean(customElements.get('post-ai-tools') && customElements.get('ask-blog')),
    null,
    { timeout: 15000 }
  )
  await page.waitForSelector('post-ai-tools [data-act="tldr"]', { state: 'visible' })

  await page.evaluate(() => {
    const out = document.querySelector('post-ai-tools [data-out]')
    window.__tldrMutations = 0
    new MutationObserver(() => {
      window.__tldrMutations += 1
    }).observe(out, { childList: true, characterData: true, subtree: true })
  })

  const chatBeforeTldr = chatRequests.length
  await page.click('post-ai-tools [data-act="tldr"]')
  await page.waitForFunction(
    () => {
      const out = document.querySelector('post-ai-tools [data-out]')
      const badge = document.querySelector('post-ai-tools [data-badge]')
      return (
        out &&
        out.textContent.trim().length > 10 &&
        !out.classList.contains('is-streaming') &&
        badge &&
        !badge.hidden
      )
    },
    null,
    { timeout: 15000 }
  )
  const tldrText = (await page.textContent('post-ai-tools [data-out]')).trim()
  const tldrBadge = (await page.textContent('post-ai-tools [data-badge]')).trim()
  const tldrMutations = await page.evaluate(() => window.__tldrMutations)
  const chatAfterTldr = chatRequests.length

  await page.locator('post-ai-tools').scrollIntoViewIfNeeded()
  const tldrShot = 'post-tools-tldr-light.png'
  await page.locator('post-ai-tools').screenshot({ path: path.join(SCREENSHOT_DIR, tldrShot) })
  screenshots.push(tldrShot)

  await page.click('post-ai-tools [data-act="tldr"]')
  await page.waitForFunction(
    () => {
      const out = document.querySelector('post-ai-tools [data-out]')
      return out && out.textContent.trim().length > 10 && !out.classList.contains('is-streaming')
    },
    null,
    { timeout: 5000 }
  )
  const tldrCachedText = (await page.textContent('post-ai-tools [data-out]')).trim()
  const chatAfterTldrCache = chatRequests.length

  await page.click('post-ai-tools [data-act="ask"]')
  await page.waitForSelector('post-ai-tools [data-input]', { state: 'visible' })
  const chatBeforeAsk = chatRequests.length
  const askInput = page.locator('post-ai-tools [data-input]')
  await askInput.fill('这篇文章主要讲了什么？')
  await page.click('post-ai-tools [data-submit]')
  await page.waitForFunction(
    () => {
      const bubbles = [...document.querySelectorAll('post-ai-tools .pai-msg-assistant .pai-bubble')]
      return (
        bubbles.length === 1 &&
        bubbles[0].textContent.trim().length > 10 &&
        !bubbles[0].classList.contains('is-streaming')
      )
    },
    null,
    { timeout: 15000 }
  )
  const firstAuthorAnswer = (
    await page.textContent('post-ai-tools .pai-msg-assistant .pai-bubble')
  ).trim()

  await askInput.fill('能再具体说说 iSCSI 吗？')
  await page.click('post-ai-tools [data-submit]')
  await page.waitForFunction(
    () => {
      const bubbles = [...document.querySelectorAll('post-ai-tools .pai-msg-assistant .pai-bubble')]
      const input = document.querySelector('post-ai-tools [data-input]')
      return (
        bubbles.length === 2 &&
        bubbles[1].textContent.trim().length > 10 &&
        !bubbles[1].classList.contains('is-streaming') &&
        input &&
        !input.disabled
      )
    },
    null,
    { timeout: 15000 }
  )
  const secondAuthorAnswer = (
    await page.textContent('post-ai-tools .pai-msg-assistant:nth-of-type(2) .pai-bubble')
  ).trim()
  const authorRequests = chatRequests.slice(chatBeforeAsk)

  await page.locator('post-ai-tools').scrollIntoViewIfNeeded()
  const askShot = 'post-tools-ask-light.png'
  await page.locator('post-ai-tools').screenshot({ path: path.join(SCREENSHOT_DIR, askShot) })
  screenshots.push(askShot)

  const retrievalBefore = retrievalRequests.length
  await page.click('.ask-fab')
  await page.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  await page.fill('.ask-input', TEST_QUESTION)
  await page.click('.ask-submit')
  await page.waitForFunction(
    () => {
      const bubble = document.querySelector('.ask-msg-assistant .ask-bubble')
      const sources = document.querySelector('.ask-sources')
      const input = document.querySelector('.ask-input')
      return (
        bubble &&
        bubble.textContent.trim().length > 10 &&
        !bubble.classList.contains('is-streaming') &&
        sources &&
        !sources.hidden &&
        sources.querySelectorAll('a').length > 0 &&
        input &&
        !input.disabled
      )
    },
    null,
    { timeout: 15000 }
  )
  const askAnswer = (await page.textContent('.ask-msg-assistant .ask-bubble')).trim()
  const askBadgeVisible = await page.evaluate(() => {
    const badge = document.querySelector('.ask-badge')
    return Boolean(badge && !badge.hidden)
  })
  const askBadge = (await page.textContent('.ask-badge')).trim()
  const sources = await page.$$eval('.ask-sources a', (links) =>
    links.map((link) => ({
      title: link.textContent.trim(),
      href: link.getAttribute('href'),
      pathname: new URL(link.href).pathname
    }))
  )
  const retrievalUsed = retrievalRequests.slice(retrievalBefore)

  const dialogLightShot = 'ask-blog-dialog-light.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, dialogLightShot) })
  screenshots.push(dialogLightShot)

  await page.evaluate(() => {
    localStorage.setItem('theme', 'dark')
    document.documentElement.classList.add('dark')
  })
  await page.waitForTimeout(200)
  const dialogDarkShot = 'ask-blog-dialog-dark.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, dialogDarkShot) })
  screenshots.push(dialogDarkShot)

  await page.keyboard.press('Escape')
  await page.waitForFunction(() => !document.querySelector('.ask-dialog').open)
  await page.keyboard.press('Control+/')
  await page.waitForFunction(() => document.querySelector('.ask-dialog').open)
  const shortcutOpened = await page.evaluate(() => document.querySelector('.ask-dialog').open)
  await page.click('.ask-close')
  await page.waitForFunction(() => !document.querySelector('.ask-dialog').open)

  const mobileContext = await browser.newContext({
    viewport: { width: 390, height: 844 },
    deviceScaleFactor: 2,
    isMobile: true,
    hasTouch: true,
    locale: 'zh-CN',
    colorScheme: 'light'
  })
  await blockExternal(mobileContext)
  const mobilePage = await mobileContext.newPage()
  mobilePage.on('pageerror', (error) => pageErrors.push(`[mobile] ${error}`))
  mobilePage.on('console', (message) => {
    if (message.type() !== 'error') return
    consoleErrors.push({
      text: `[mobile] ${message.text()}`,
      url: message.location()?.url || ''
    })
  })
  await mobilePage.goto(`${BASE_URL}${TEST_PATH}`, { waitUntil: 'domcontentloaded' })
  await mobilePage.waitForFunction(
    () => Boolean(customElements.get('ask-blog')),
    null,
    { timeout: 15000 }
  )
  await mobilePage.evaluate(() => window.scrollTo(0, 1400))
  await mobilePage.waitForTimeout(700)
  const mobileGeometry = await mobilePage.evaluate(() => {
    const rect = (selector) => {
      const el = document.querySelector(selector)
      if (!el) return null
      const box = el.getBoundingClientRect()
      return { x: box.x, y: box.y, width: box.width, height: box.height }
    }
    const fab = rect('.ask-fab')
    const top = rect('#to-top-btn')
    let overlap = false
    if (fab && top) {
      overlap = !(
        fab.x + fab.width <= top.x ||
        top.x + top.width <= fab.x ||
        fab.y + fab.height <= top.y ||
        top.y + top.height <= fab.y
      )
    }
    return { fab, top, overlap, actionButtonsShown: Boolean(document.querySelector('#action-buttons.show')) }
  })
  await mobilePage.tap('.ask-fab')
  await mobilePage.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  await mobilePage.waitForTimeout(300)
  const mobileDialogBox = await mobilePage.locator('.ask-dialog').boundingBox()
  const mobileDialogFits =
    Boolean(mobileDialogBox) &&
    mobileDialogBox.x >= -0.5 &&
    mobileDialogBox.y >= -0.5 &&
    mobileDialogBox.x + mobileDialogBox.width <= 390.5 &&
    mobileDialogBox.y + mobileDialogBox.height <= 844.5
  const mobileShot = 'mobile-ask-dialog.png'
  await mobilePage.screenshot({ path: path.join(SCREENSHOT_DIR, mobileShot) })
  screenshots.push(mobileShot)

  const baselineErrorPatterns = [/MathJax\.startup\.output\.clearCache is not a function/]
  const baselinePageErrors = pageErrors.filter((entry) =>
    baselineErrorPatterns.some((pattern) => pattern.test(entry))
  )
  const appPageErrors = pageErrors.filter(
    (entry) => !baselineErrorPatterns.some((pattern) => pattern.test(entry))
  )

  const summary = {
    baseUrl: BASE_URL,
    screenshots,
    pageErrors: appPageErrors,
    baselinePageErrors,
    consoleErrors,
    tldr: {
      text: tldrText,
      badge: tldrBadge,
      mutations: tldrMutations,
      apiRequests: chatAfterTldr - chatBeforeTldr,
      cachedSecondClickMatches: tldrCachedText === tldrText,
      cachedSecondClickApiRequests: chatAfterTldrCache - chatAfterTldr
    },
    askAuthor: {
      firstAnswer: firstAuthorAnswer,
      secondAnswer: secondAuthorAnswer,
      apiRequests: authorRequests.map((request) => request.body),
      secondRequestHistoryLength: authorRequests[1]?.body?.historyLength ?? null
    },
    askBlog: {
      answer: askAnswer,
      badge: askBadge,
      badgeVisible: askBadgeVisible,
      sources,
      retrievalRequests: retrievalUsed,
      usedPagefind: retrievalUsed.some((url) => url.includes('/pagefind/')),
      usedLlmsFallback: retrievalUsed.some((url) => url.includes('/llms-full.txt')),
      shortcutOpened
    },
    mobile: {
      geometry: mobileGeometry,
      dialogBox: mobileDialogBox,
      dialogFits: mobileDialogFits
    }
  }

  if (RESULT_FILE) fs.writeFileSync(RESULT_FILE, JSON.stringify(summary, null, 2))
  console.log(JSON.stringify(summary, null, 2))
  await browser.close()

  const unexpectedConsole = consoleErrors.filter(
    (entry) => !/Failed to load resource|net::ERR_/i.test(entry.text)
  )
  if (appPageErrors.length || unexpectedConsole.length) {
    process.exitCode = 1
  }
})().catch((error) => {
  console.error(error)
  process.exit(1)
})
