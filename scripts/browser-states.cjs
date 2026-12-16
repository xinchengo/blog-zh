const { chromium } = require('playwright')
const fs = require('node:fs')
const path = require('node:path')

const BASE_URL = (process.env.BASE_URL || 'http://127.0.0.1:8788').replace(/\/$/, '')
const SCREENSHOT_DIR = process.env.SCREENSHOT_DIR || path.resolve('artifacts/screenshots')
const RESULT_FILE = process.env.RESULT_FILE || ''
const TEST_PATH = process.env.TEST_PATH || '/blog/storage-protocols/'

fs.mkdirSync(SCREENSHOT_DIR, { recursive: true })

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
    if (!request.url().includes('/api/ai/chat')) return
    let body = null
    try {
      body = JSON.parse(request.postData() || 'null')
    } catch {}
    chatRequests.push({
      url: request.url(),
      prompt: typeof body?.prompt === 'string' ? body.prompt : '',
      stream: Boolean(body?.stream),
      historyLength: Array.isArray(body?.history) ? body.history.length : 0
    })
  })

  await page.goto(`${BASE_URL}${TEST_PATH}`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(
    () => Boolean(customElements.get('post-ai-tools') && customElements.get('ask-blog')),
    null,
    { timeout: 15000 }
  )

  // 1) PostAiTools: upstream error -> retry succeeds without duplicating the user message.
  await page.click('post-ai-tools [data-act="ask"]')
  await page.waitForSelector('post-ai-tools [data-input]', { state: 'visible' })
  const retryPrompt = '__force_fail_once__ 这篇文章主要讲了什么？'
  await page.fill('post-ai-tools [data-input]', retryPrompt)
  await page.click('post-ai-tools [data-submit]')
  await page.waitForFunction(
    () => {
      const retry = document.querySelector('post-ai-tools [data-retry]')
      const status = document.querySelector('post-ai-tools [data-status]')
      return (
        retry &&
        !retry.hidden &&
        status &&
        status.classList.contains('is-error') &&
        status.textContent.includes('AI 服务返回了错误')
      )
    },
    null,
    { timeout: 15000 }
  )
  const postFailureState = await page.evaluate(() => ({
    userBubbles: document.querySelectorAll('post-ai-tools .pai-msg-user .pai-bubble').length,
    assistantBubbles: document.querySelectorAll('post-ai-tools .pai-msg-assistant .pai-bubble').length,
    status: document.querySelector('post-ai-tools [data-status]')?.textContent.trim() || '',
    retryVisible: !document.querySelector('post-ai-tools [data-retry]')?.hidden,
    stopVisible: !document.querySelector('post-ai-tools [data-stop]')?.hidden
  }))
  const postErrorShot = 'post-tools-error-retry-light.png'
  await page.locator('post-ai-tools').screenshot({ path: path.join(SCREENSHOT_DIR, postErrorShot) })
  screenshots.push(postErrorShot)

  const requestsBeforePostRetry = chatRequests.length
  await page.click('post-ai-tools [data-retry]')
  await page.waitForFunction(
    () => {
      const bubbles = [...document.querySelectorAll('post-ai-tools .pai-msg-assistant .pai-bubble')]
      const status = document.querySelector('post-ai-tools [data-status]')
      const retry = document.querySelector('post-ai-tools [data-retry]')
      return (
        bubbles.length === 1 &&
        bubbles[0].textContent.trim().length > 5 &&
        !bubbles[0].classList.contains('is-streaming') &&
        status &&
        status.textContent.trim() === '' &&
        retry &&
        retry.hidden
      )
    },
    null,
    { timeout: 15000 }
  )
  const postRetryState = await page.evaluate(() => ({
    userBubbles: document.querySelectorAll('post-ai-tools .pai-msg-user .pai-bubble').length,
    assistantBubbles: document.querySelectorAll('post-ai-tools .pai-msg-assistant .pai-bubble').length,
    answer: (document.querySelector('post-ai-tools .pai-msg-assistant .pai-bubble')?.textContent || '').trim(),
    status: document.querySelector('post-ai-tools [data-status]')?.textContent.trim() || '',
    retryHidden: document.querySelector('post-ai-tools [data-retry]')?.hidden
  }))
  const postRetryRequests = chatRequests.slice(requestsBeforePostRetry)

  // 2) AskBlog: stop mid-stream -> retry succeeds without duplicating the user message.
  await page.click('.ask-fab')
  await page.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  const stopPrompt = '__force_slow_once__ 外部存储协议讲了什么？'
  await page.fill('.ask-input', stopPrompt)
  await page.click('.ask-submit')
  await page.waitForFunction(
    () => {
      const bubble = document.querySelector('.ask-msg-assistant .ask-bubble')
      const stop = document.querySelector('.ask-dialog [data-stop]')
      return bubble && bubble.textContent.trim().length > 0 && stop && !stop.hidden
    },
    null,
    { timeout: 15000 }
  )
  await page.click('.ask-dialog [data-stop]')
  await page.waitForFunction(
    () => {
      const status = document.querySelector('.ask-status')
      const retry = document.querySelector('.ask-dialog [data-retry]')
      const streaming = document.querySelector('.ask-msg-assistant .ask-bubble.is-streaming')
      return (
        status &&
        status.textContent.trim() === '已停止。' &&
        retry &&
        !retry.hidden &&
        !streaming
      )
    },
    null,
    { timeout: 10000 }
  )
  const askStoppedState = await page.evaluate(() => ({
    userBubbles: document.querySelectorAll('.ask-msg-user .ask-bubble').length,
    assistantBubbles: document.querySelectorAll('.ask-msg-assistant .ask-bubble').length,
    partial: (document.querySelector('.ask-msg-assistant .ask-bubble')?.textContent || '').trim(),
    status: document.querySelector('.ask-status')?.textContent.trim() || '',
    retryVisible: !document.querySelector('.ask-dialog [data-retry]')?.hidden,
    stopVisible: !document.querySelector('.ask-dialog [data-stop]')?.hidden,
    inputDisabled: Boolean(document.querySelector('.ask-input')?.disabled)
  }))
  const askStoppedShot = 'ask-blog-stopped-retry-light.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, askStoppedShot) })
  screenshots.push(askStoppedShot)

  const requestsBeforeAskRetry = chatRequests.length
  await page.click('.ask-dialog [data-retry]')
  await page.waitForFunction(
    () => {
      const bubbles = [...document.querySelectorAll('.ask-msg-assistant .ask-bubble')]
      const status = document.querySelector('.ask-status')
      const retry = document.querySelector('.ask-dialog [data-retry]')
      const sources = document.querySelector('.ask-sources')
      return (
        bubbles.length === 1 &&
        bubbles[0].textContent.trim().length > 5 &&
        !bubbles[0].classList.contains('is-streaming') &&
        status &&
        status.textContent.trim() === '' &&
        retry &&
        retry.hidden &&
        sources &&
        !sources.hidden
      )
    },
    null,
    { timeout: 15000 }
  )
  const askRetryState = await page.evaluate(() => ({
    userBubbles: document.querySelectorAll('.ask-msg-user .ask-bubble').length,
    assistantBubbles: document.querySelectorAll('.ask-msg-assistant .ask-bubble').length,
    answer: (document.querySelector('.ask-msg-assistant .ask-bubble')?.textContent || '').trim(),
    status: document.querySelector('.ask-status')?.textContent.trim() || '',
    retryHidden: document.querySelector('.ask-dialog [data-retry]')?.hidden,
    sourcesVisible: !document.querySelector('.ask-sources')?.hidden
  }))
  const askRetryRequests = chatRequests.slice(requestsBeforeAskRetry)
  const askSuccessShot = 'ask-blog-retry-success-light.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, askSuccessShot) })
  screenshots.push(askSuccessShot)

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
    postToolsRetry: {
      prompt: retryPrompt,
      failure: postFailureState,
      retry: postRetryState,
      retryRequests: postRetryRequests,
      userNotDuplicated: postRetryState.userBubbles === 1,
      assistantCountOk:
        postFailureState.assistantBubbles === 0 && postRetryState.assistantBubbles === 1
    },
    askBlogStopRetry: {
      prompt: stopPrompt,
      stopped: askStoppedState,
      retry: askRetryState,
      retryRequests: askRetryRequests,
      userNotDuplicated:
        askStoppedState.userBubbles === 1 && askRetryState.userBubbles === 1,
      assistantCountOk:
        askStoppedState.assistantBubbles === 1 && askRetryState.assistantBubbles === 1,
      partialPreserved: askStoppedState.partial.length > 0,
      retrySucceeded: askRetryState.answer.includes('模拟上游')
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
