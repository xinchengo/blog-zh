const { chromium } = require('playwright')
const assert = require('node:assert/strict')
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

async function waitActive(page, selector) {
  await page.waitForFunction(
    (sel) => {
      const el = document.querySelector(sel)
      return Boolean(el && document.activeElement === el)
    },
    selector,
    { timeout: 5000 }
  )
}

function allDurationsZero(value) {
  return String(value || '')
    .split(',')
    .map((part) => part.trim())
    .every((part) => part === '0s' || part === '0ms')
}

async function measureContrast(page, selector) {
  return await page.evaluate((sel) => {
    const canvas = document.createElement('canvas')
    canvas.width = 1
    canvas.height = 1
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    const parse = (color) => {
      if (!color || color === 'transparent') return [0, 0, 0, 0]
      const text = String(color).trim()
      const srgb = /^color\(srgb\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)(?:\s*\/\s*([-\d.]+))?\)$/.exec(
        text
      )
      if (srgb) {
        return [
          Number(srgb[1]) * 255,
          Number(srgb[2]) * 255,
          Number(srgb[3]) * 255,
          srgb[4] === undefined ? 255 : Number(srgb[4]) * 255
        ]
      }
      const rgb = /^rgba?\(([^)]+)\)$/.exec(text)
      if (rgb) {
        const parts = rgb[1]
          .split(/[\s,/]+/)
          .filter(Boolean)
          .map((part) => Number(part))
        const alpha = parts.length > 3 ? Math.round(parts[3] * 255) : 255
        return [parts[0], parts[1], parts[2], alpha]
      }
      ctx.clearRect(0, 0, 1, 1)
      ctx.fillStyle = '#000'
      ctx.fillStyle = text
      ctx.fillRect(0, 0, 1, 1)
      return [...ctx.getImageData(0, 0, 1, 1).data]
    }
    const composite = (bottom, top) => {
      const bgA = bottom[3] / 255
      const fgA = top[3] / 255
      const outA = fgA + bgA * (1 - fgA)
      if (outA <= 0) return [0, 0, 0, 0]
      const channel = (index) =>
        (top[index] * fgA + bottom[index] * bgA * (1 - fgA)) / outA
      return [channel(0), channel(1), channel(2), outA * 255]
    }
    const effectiveBackground = (element) => {
      const layers = []
      let node = element
      while (node) {
        const layer = parse(getComputedStyle(node).backgroundColor)
        if (layer[3] > 0) {
          layers.push(layer)
          if (layer[3] >= 254.5) break
        }
        node = node.parentElement
      }
      let base = [255, 255, 255, 255]
      for (let i = layers.length - 1; i >= 0; i -= 1) base = composite(base, layers[i])
      return base
    }
    const luminance = (rgba) => {
      const channel = (value) => {
        const v = value / 255
        return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4)
      }
      return 0.2126 * channel(rgba[0]) + 0.7152 * channel(rgba[1]) + 0.0722 * channel(rgba[2])
    }
    const ratio = (a, b) => {
      const la = luminance(a)
      const lb = luminance(b)
      return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05)
    }
    const element = document.querySelector(sel)
    if (!element) return null
    const color = getComputedStyle(element).color
    const background = effectiveBackground(element)
    const foreground = composite(background, parse(color))
    const value = ratio(foreground, background)
    const fmt = (rgba) => `rgba(${Math.round(rgba[0])}, ${Math.round(rgba[1])}, ${Math.round(rgba[2])}, ${(
      rgba[3] / 255
    ).toFixed(2)})`
    return {
      selector: sel,
      color,
      background: fmt(background),
      ratio: Number(value.toFixed(2))
    }
  }, selector)
}

;(async () => {
  const browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_PATH || undefined,
    args: ['--no-sandbox']
  })
  const pageErrors = []
  const consoleErrors = []
  const screenshots = []
  const contrastResults = {}

  const trackPage = (page, prefix = '') => {
    page.on('pageerror', (error) => pageErrors.push(prefix ? `[${prefix}] ${error}` : String(error)))
    page.on('console', (message) => {
      if (message.type() !== 'error') return
      consoleErrors.push({
        text: prefix ? `[${prefix}] ${message.text()}` : message.text(),
        url: message.location()?.url || ''
      })
    })
  }

  const checkContrast = async (page, selector, label, min = 4.5) => {
    const result = await measureContrast(page, selector)
    assert.ok(result, `missing element for contrast: ${label} (${selector})`)
    contrastResults[label] = result
    assert.ok(
      result.ratio >= min,
      `${label} contrast ${result.ratio} < ${min} (${result.color} on ${result.background})`
    )
  }

  const context = await browser.newContext({
    viewport: { width: 1280, height: 900 },
    locale: 'zh-CN',
    colorScheme: 'light'
  })
  await blockExternal(context)
  const page = await context.newPage()
  trackPage(page)

  await page.goto(`${BASE_URL}${TEST_PATH}`, { waitUntil: 'domcontentloaded' })
  await page.waitForFunction(
    () => Boolean(customElements.get('ask-blog') && customElements.get('post-ai-tools')),
    null,
    { timeout: 15000 }
  )

  // AskBlog dialog: semantics, initial focus, focus trap, Esc and focus restore.
  await page.locator('.ask-fab').focus()
  await page.locator('.ask-fab').click()
  await page.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  await waitActive(page, '.ask-input')
  const dialogA11y = await page.evaluate(() => {
    const dialog = document.querySelector('.ask-dialog')
    const msgs = document.querySelector('.ask-msgs')
    const status = document.querySelector('.ask-status')
    const stop = document.querySelector('.ask-dialog [data-stop]')
    const retry = document.querySelector('.ask-dialog [data-retry]')
    return {
      tag: dialog.tagName,
      modal: dialog.matches(':modal'),
      labelledby: dialog.getAttribute('aria-labelledby'),
      describedby: dialog.getAttribute('aria-describedby'),
      hintId: document.querySelector('.ask-hint')?.id,
      msgsRole: msgs.getAttribute('role'),
      msgsLive: msgs.getAttribute('aria-live'),
      msgsBusy: msgs.getAttribute('aria-busy'),
      statusRole: status.getAttribute('role'),
      statusLive: status.getAttribute('aria-live'),
      stopHidden: stop.hidden,
      stopDisabled: stop.disabled,
      retryHidden: retry.hidden,
      retryDisabled: retry.disabled,
      fabShortcuts: document.querySelector('.ask-fab').getAttribute('aria-keyshortcuts'),
      fabControls: document.querySelector('.ask-fab').getAttribute('aria-controls')
    }
  })
  assert.equal(dialogA11y.tag, 'DIALOG')
  assert.equal(dialogA11y.modal, true)
  assert.equal(dialogA11y.labelledby, 'ask-dialog-title')
  assert.equal(dialogA11y.describedby, 'ask-dialog-hint')
  assert.equal(dialogA11y.hintId, 'ask-dialog-hint')
  assert.equal(dialogA11y.msgsRole, 'log')
  assert.equal(dialogA11y.msgsLive, 'polite')
  assert.equal(dialogA11y.msgsBusy, 'false')
  assert.equal(dialogA11y.statusRole, 'status')
  assert.equal(dialogA11y.statusLive, 'polite')
  assert.equal(dialogA11y.stopHidden, true)
  assert.equal(dialogA11y.stopDisabled, true)
  assert.equal(dialogA11y.retryHidden, true)
  assert.equal(dialogA11y.retryDisabled, true)
  assert.ok(dialogA11y.fabShortcuts.includes('Control+/'))
  assert.ok(dialogA11y.fabShortcuts.includes('Meta+/'))
  assert.equal(dialogA11y.fabControls, 'ask-dialog')

  await page.locator('.ask-dialog [data-close]').focus()
  await page.keyboard.press('Shift+Tab')
  const trapBack = await page.evaluate(() => ({
    className: document.activeElement?.className || '',
    inside: Boolean(document.activeElement?.closest('.ask-dialog'))
  }))
  assert.equal(trapBack.inside, true)
  assert.ok(trapBack.className.includes('ask-submit'))
  await page.keyboard.press('Tab')
  const trapForward = await page.evaluate(() => ({
    className: document.activeElement?.className || '',
    inside: Boolean(document.activeElement?.closest('.ask-dialog'))
  }))
  assert.equal(trapForward.inside, true)
  assert.ok(trapForward.className.includes('ask-close'))

  await page.keyboard.press('Escape')
  await page.waitForFunction(() => !document.querySelector('.ask-dialog').open)
  await waitActive(page, '.ask-fab')

  // Ctrl+/ opens, close button restores focus to the previously focused trigger.
  const tldrTrigger = 'post-ai-tools [data-act="tldr"]'
  await page.locator(tldrTrigger).focus()
  await page.keyboard.press('Control+/')
  await page.waitForFunction(() => document.querySelector('.ask-dialog').open)
  await waitActive(page, '.ask-input')
  await page.locator('.ask-dialog [data-close]').click()
  await page.waitForFunction(() => !document.querySelector('.ask-dialog').open)
  await waitActive(page, tldrTrigger)

  // AskBlog streaming: aria-busy, stop/retry disabled state, keyboard focus, Escape close.
  await page.locator('.ask-fab').click()
  await page.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  await waitActive(page, '.ask-input')
  if (await page.locator('.ask-dialog [data-reset]').isVisible().catch(() => false)) {
    await page.locator('.ask-dialog [data-reset]').click()
  }
  await page.fill('.ask-input', '__force_slow__ 外部存储协议讲了什么？')
  await page.click('.ask-submit')
  await page.waitForFunction(() => {
    const msgs = document.querySelector('.ask-msgs')
    const stop = document.querySelector('.ask-dialog [data-stop]')
    const retry = document.querySelector('.ask-dialog [data-retry]')
    return (
      msgs?.getAttribute('aria-busy') === 'true' &&
      stop &&
      !stop.hidden &&
      !stop.disabled &&
      retry &&
      retry.hidden &&
      retry.disabled
    )
  })
  await waitActive(page, '.ask-dialog [data-stop]')
  await page.waitForFunction(
    () => document.querySelector('.ask-msg-assistant .ask-bubble')?.textContent.trim().length > 0,
    null,
    { timeout: 15000 }
  )
  const askDuring = await page.evaluate(() => ({
    msgsBusy: document.querySelector('.ask-msgs').getAttribute('aria-busy'),
    msgsLive: document.querySelector('.ask-msgs').getAttribute('aria-live'),
    stopDisabled: document.querySelector('.ask-dialog [data-stop]').disabled,
    retryDisabled: document.querySelector('.ask-dialog [data-retry]').disabled,
    inputDisabled: document.querySelector('.ask-input').disabled,
    activeStop: document.activeElement === document.querySelector('.ask-dialog [data-stop]')
  }))
  assert.equal(askDuring.msgsBusy, 'true')
  assert.equal(askDuring.stopDisabled, false)
  assert.equal(askDuring.retryDisabled, true)
  assert.equal(askDuring.inputDisabled, true)
  assert.equal(askDuring.activeStop, true)

  await page.keyboard.press('Enter')
  await page.waitForFunction(() => {
    const status = document.querySelector('.ask-status')
    const stop = document.querySelector('.ask-dialog [data-stop]')
    const retry = document.querySelector('.ask-dialog [data-retry]')
    const msgs = document.querySelector('.ask-msgs')
    const streaming = document.querySelector('.ask-msg-assistant .ask-bubble.is-streaming')
    return (
      status?.textContent.trim() === '已停止。' &&
      stop &&
      stop.hidden &&
      stop.disabled &&
      retry &&
      !retry.hidden &&
      !retry.disabled &&
      !streaming &&
      msgs?.getAttribute('aria-busy') === 'false'
    )
  })
  await waitActive(page, '.ask-dialog [data-retry]')
  const askStopped = await page.evaluate(() => ({
    partial: (document.querySelector('.ask-msg-assistant .ask-bubble')?.textContent || '').trim(),
    activeRetry: document.activeElement === document.querySelector('.ask-dialog [data-retry]'),
    retryDisabled: document.querySelector('.ask-dialog [data-retry]').disabled,
    msgsBusy: document.querySelector('.ask-msgs').getAttribute('aria-busy')
  }))
  assert.ok(askStopped.partial.length > 0)
  assert.equal(askStopped.activeRetry, true)
  assert.equal(askStopped.retryDisabled, false)
  assert.equal(askStopped.msgsBusy, 'false')

  await page.keyboard.press('Enter')
  await page.waitForFunction(() => {
    const msgs = document.querySelector('.ask-msgs')
    const stop = document.querySelector('.ask-dialog [data-stop]')
    const retry = document.querySelector('.ask-dialog [data-retry]')
    return (
      msgs?.getAttribute('aria-busy') === 'true' &&
      stop &&
      !stop.hidden &&
      !stop.disabled &&
      retry &&
      retry.hidden &&
      retry.disabled
    )
  })
  await waitActive(page, '.ask-dialog [data-stop]')
  await page.keyboard.press('Escape')
  await page.waitForFunction(() => !document.querySelector('.ask-dialog').open)
  await waitActive(page, '.ask-fab')
  await page.waitForFunction(
    () => document.querySelector('.ask-msgs')?.getAttribute('aria-busy') === 'false'
  )

  // AskBlog error state + light/dark contrast.
  await page.locator('.ask-fab').click()
  await page.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  await waitActive(page, '.ask-input')
  if (await page.locator('.ask-dialog [data-reset]').isVisible().catch(() => false)) {
    await page.locator('.ask-dialog [data-reset]').click()
  }
  await page.fill('.ask-input', '__force_500__ 外部存储协议讲了什么？')
  await page.click('.ask-submit')
  await page.waitForFunction(
    () => {
      const status = document.querySelector('.ask-status')
      const retry = document.querySelector('.ask-dialog [data-retry]')
      const msgs = document.querySelector('.ask-msgs')
      return (
        status?.classList.contains('is-error') &&
        status.textContent.includes('错误') &&
        retry &&
        !retry.hidden &&
        !retry.disabled &&
        msgs?.getAttribute('aria-busy') === 'false'
      )
    },
    null,
    { timeout: 15000 }
  )
  await waitActive(page, '.ask-dialog [data-retry]')
  await checkContrast(page, '.ask-dialog .ask-kicker', 'ask-kicker-light')
  await checkContrast(page, '.ask-dialog .ask-badge', 'ask-badge-light')
  await checkContrast(page, '.ask-dialog .ask-hint', 'ask-hint-light')
  await checkContrast(page, '.ask-status.is-error', 'ask-error-light')
  await checkContrast(page, '.ask-dialog [data-retry]', 'ask-retry-light')
  const askErrorLightShot = 'a11y-ask-error-light.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, askErrorLightShot) })
  screenshots.push(askErrorLightShot)

  await page.evaluate(() => document.documentElement.classList.add('dark'))
  await page.waitForTimeout(150)
  await checkContrast(page, '.ask-dialog .ask-kicker', 'ask-kicker-dark')
  await checkContrast(page, '.ask-dialog .ask-badge', 'ask-badge-dark')
  await checkContrast(page, '.ask-dialog .ask-hint', 'ask-hint-dark')
  await checkContrast(page, '.ask-status.is-error', 'ask-error-dark')
  await checkContrast(page, '.ask-dialog [data-retry]', 'ask-retry-dark')
  const askErrorDarkShot = 'a11y-ask-error-dark.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, askErrorDarkShot) })
  screenshots.push(askErrorDarkShot)
  await page.evaluate(() => document.documentElement.classList.remove('dark'))
  await page.keyboard.press('Escape')
  await page.waitForFunction(() => !document.querySelector('.ask-dialog').open)
  await waitActive(page, '.ask-fab')

  // PostAiTools panel: aria-expanded/controls, live/busy, stop/retry, Esc restore.
  const askTrigger = 'post-ai-tools [data-act="ask"]'
  await page.locator(askTrigger).click()
  await page.waitForSelector('post-ai-tools [data-panel]', { state: 'visible' })
  await waitActive(page, 'post-ai-tools [data-input]')
  const postAttrs = await page.evaluate(() => {
    const panel = document.querySelector('post-ai-tools [data-panel]')
    const ask = document.querySelector('post-ai-tools [data-act="ask"]')
    const tldr = document.querySelector('post-ai-tools [data-act="tldr"]')
    const out = document.querySelector('post-ai-tools [data-out]')
    const thread = document.querySelector('post-ai-tools [data-thread]')
    const status = document.querySelector('post-ai-tools [data-status]')
    return {
      panelId: panel.id,
      askControls: ask.getAttribute('aria-controls'),
      tldrControls: tldr.getAttribute('aria-controls'),
      askExpanded: ask.getAttribute('aria-expanded'),
      tldrExpanded: tldr.getAttribute('aria-expanded'),
      outLive: out.getAttribute('aria-live'),
      outAtomic: out.getAttribute('aria-atomic'),
      outBusy: out.getAttribute('aria-busy'),
      threadRole: thread.getAttribute('role'),
      threadLive: thread.getAttribute('aria-live'),
      threadBusy: thread.getAttribute('aria-busy'),
      statusRole: status.getAttribute('role'),
      statusLive: status.getAttribute('aria-live')
    }
  })
  assert.ok(postAttrs.panelId)
  assert.equal(postAttrs.askControls, postAttrs.panelId)
  assert.equal(postAttrs.tldrControls, postAttrs.panelId)
  assert.equal(postAttrs.askExpanded, 'true')
  assert.equal(postAttrs.tldrExpanded, 'false')
  assert.equal(postAttrs.outLive, 'polite')
  assert.equal(postAttrs.outAtomic, 'true')
  assert.equal(postAttrs.outBusy, 'false')
  assert.equal(postAttrs.threadRole, 'log')
  assert.equal(postAttrs.threadLive, 'polite')
  assert.equal(postAttrs.threadBusy, 'false')
  assert.equal(postAttrs.statusRole, 'status')
  assert.equal(postAttrs.statusLive, 'polite')

  await page.fill('post-ai-tools [data-input]', '__force_slow__ 这篇文章主要讲了什么？')
  await page.click('post-ai-tools [data-submit]')
  await page.waitForFunction(() => {
    const thread = document.querySelector('post-ai-tools [data-thread]')
    const stop = document.querySelector('post-ai-tools [data-stop]')
    const retry = document.querySelector('post-ai-tools [data-retry]')
    return (
      thread?.getAttribute('aria-busy') === 'true' &&
      stop &&
      !stop.hidden &&
      !stop.disabled &&
      retry &&
      retry.hidden &&
      retry.disabled
    )
  })
  await waitActive(page, 'post-ai-tools [data-stop]')
  await page.waitForFunction(
    () =>
      document
        .querySelector('post-ai-tools .pai-msg-assistant .pai-bubble')
        ?.textContent.trim().length > 0,
    null,
    { timeout: 15000 }
  )
  await page.keyboard.press('Enter')
  await page.waitForFunction(() => {
    const status = document.querySelector('post-ai-tools [data-status]')
    const stop = document.querySelector('post-ai-tools [data-stop]')
    const retry = document.querySelector('post-ai-tools [data-retry]')
    const thread = document.querySelector('post-ai-tools [data-thread]')
    return (
      status?.textContent.trim() === '已停止。' &&
      stop &&
      stop.hidden &&
      stop.disabled &&
      retry &&
      !retry.hidden &&
      !retry.disabled &&
      thread?.getAttribute('aria-busy') === 'false'
    )
  })
  await waitActive(page, 'post-ai-tools [data-retry]')
  const postStopped = await page.evaluate(() => ({
    partial: (
      document.querySelector('post-ai-tools .pai-msg-assistant .pai-bubble')?.textContent || ''
    ).trim(),
    activeRetry:
      document.activeElement === document.querySelector('post-ai-tools [data-retry]'),
    threadBusy: document.querySelector('post-ai-tools [data-thread]').getAttribute('aria-busy')
  }))
  assert.ok(postStopped.partial.length > 0)
  assert.equal(postStopped.activeRetry, true)
  assert.equal(postStopped.threadBusy, 'false')

  await page.keyboard.press('Escape')
  await page.waitForFunction(() => document.querySelector('post-ai-tools [data-panel]').hidden)
  await waitActive(page, askTrigger)
  const postClosed = await page.evaluate(() => ({
    askExpanded: document.querySelector('post-ai-tools [data-act="ask"]').getAttribute('aria-expanded'),
    tldrExpanded: document
      .querySelector('post-ai-tools [data-act="tldr"]')
      .getAttribute('aria-expanded')
  }))
  assert.equal(postClosed.askExpanded, 'false')
  assert.equal(postClosed.tldrExpanded, 'false')

  // TL;DR: aria-busy on output, keyboard focus to stop, focus returns to trigger.
  const tldrButton = 'post-ai-tools [data-act="tldr"]'
  await page.locator(tldrButton).click()
  await page.waitForFunction(() => !document.querySelector('post-ai-tools [data-panel]').hidden)
  await page.waitForFunction(() => {
    const out = document.querySelector('post-ai-tools [data-out]')
    const stop = document.querySelector('post-ai-tools [data-stop]')
    const tldr = document.querySelector('post-ai-tools [data-act="tldr"]')
    return (
      out?.getAttribute('aria-busy') === 'true' &&
      stop &&
      !stop.hidden &&
      !stop.disabled &&
      tldr?.getAttribute('aria-expanded') === 'true'
    )
  })
  await waitActive(page, 'post-ai-tools [data-stop]')
  await page.waitForFunction(
    () => {
      const out = document.querySelector('post-ai-tools [data-out]')
      return (
        out &&
        out.textContent.trim().length > 10 &&
        !out.classList.contains('is-streaming') &&
        out.getAttribute('aria-busy') === 'false'
      )
    },
    null,
    { timeout: 15000 }
  )
  await waitActive(page, tldrButton)
  const tldrA11y = await page.evaluate(() => ({
    text: (document.querySelector('post-ai-tools [data-out]')?.textContent || '').trim(),
    outBusy: document.querySelector('post-ai-tools [data-out]').getAttribute('aria-busy'),
    tldrExpanded: document
      .querySelector('post-ai-tools [data-act="tldr"]')
      .getAttribute('aria-expanded'),
    activeTrigger: document.activeElement === document.querySelector('post-ai-tools [data-act="tldr"]')
  }))
  assert.ok(tldrA11y.text.length > 10)
  assert.equal(tldrA11y.outBusy, 'false')
  assert.equal(tldrA11y.tldrExpanded, 'true')
  assert.equal(tldrA11y.activeTrigger, true)

  await page.locator('post-ai-tools [data-close]').click()
  await page.waitForFunction(() => document.querySelector('post-ai-tools [data-panel]').hidden)
  await waitActive(page, tldrButton)
  await page.waitForFunction(() => {
    const panel = document.querySelector('post-ai-tools [data-panel]')
    return panel.hidden
  })

  // PostAiTools error state + light/dark contrast.
  await page.locator(askTrigger).click()
  await page.waitForSelector('post-ai-tools [data-panel]', { state: 'visible' })
  await waitActive(page, 'post-ai-tools [data-input]')
  if (await page.locator('post-ai-tools [data-reset]').isVisible().catch(() => false)) {
    await page.locator('post-ai-tools [data-reset]').click()
  }
  await page.fill('post-ai-tools [data-input]', '__force_500__ 这篇文章主要讲了什么？')
  await page.click('post-ai-tools [data-submit]')
  await page.waitForFunction(
    () => {
      const status = document.querySelector('post-ai-tools [data-status]')
      const retry = document.querySelector('post-ai-tools [data-retry]')
      const thread = document.querySelector('post-ai-tools [data-thread]')
      return (
        status?.classList.contains('is-error') &&
        status.textContent.includes('错误') &&
        retry &&
        !retry.hidden &&
        !retry.disabled &&
        thread?.getAttribute('aria-busy') === 'false'
      )
    },
    null,
    { timeout: 15000 }
  )
  await waitActive(page, 'post-ai-tools [data-retry]')
  await checkContrast(page, '.pai-btn', 'pai-btn-light')
  await checkContrast(page, '.pai-badge', 'pai-badge-light')
  await checkContrast(page, '.pai-note', 'pai-note-light')
  await checkContrast(page, '.pai-status.is-error', 'pai-error-light')
  await checkContrast(page, 'post-ai-tools [data-retry]', 'pai-retry-light')
  const postErrorLightShot = 'a11y-post-error-light.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, postErrorLightShot) })
  screenshots.push(postErrorLightShot)

  await page.evaluate(() => document.documentElement.classList.add('dark'))
  await page.waitForTimeout(150)
  await checkContrast(page, '.pai-btn', 'pai-btn-dark')
  await checkContrast(page, '.pai-badge', 'pai-badge-dark')
  await checkContrast(page, '.pai-note', 'pai-note-dark')
  await checkContrast(page, '.pai-status.is-error', 'pai-error-dark')
  await checkContrast(page, 'post-ai-tools [data-retry]', 'pai-retry-dark')
  const postErrorDarkShot = 'a11y-post-error-dark.png'
  await page.screenshot({ path: path.join(SCREENSHOT_DIR, postErrorDarkShot) })
  screenshots.push(postErrorDarkShot)
  await page.evaluate(() => document.documentElement.classList.remove('dark'))
  await page.keyboard.press('Escape')
  await page.waitForFunction(() => document.querySelector('post-ai-tools [data-panel]').hidden)
  await waitActive(page, askTrigger)

  // Reduced motion: dialog animations, caret, and transitions disabled.
  const reducedContext = await browser.newContext({
    viewport: { width: 1280, height: 900 },
    locale: 'zh-CN',
    colorScheme: 'light',
    reducedMotion: 'reduce'
  })
  await blockExternal(reducedContext)
  const reducedPage = await reducedContext.newPage()
  trackPage(reducedPage, 'reduced')
  await reducedPage.goto(`${BASE_URL}${TEST_PATH}`, { waitUntil: 'domcontentloaded' })
  await reducedPage.waitForFunction(() => Boolean(customElements.get('ask-blog')))
  await reducedPage.locator('.ask-fab').click()
  await reducedPage.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  await waitActive(reducedPage, '.ask-input')
  const reducedStatic = await reducedPage.evaluate(() => ({
    cardAnimation: getComputedStyle(document.querySelector('.ask-dialog .ask-card')).animationName,
    fabTransition: getComputedStyle(document.querySelector('.ask-fab')).transitionDuration,
    submitTransition: getComputedStyle(document.querySelector('.ask-submit')).transitionDuration
  }))
  assert.equal(reducedStatic.cardAnimation, 'none')
  assert.ok(allDurationsZero(reducedStatic.fabTransition))
  assert.ok(allDurationsZero(reducedStatic.submitTransition))

  await reducedPage.fill('.ask-input', '__force_slow__ 外部存储协议讲了什么？')
  await reducedPage.click('.ask-submit')
  await reducedPage.waitForFunction(
    () => document.querySelector('.ask-msg-assistant .ask-bubble')?.textContent.trim().length > 0,
    null,
    { timeout: 15000 }
  )
  const reducedAskCaret = await reducedPage.evaluate(
    () =>
      getComputedStyle(
        document.querySelector('.ask-msg-assistant .ask-bubble.is-streaming'),
        '::after'
      ).animationName
  )
  assert.equal(reducedAskCaret, 'none')
  await reducedPage.keyboard.press('Escape')
  await reducedPage.waitForFunction(() => !document.querySelector('.ask-dialog').open)

  await reducedPage.locator(askTrigger).click()
  await reducedPage.waitForSelector('post-ai-tools [data-input]', { state: 'visible' })
  await waitActive(reducedPage, 'post-ai-tools [data-input]')
  const reducedPostStatic = await reducedPage.evaluate(() => ({
    btnTransition: getComputedStyle(document.querySelector('.pai-btn')).transitionDuration,
    sendTransition: getComputedStyle(document.querySelector('.pai-send')).transitionDuration
  }))
  assert.ok(allDurationsZero(reducedPostStatic.btnTransition))
  assert.ok(allDurationsZero(reducedPostStatic.sendTransition))
  await reducedPage.fill('post-ai-tools [data-input]', '__force_slow__ 这篇文章主要讲了什么？')
  await reducedPage.click('post-ai-tools [data-submit]')
  await reducedPage.waitForFunction(
    () =>
      document
        .querySelector('post-ai-tools .pai-msg-assistant .pai-bubble')
        ?.textContent.trim().length > 0,
    null,
    { timeout: 15000 }
  )
  const reducedPostCaret = await reducedPage.evaluate(
    () =>
      getComputedStyle(
        document.querySelector('post-ai-tools .pai-bubble.is-streaming'),
        '::after'
      ).animationName
  )
  assert.equal(reducedPostCaret, 'none')
  await reducedPage.keyboard.press('Escape')
  await reducedPage.waitForFunction(() => document.querySelector('post-ai-tools [data-panel]').hidden)

  // Mobile: viewport-fit, safe-area CSS, dialog fits, fab stays on screen.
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
  trackPage(mobilePage, 'mobile')
  await mobilePage.goto(`${BASE_URL}${TEST_PATH}`, { waitUntil: 'domcontentloaded' })
  await mobilePage.waitForFunction(() => Boolean(customElements.get('ask-blog')))
  const safeArea = await mobilePage.evaluate(() => {
    const viewport = document.querySelector('meta[name="viewport"]')?.getAttribute('content') || ''
    const matches = []
    const walk = (rules) => {
      for (const rule of rules) {
        if (rule.cssText && rule.cssText.includes('env(safe-area-inset')) {
          matches.push(rule.cssText.slice(0, 180))
        }
        if (rule.cssRules) walk(rule.cssRules)
      }
    }
    for (const sheet of document.styleSheets) {
      try {
        walk(sheet.cssRules)
      } catch {}
    }
    return { viewportFit: viewport.includes('viewport-fit=cover'), count: matches.length, samples: matches.slice(0, 3) }
  })
  assert.equal(safeArea.viewportFit, true)
  assert.ok(safeArea.count > 0)
  const fabBox = await mobilePage.locator('.ask-fab').boundingBox()
  assert.ok(fabBox)
  assert.ok(fabBox.x >= 0 && fabBox.y >= 0)
  assert.ok(fabBox.x + fabBox.width <= 390.5 && fabBox.y + fabBox.height <= 844.5)
  await mobilePage.tap('.ask-fab')
  await mobilePage.waitForSelector('.ask-dialog[open]', { state: 'visible' })
  await mobilePage.waitForTimeout(250)
  const mobileDialogBox = await mobilePage.locator('.ask-dialog').boundingBox()
  assert.ok(mobileDialogBox)
  assert.ok(
    mobileDialogBox.x >= -0.5 &&
      mobileDialogBox.y >= -0.5 &&
      mobileDialogBox.x + mobileDialogBox.width <= 390.5 &&
      mobileDialogBox.y + mobileDialogBox.height <= 844.5
  )
  const mobileShot = 'a11y-mobile-dialog.png'
  await mobilePage.screenshot({ path: path.join(SCREENSHOT_DIR, mobileShot) })
  screenshots.push(mobileShot)

  const baselineErrorPatterns = [/MathJax\.startup\.output\.clearCache is not a function/]
  const baselinePageErrors = pageErrors.filter((entry) =>
    baselineErrorPatterns.some((pattern) => pattern.test(entry))
  )
  const appPageErrors = pageErrors.filter(
    (entry) => !baselineErrorPatterns.some((pattern) => pattern.test(entry))
  )
  const unexpectedConsole = consoleErrors.filter(
    (entry) => !/Failed to load resource|net::ERR_/i.test(entry.text)
  )

  const summary = {
    baseUrl: BASE_URL,
    screenshots,
    contrast: contrastResults,
    dialog: { ...dialogA11y, trapBack, trapForward, during: askDuring, stopped: askStopped },
    postTools: {
      attrs: postAttrs,
      stopped: postStopped,
      closed: postClosed,
      tldr: tldrA11y
    },
    reducedMotion: {
      static: reducedStatic,
      askCaret: reducedAskCaret,
      postStatic: reducedPostStatic,
      postCaret: reducedPostCaret
    },
    mobile: { safeArea, fabBox, dialogBox: mobileDialogBox },
    pageErrors: appPageErrors,
    baselinePageErrors,
    consoleErrors: unexpectedConsole
  }

  if (RESULT_FILE) fs.writeFileSync(RESULT_FILE, JSON.stringify(summary, null, 2))
  console.log(JSON.stringify(summary, null, 2))
  await browser.close()

  if (appPageErrors.length || unexpectedConsole.length) {
    process.exitCode = 1
  }
})().catch((error) => {
  console.error(error)
  process.exit(1)
})
