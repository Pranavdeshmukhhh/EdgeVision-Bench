// Run after npm run build, with FastAPI and vite preview running on loopback.
import { chromium } from 'playwright'
import assert from 'node:assert/strict'
import { mkdir } from 'node:fs/promises'
import { existsSync, readFileSync } from 'node:fs'
import { pathToFileURL } from 'node:url'
import { setTimeout as delay } from 'node:timers/promises'

await mkdir('screenshots', { recursive: true })
const browser = await chromium.launch()
const demo = process.env.OFFLINE === '1'
const base = 'http://127.0.0.1:' + (process.env.PREVIEW_PORT || 4173)
const errors = []
try {
  if (existsSync('portable/Astra.html')) {
    const portable = await browser.newPage()
    portable.on('pageerror', (e) => errors.push(e.message))
    await portable.goto(pathToFileURL('portable/Astra.html').href)
    await portable.getByText('Demo Mode', { exact: true }).waitFor({ timeout: 8000 })
    await portable.locator('.tr:not(.head)').first().waitFor()
    assert.equal(await portable.locator('.left img').evaluate((img) => img.naturalWidth), 1774)
    assert.ok(await portable.locator('.logo img').evaluate(img => img.naturalWidth > 0))
    await portable.close()
  }
  for (const [width, height] of [
    [1440, 900],
    [390, 844],
  ]) {
    const page = await browser.newPage({
      viewport: { width, height },
      reducedMotion: width === 390 ? 'reduce' : 'no-preference',
    })
    page.on('pageerror', (e) => errors.push(e.message))
    page.on('console', (m) => {
      if (m.type() === 'error') errors.push(m.text())
    })
    if (demo)
      await page.route('**/livez', (r) => r.fulfill({ contentType: 'text/html', body: 'Offline' }))
    const click = (name) =>
      page.getByRole('button', { name, exact: true }).first().click({ timeout: 7000 })
    const check = async (name) => {
      await page.evaluate(() => document.fonts.ready)
      await delay(850)
      await page.screenshot({
        path: 'screenshots/' + name + width + '.jpg',
        quality: 88,
        type: 'jpeg',
      })
      const sizes = await page.evaluate(() => ({
        width: document.documentElement.scrollWidth,
        clips: [...document.querySelectorAll('button,h1,h2,.panel,.legend,.tr')]
          .filter((el) => el.scrollWidth > el.clientWidth + 2)
          .map((el) => el.textContent),
      }))
      console.log('Layout', name, width, sizes)
      if (sizes.width > width || sizes.clips.length) errors.push(JSON.stringify(sizes))
    }
    await page.goto(base)
    await page.getByText(demo ? 'Demo Mode' : 'Live', { exact: true }).waitFor({ timeout: 10000 })
    await page.locator('.tr:not(.head)').first().waitFor({ timeout: 13000 })
    await check('inspector')
    const bounds = await page.locator('.layer.left canvas').boundingBox()
    await page.mouse.move(bounds.x + bounds.width * .21, bounds.y + bounds.height * .6)
    await page.locator('.tip').first().waitFor({ timeout: 5000 })
    await page.mouse.move(0, 0)
    assert.equal(await page.locator('canvas').count(), 2)
    const slider = page.getByRole('slider', { name: 'Comparison split' })
    const box = await slider.boundingBox()
    await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2)
    await page.mouse.down()
    await page.mouse.move(box.x + 80, box.y + 10, { steps: 10 })
    await page.mouse.up()
    assert.ok(+(await slider.getAttribute('aria-valuenow')) > 47)
    await page.getByTitle('Side by side').click()
    await check('dual')
    await page.getByTitle('Split view').click()
    await click('City crossing')
    await click('Lakeside park')
    await page.locator('.tr').getByText('dog', { exact: true }).waitFor()
    await click('Stress burst')
    await page.getByText('16 samples', { exact: true }).waitFor({ timeout: 30000 })
    await check('profiler')
    await click('Trade-offs')
    await check('pareto')
    await click('Drift lab')
    await check('heatmap')
    await page.getByPlaceholder('Search classes').fill('zebra')
    await page.getByText('zebra', { exact: true }).waitFor()
    await click(demo ? 'Replay example' : 'Analyze')
    await page.getByText('Show benchmark', { exact: true }).waitFor()
    await check('drift')
    await page.locator('.reliability').scrollIntoViewIfNeeded()
    await check('reliability')
    await click('Pipeline')
    await check('pipeline')
    if (!demo) {
      await click('Inspector')
      await page.locator('input[type=file]').setInputFiles('public/city.png')
      await page.getByText('city.png', { exact: true }).waitFor()
      await click('Run inference')
      await page.locator('.tr:not(.head)').first().waitFor()
      const summary = await page.request.get(base + '/api/v1/benchmarks/summary')
      assert.deepEqual(await summary.json(), JSON.parse(readFileSync('src/verified.json')))
    }
    await page.close()
  }
} finally {
  console.log('Browser errors', errors)
  await browser.close()
}
assert.deepEqual(errors, [])
