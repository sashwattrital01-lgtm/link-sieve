import { test, expect } from '@playwright/test'

test.beforeEach(async ({ page }) => {
  await page.goto('/')
  await expect(page.locator('.tr.cutoff')).toHaveCount(1)
})

test('reconcile planner, chart and a one-day scenario', async ({ page, request }) => {
  const start = await page.locator('footer code').innerText()
  const graph = page.getByRole('slider', { name: 'Inspect capture by review count' })
  await graph.focus()
  await graph.press('ArrowLeft')
  await expect(page.locator('.tooltip')).toBeVisible()
  await graph.press('Escape')
  await page.getByText('Full cohort', { exact: true }).click()
  await expect(page.getByText('Full cohort', { exact: true })).toHaveAttribute(
    'aria-pressed',
    'true',
  )
  await page.locator('.tools>button').first().click()
  await page.getByLabel('Start date').fill('2028-02-29')
  await page.getByLabel('End date').fill('2028-02-28')
  await expect(page.getByText('Apply changes')).toBeDisabled()
  await page.getByLabel('End date').fill('2028-02-29')
  await page.getByText('Apply changes').click()
  const params = {
    start_date: '2028-02-29',
    end_date: '2028-02-29',
    matched: true,
    threshold: 0,
    target: 75,
    ranker: 'logreg',
    daily_slots: 100,
  }
  const { scenario, goals } = await (await request.get('/api/plan', { params })).json()
  expect(start).not.toBe(scenario.run.run_id)
  await expect(page.locator('footer code')).toHaveText(scenario.run.run_id)
  await expect(page.locator('.figure strong').first()).toHaveText(String(scenario.models.logreg.tp))
  await page.locator('.apply').click()
  await expect(page.getByLabel('Daily slots', { exact: true })).toHaveValue(
    String(goals.logreg.daily_slots),
  )
  await expect(page.locator('.apply')).toHaveText('Target capacity set')
  await page.getByLabel('Ranking model').selectOption('hist_gbdt')
  await expect(page.locator('footer')).toContainText('Logistic regression')
  await page.getByLabel('Minimum score').fill('1')
  await page.getByLabel('Minimum score').press('Enter')
  await expect(page.locator('.apply')).toContainText('Lower floor')
  await page.locator('.apply').click()
  await expect(page.locator('.apply')).not.toContainText('Lower floor')
})

test('filter, inspect misses, move between pages, audit and restore theme', async ({ page }) => {
  await page.getByText('Filters', { exact: true }).click()
  await page.getByLabel('Test group').selectOption('all')
  await page.getByLabel('Protocol').selectOption('https')
  await page.getByLabel('URL length').selectOption('short')
  await page.getByText('Apply changes').click()
  await expect(page.locator('.heading p')).toContainText('All test links')
  await page.getByText('Reset', { exact: true }).click()
  await expect(page.locator('.heading p')).toContainText('Matched homepages')
  await page.getByText('View queue', { exact: true }).click()
  await page.getByLabel('Filter by review decision').selectOption('fn')
  await expect(page.locator('button.tr')).toHaveCount(15)
  await expect(page.locator('button.tr .phishing')).toHaveCount(15)
  await page.getByLabel('Next page').click()
  await expect(page.locator('.pager')).toContainText('16\u201330')
  await page.getByLabel('Previous page').click()
  await page.locator('button.tr').first().click()
  await expect(page.locator('.expanded')).toContainText('Known label')
  await page.getByLabel('Use light mode').click()
  await page.getByText('Model audit', { exact: true }).first().click()
  await expect(page.getByText('Data quality')).toBeVisible()
  await page.getByText('Explore matched homepages').click()
  await page.getByRole('button', { name: 'How it works' }).click()
  await expect(page.locator('dialog')).toBeVisible()
  await page.keyboard.press('Escape')
  await page.reload()
  await expect(page.getByLabel('Use dark mode')).toBeVisible()
  await expect(page.locator('body')).not.toHaveText(/undefined|NaN/)
})

test('both exports carry the selected run identity', async ({ page }) => {
  const id = await page.locator('footer code').innerText()
  for (const label of ['PDF brief', 'Queue CSV']) {
    await page.getByText('Export', { exact: true }).click()
    const [download] = await Promise.all([
      page.waitForEvent('download'),
      page.getByText(label, { exact: true }).click(),
    ])
    expect(download.suggestedFilename()).toContain(id)
    expect(await download.failure()).toBeNull()
    const chunks: Buffer[] = []
    for await (const chunk of await download.createReadStream()) chunks.push(chunk)
    const data = Buffer.concat(chunks)
    if (label === 'Queue CSV') {
      const rows = data.toString().trim().split('\n').slice(1)
      expect(rows.length).toBe(20265)
      expect(rows.every((line) => line.startsWith(id + ','))).toBeTruthy()
      expect(rows.filter((line) => line.includes(',selected,phishing,')).length).toBe(127)
    } else expect(data.subarray(0, 4).toString()).toBe('%PDF')
  }
})

test('network error prevents stale exports and retry recovers', async ({ page }) => {
  await page.route('**/api/plan?*', (r) => r.fulfill({ status: 503 }))
  await page.getByLabel('Increase daily slots').click()
  await expect(page.getByRole('alert')).toBeVisible()
  await expect(page.getByText('Export', { exact: true })).toBeDisabled()
  await page.unroute('**/api/plan?*')
  await page.getByText('Retry').click()
  await expect(page.getByLabel('Daily slots', { exact: true })).toHaveValue('110')
  await expect(page.getByText('Export', { exact: true })).toBeEnabled()
})

test('no overflow in either theme', async ({ page }) => {
  for (const width of [320, 390, 700, 810, 960, 1440]) {
    await page.setViewportSize({ width, height: 880 })
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
    await page.locator('.utilities .icon').click()
    expect(await page.evaluate(() => document.documentElement.scrollWidth)).toBeLessThanOrEqual(
      width,
    )
  }
})
