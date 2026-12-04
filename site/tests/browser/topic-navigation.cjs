const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

async function check(page, base, path) {
  await page.goto(new URL(path, base).href);
  const index = page.locator('[data-topic-index]');
  const rows = index.locator('[data-topic-row]');
  const ids = () => rows.evaluateAll(items => items.map(item => item.dataset.progressId));
  const order = await ids();
  const cores = await index.locator('[data-topic-row]:not([data-deep-of])').count();
  const select = index.locator('[data-topic-sort]');
  const chip = kind => index.locator(`[data-topic-filter="${kind}"]`);
  const visible = index.locator('[data-topic-row]:visible');
  for (const sort of ['short', 'updated', 'recent']) {
    await select.selectOption(sort);
    assert.equal(await visible.count(), order.length);
    await chip('saved').click();
    assert.equal(await visible.count(), 0);
    assert.ok(await index.locator('[data-topic-none]').isVisible());
    await chip('all').click();
    assert.equal(await visible.count(), order.length);
    await select.selectOption('order');
    assert.deepEqual(await ids(), order);
    assert.equal(await visible.count(), cores);
  }
  await chip('unread').click();
  assert.equal(await visible.count(), order.length);
  assert.equal(await index.locator('[data-deep-toggle]:visible, [data-deep-all]:visible').count(), 0);
  await chip('all').click();
  const toggle = index.locator('[data-deep-toggle]').last();
  await toggle.click();
  const row = index.locator(`[data-deep-of="${await toggle.getAttribute('data-deep-toggle')}"]`).first();
  const link = row.locator('a');
  await link.evaluate(node => node.scrollIntoView({block:'center', behavior:'instant'}));
  const top = await row.evaluate(node => node.getBoundingClientRect().top);
  for (const route of ['search/catalog', 'search/back', 'back', 'catalog']) {
    if (route.startsWith('search/')) {
      const search = page.locator('.topbar [data-search-open]');
      const box = await search.boundingBox();
      if (await page.evaluate(() => navigator.maxTouchPoints > 0))
        await page.touchscreen.tap(box.x + box.width / 2, box.y + box.height / 2);
      else await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
      const dialog = page.locator('.note-search[open]');
      await dialog.locator('input').fill(await link.locator('strong').textContent());
      await dialog.locator('a').filter({hasText: await link.locator('strong').textContent()}).first().click();
    } else await link.click();
    await page.locator('.page-turn-context a').waitFor();
    if (route.endsWith('back')) await page.goBack();
    else await page.locator('.page-turn-context a').click();
    await row.waitFor();
    assert.equal(await toggle.getAttribute('aria-expanded'), 'true');
    await page.waitForFunction(({id, top}) => {
      const target = document.querySelector(`[data-topic-row][data-progress-id="${id}"]`);
      return target && Math.abs(target.getBoundingClientRect().top - top) < 55;
    }, {id: await row.getAttribute('data-progress-id'), top}, {timeout:4000}).catch(async error => {
      throw new Error(`${path} ${route}: expected row at ${top}, got ${await row.evaluate(node => node.getBoundingClientRect().top)}`, {cause:error});
    });
  }
  const bookmark = order[0];
  await page.evaluate(id => {
    window.PreparationProgress.updateWorkspace({['bookmark-' + id]: {saved: true, updatedAt: '2026-01-01T00:00:00.000Z'}});
    window.dispatchEvent(new Event('notes:prep-storage'));
  }, bookmark);
  const backup = () => page.evaluate(() => {
    const data = JSON.parse(window.PreparationProgress.exportBackup());
    delete data.exportedAt;
    return data;
  });
  const before = await backup();
  await chip('saved').click();
  await select.selectOption('short');
  assert.deepEqual(await visible.evaluateAll(items => items.map(item => item.dataset.progressId)), [bookmark]);
  await chip('all').click();
  await select.selectOption('order');
  assert.deepEqual(await ids(), order);
  assert.deepEqual(await backup(), before);
}

(async () => {
  const base = process.argv[2];
  if (!base) throw new Error('Pass the served site root, including its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const profile of [{viewport: {width: 1440, height: 900}}, {...devices['Pixel 7'], viewport: {width: 390, height: 844}}]) {
      for (const path of ['topics/transformer.en.html', 'topics/post-training.html']) {
        const context = await browser.newContext({...profile, reducedMotion: 'reduce'});
        try {
          await check(await context.newPage(), base, path);
          console.log(`${profile.viewport.width}px ${path}: OK`);
        } finally { await context.close(); }
      }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
