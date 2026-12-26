const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

async function pressInPlace(page, locator) {
  const box = await locator.boundingBox();
  const x = box.x + box.width / 2, y = box.y + box.height / 2;
  if (await page.evaluate(() => navigator.maxTouchPoints > 0)) await page.touchscreen.tap(x, y);
  else await page.mouse.click(x, y);
}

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
      await pressInPlace(page, page.locator('.topbar [data-search-open]'));
      const dialog = page.locator('#note-search[open]');
      await dialog.locator('input').fill(await link.locator('strong').textContent());
      await dialog.locator('a').filter({hasText: await link.locator('strong').textContent()}).first().click();
    } else await link.click();
    await page.locator('.page-turn:not(.plan-turn) .page-turn-context a').waitFor();
    if (route.endsWith('back')) await page.goBack();
    else await page.locator('.page-turn:not(.plan-turn) .page-turn-context a').click();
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

  if (await toggle.getAttribute('aria-expanded') !== 'true') await toggle.click();
  const id = await row.getAttribute('data-progress-id');
  await row.evaluate(node => node.scrollIntoView({block: 'center', behavior: 'instant'}));
  const beforeSwitch = await row.evaluate(node => node.getBoundingClientRect().top);
  const switcher = page.locator('.topbar [data-language-switch]');
  const translatedTopic = await switcher.evaluate(node => node.href);
  await link.click();
  const translatedNote = await switcher.evaluate(node => new URL(node.href).pathname);
  await pressInPlace(page, switcher);
  await page.waitForURL(url => url.pathname === translatedNote);
  await page.locator('.page-turn:not(.plan-turn) .page-turn-context a').click();
  // the same topic page and section; only the switch's own ?lang=en may be missing from a plain link
  await page.waitForURL(url => url.pathname + url.hash === new URL(translatedTopic).pathname + new URL(translatedTopic).hash);
  const translatedRow = page.locator(`[data-topic-row][data-progress-id="${id}"]`);
  await translatedRow.waitFor();
  assert.ok(Math.abs(await translatedRow.evaluate(node => node.getBoundingClientRect().top) - beforeSwitch) < 55);

  // the switch above saved the other language; an explicit address (X.zh.html, or ?lang=en) opens as written,
  // and the Chinese page's switch says ?lang=en
  const chinese = path.endsWith('.zh.html');
  const article = '00-foundations/deep-dives/pretraining-pipeline';
  await page.goto(new URL(article + (chinese ? '.zh.html' : '.html?lang=en') + '#weather-pack', base).href);
  await pressInPlace(page, switcher);
  await page.waitForURL(new URL(article + (chinese ? '.html?lang=en' : '.zh.html') + '#weather-pack', base).href);
  const example = await page.locator('#weather-pack').boundingBox();
  assert.ok(example.y >= 0 && example.y < 185);

  if (await page.locator('button.menu').isVisible()) await page.locator('button.menu').click();
  const sidebar = page.locator('.side');
  await sidebar.locator('[data-lib-view="topics"]').click();
  // one line a row: a name too long for the sidebar ends in an ellipsis; its row's title names the note, group or topic in full
  const layout = await sidebar.evaluate(panel => {
    panel.querySelectorAll('.lib-tree details').forEach(section => { section.open = true; });
    const labels = [...panel.querySelectorAll('.drawer-name, .lib-name')].filter(label => label.clientWidth);
    const lineHeight = label => parseFloat(getComputedStyle(label).lineHeight) || label.clientHeight;
    const cut = labels.filter(label => label.scrollWidth > label.clientWidth + 1);
    const whole = label => (label.closest('[title]')?.getAttribute('title') || label.querySelector('[title]')?.getAttribute('title') || '').trim();
    const longest = cut.find(label => label.matches('.drawer-name')) || labels.find(label => label.matches('.drawer-name'));
    longest.scrollIntoView({block: 'center', behavior: 'instant'});
    const box = longest.getBoundingClientRect();
    return {
      wrapped: labels.filter(label => label.getClientRects().length !== 1 || label.clientHeight > lineHeight(label) * 1.5).length,
      cutWithoutTitle: cut.filter(label => !whole(label)).length,
      rowClickable: document.elementFromPoint(box.right - 4, box.top + box.height / 2)?.closest('a') === longest.closest('a')
    };
  });
  assert.deepEqual(layout, {wrapped: 0, cutWithoutTitle: 0, rowClickable: true});
}

(async () => {
  const base = process.argv[2];
  if (!base) throw new Error('Pass the served site root, including its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const profile of [{viewport: {width: 1440, height: 900}}, {...devices['Pixel 7'], viewport: {width: 390, height: 844}}]) {
      for (const path of ['topics/transformer.html', 'topics/post-training.zh.html']) {
        const context = await browser.newContext({...profile, reducedMotion: 'reduce'});
        try {
          await check(await context.newPage(), base, path);
          console.log(`${profile.viewport.width}px ${path}: OK`);
        } finally { await context.close(); }
      }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
