const assert = require('node:assert/strict');
const {chromium} = require('playwright');

async function checkPage(browser, base, language, width) {
  const phone = width < 600;
  const context = await browser.newContext({viewport: {width, height: 844}, isMobile: phone, hasTouch: phone, reducedMotion: 'reduce'});
  try {
    const page = await context.newPage();
    const home = new URL(language === 'zh' ? 'index.zh.html' : 'index.en.html', base);
    await page.goto(home.href);
    if (phone) {
      const start = page.locator('.home-start-link').first();
      const [number, title] = await start.locator('span').evaluateAll(spans => spans.map(span => span.getBoundingClientRect().toJSON()));
      assert.ok(number.right <= title.left && Math.abs(number.y - title.y) < 10);
      assert.ok((await start.boundingBox()).height >= 44);
    }
    for (const [anchor, section] of [['start-here', '.home-start'], ['whats-inside', '.home-topics']]) {
      const target = page.locator(section + ' #' + anchor);
      await page.goto(new URL('#' + anchor, page.url()).href);
      await target.waitFor({state: 'attached'});
      await page.waitForFunction(selector => {
        const heading = document.querySelector(selector + ' h2').getBoundingClientRect();
        return heading.top >= document.querySelector('.topbar').getBoundingClientRect().bottom && heading.bottom < innerHeight;
      }, section);
    }
    const links = page.locator('.home-tools a');
    assert.deepEqual(await links.evaluateAll(items => items.map(item => item.getAttribute('href'))), [
      '#recently-updated', 'https://github.com/tianyi-zhang-02/cooking-agi', 'https://github.com/tianyi-zhang-02'
    ]);
    for (const link of await links.all()) {
      const box = await link.boundingBox();
      assert.ok(box && box.height >= 44 && box.x >= 0 && box.x + box.width <= width + 1);
    }
    const saved = await page.evaluate(() => {
      const key = 'bookmark-' + document.querySelector('.home-start-link').dataset.progressId;
      const record = {saved: true, updatedAt: '2026-11-30T12:00:00.000Z'};
      window.PreparationProgress.updateWorkspace({[key]: record});
      return {key, record};
    });
    if (phone) await links.first().tap();
    else {
      await links.first().focus();
      await links.first().press('Enter');
    }
    await page.waitForURL(url => url.hash === '#recently-updated');
    await page.waitForFunction(() => {
      const rect = document.getElementById('recently-updated').getBoundingClientRect();
      return rect.top >= document.querySelector('.topbar').getBoundingClientRect().bottom && rect.bottom < innerHeight;
    });
    const row = page.locator('.home-update-link').first();
    const destination = await row.getAttribute('href');
    await row.locator('time').click();
    assert.equal(new URL(page.url()).pathname, new URL(destination, home).pathname);
    await page.goBack();
    assert.equal(new URL(page.url()).hash, '#recently-updated');
    const after = await page.evaluate(({key}) => JSON.parse(window.PreparationProgress.exportBackup()).workspace.records[key], saved);
    assert.deepEqual(after, saved.record);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
  } finally { await context.close(); }
}

(async () => {
  const base = process.argv[2];
  if (!base) throw Error('Pass the served site root with its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const language of ['en', 'zh']) {
      for (const width of [320, 390, 1380]) await checkPage(browser, base, language, width);
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
