const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

async function check(browser, base, english, width, serving) {
  const mobile = width < 720;
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}),
    viewport: {width, height: 844}, reducedMotion: 'reduce'
  });
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const slug = serving ? 'inference-serving' : 'llm-interview';
    const url = new URL('learn/' + slug + (english ? '.html' : '.zh.html'), base);
    await page.goto(url.href);
    await page.evaluate(() => document.fonts.ready);
    const lab = name => page.locator('[data-route-lab="' + name + '"]');
    const choose = async (name, index) => {
      const button = lab(name).locator('button').nth(index);
      if (mobile) await button.tap();
      else await button.click();
      assert.equal(await button.getAttribute('aria-pressed'), 'true');
    };
    if (serving) {
      for (const count of [6, 7, 8, 9]) {
        await choose('decode', count - 6);
        assert.equal(await lab('decode').locator('.route-token.is-key').count(), count);
        assert.equal(await lab('decode').locator('.route-token.is-new').count(), count < 9 ? 1 : 0);
      }
      const cases = [[1, 2, 2, 2], [1, 2, 2, 1], [1, 1, 1, 1]];
      for (const [index, rounds] of cases.entries()) {
        await choose('schedule', index);
        const values = await lab('schedule').locator('.route-row:not(:first-child) span:not(:first-child)').allTextContents();
        assert.deepEqual(values, rounds.map(number => english ? 'Round ' + number : '第 ' + number + ' 轮'));
      }
    } else {
      for (const fill of [0, 1]) {
        await choose('mask', fill);
        const weights = await lab('mask').locator('.route-value').allTextContents();
        assert.deepEqual(weights.map(Number), [1, 3, 1, 1, 1, 1, fill, fill, fill]);
        assert.ok((await lab('mask').innerText()).includes(fill ? '3/11' : '3/8'));
      }
      const cases = [['66.7%', '33.3%', '0%'], ['80%', '20%', '0%'], ['100%', '0%', '0%']];
      for (const [index, rates] of cases.entries()) {
        await choose('sampling', index);
        assert.deepEqual(await lab('sampling').locator('.route-row:not(:first-child) span:last-child').allTextContents(), rates);
      }
    }
    const pressed = () => page.locator('[data-route-lab] [aria-pressed=true]').allTextContents();
    assert.equal(await page.locator('.route-plain-tokens:visible').count(), 0);
    assert.equal(await page.locator('.route-value').count(), 9);
    await page.emulateMedia({media: 'print'});
    assert.equal(await page.locator('.route-plain-tokens:visible').count(), 1);
    await page.emulateMedia({media: 'screen'});
    const choices = await pressed();
    const section = serving ? '#scheduling' : '#sampling';
    await page.locator(section).evaluate(node => node.scrollIntoView({block: 'start', behavior: 'instant'}));
    await page.waitForTimeout(250);
    const toggle = await page.locator('.topbar [data-shared-anchors]').boundingBox();
    const point = [toggle.x + toggle.width / 2, toggle.y + toggle.height / 2];
    if (mobile) await page.touchscreen.tap(...point);
    else await page.mouse.click(...point);
    await page.waitForURL(other => other.pathname !== url.pathname);
    assert.equal(new URL(page.url()).hash, section);
    await page.goBack();
    await page.locator('[data-route-lab] button').first().waitFor();
    assert.deepEqual(await pressed(), choices);
    await page.reload();
    assert.deepEqual(await pressed(), choices);
    await page.locator('.article-body > details').evaluateAll(items => items.forEach(item => { item.open = true; }));
    const overflow = await page.locator('.feed-bar, .feed-options, .route-token, .route-row, .compact-table .table-wrap')
      .evaluateAll(items => items.filter(item => item.scrollWidth > item.clientWidth + 2).map(item => item.className));
    assert.deepEqual(overflow, []);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log(width, url.pathname, 'calculations, language, history and layout OK');
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const serving of [false, true]) {
      for (const english of [false, true]) {
        for (const width of [320, 390, 1380]) await check(browser, process.argv[2], english, width, serving);
      }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
