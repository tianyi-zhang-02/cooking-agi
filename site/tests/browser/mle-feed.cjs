const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

async function check(browser, base, width, english) {
  const mobile = width < 720;
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}),
    viewport: {width, height: 844}, reducedMotion: 'reduce'
  });
  try {
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    page.setDefaultTimeout(5000);
    const url = new URL('learn/mle-interview' + (english ? '.en.html' : '.html'), base);
    const activate = locator => mobile ? locator.tap() : locator.click();
    await page.goto(url.href);
    await page.evaluate(() => document.fonts.ready);
    const menu = page.locator('.topbar .menu');
    const sidebar = page.locator('#side');
    if (width <= 1080) {
      // narrow screens: the library is a drawer opened from the menu button
      assert.equal(await sidebar.evaluate(node => node.inert), true);
      await activate(menu);
      assert.equal(await sidebar.evaluate(node => node.inert), false);
      await page.keyboard.press('Escape');
      assert.ok(await menu.evaluate(node => document.activeElement === node));
    } else {
      // wider screens: the library sits beside the page, as on every note
      assert.equal(await sidebar.evaluate(node => node.inert), false);
      assert.equal(await menu.isVisible(), false);
      assert.ok(await sidebar.isVisible());
    }

    const labels = page.locator('[data-feed-lab="labels"]');
    const counts = () => labels.locator('.feed-total b').allTextContents();
    assert.deepEqual(await counts(), ['2', '0', '18']);
    await activate(labels.locator('button').nth(1));
    assert.deepEqual(await counts(), ['3', '0', '17']);
    await activate(labels.locator('button').last());
    assert.deepEqual(await counts(), ['3', '17', '0']);
    await page.reload();
    assert.deepEqual(await counts(), ['3', '17', '0']);

    const toc = page.locator(mobile ? '.mobile-toc' : '.rail .toc');
    if (mobile) await activate(toc.locator('summary'));
    assert.deepEqual(await toc.locator('a').evaluateAll(items => items.map(item => item.hash)),
      ['#labels', '#loss', '#top-k', '#feed', '#experiment', '#project']);
    await activate(toc.locator('a[href="#top-k"]'));
    await page.waitForURL(url.href + '#top-k');
    const order = page.locator('#top-k ~ details').first().locator('tbody tr td:last-child');
    assert.deepEqual(await order.allTextContents(), ['4', '2, 4', '2, 1', '2, 1']);

    const chart = page.locator('[data-feed-lab="ctr"]');
    const groups = chart.locator('button');
    for (const [index, rates] of [['5%', '5.6%'], ['8%', '5%'], ['4.67%', '5.67%']].entries()) {
      await activate(groups.nth(index));
      assert.equal(await groups.nth(index).getAttribute('aria-pressed'), 'true');
      assert.deepEqual(await chart.locator('.feed-values b').allTextContents(), rates);
    }
    await page.locator('.article-body > details').evaluateAll(items => items.forEach(item => { item.open = true; }));
    await page.locator('.article-body .katex-display').first().waitFor({state: 'visible'});
    const overflow = await page.locator('.feed-total, .feed-bar, .feed-values, .compact-table, .katex-display')
      .evaluateAll(items => items.filter(item => item.scrollWidth > item.clientWidth + 2).map(item => item.className));
    assert.deepEqual(overflow, []);
    assert.equal(await page.locator('.article-body .katex-error').count(), 0);
    assert.equal(await page.locator('.article-body pre').count(), 2);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log(width, url.pathname, 'menu, late clicks, ties, CTR and solutions OK');
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const english of [false, true]) {
      for (const width of [320, 390, 1380]) await check(browser, process.argv[2], width, english);
      const fallback = await browser.newPage({javaScriptEnabled: false, viewport: {width: 390, height: 844}});
      await fallback.goto(new URL('learn/mle-interview' + (english ? '.en.html' : '.html'), process.argv[2]).href);
      assert.ok(await fallback.locator('.feed-counts table').isVisible());
      assert.equal(await fallback.locator('.article-body > details summary').count(), 6);
      await fallback.close();
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
