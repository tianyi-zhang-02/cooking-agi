const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const paths = ["00-foundations/from-linear-to-neural","00-foundations/hand-write-kit","learn/system-design/feed","14-production-ml-and-recs/data-and-experiments","07-evaluation/ablation-and-slices"];
const cases = ['labels', 'loss', 'slots', 'time', 'ablation'];
const base = process.argv[2];
const dir = process.argv[3];

async function check(browser, width, english) {
  const mobile = width < 720;
  const language = english ? 'en' : 'zh';
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}),
    viewport: {width, height: mobile ? 844 : 928}, deviceScaleFactor: 1, reducedMotion: 'reduce'
  });
  // Back can put back the old scroll offset before the page above the case has its final height (on phones,
  // mobile-reading.js widens tables after load). Chromium does that only now and then, so do it on every
  // Back here: the page itself has to bring the case back to where the reader left it.
  await context.addInitScript(() => {
    const left = sessionStorage.getItem('feed-case-left');
    if (left === null || performance.getEntriesByType('navigation')[0]?.type !== 'back_forward') return;
    sessionStorage.removeItem('feed-case-left');
    history.scrollRestoration = 'manual';
    addEventListener('DOMContentLoaded', () => scrollTo(0, Number(left)));
  });
  const page = await context.newPage();
  page.setDefaultTimeout(7000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const activate = locator => mobile ? locator.tap() : locator.click();
  const render = async () => {
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(270);
  };
  const destination = (slug, en, hash = '#feed-case') => new URL(slug + (en ? '' : '.zh') + '.html' + hash, base).href;
  const position = async () => (await page.locator('#feed-case').boundingBox()).y;
  const capture = async name => {
    if (dir) await page.screenshot({path: dir + '/' + language + width + '-' + name + '.png'});
  };
  try {
    await page.goto(destination('learn/mle-interview', english, ''));
    await activate(page.locator('.article-body a[href$="#feed-case"]').first());
    for (const [index, kind] of cases.entries()) {
      const target = destination(paths[index], english);
      await page.waitForURL(target);
      await render();
      const card = page.locator('[data-feed-case="' + kind + '"]');
      const buttons = card.locator('button');
      const start = await position();
      console.log(language, width, kind, 'anchor', start, 'buttons', await buttons.count());
      await capture(kind + '-first');
      assert.ok(start > 45 && start < 155, 'unexpected arrival ' + start);
      if (index === 0) assert.ok(await page.locator('[data-coffee]').isVisible());
      if (kind === 'time' || kind === 'ablation') {
        const table = page.locator('.feed-case ~ .compact-table .table-wrap').first();
        assert.ok(await table.evaluate(node => node.scrollWidth <= node.clientWidth + 1), kind + ' table clipped');
      }
      assert.equal(await buttons.count(), [2, 3, 3, 3, 2][index]);
      for (const [option, button] of (await buttons.all()).entries()) {
        await activate(button);
        assert.equal(await button.getAttribute('aria-pressed'), 'true');
        assert.ok((await button.boundingBox()).height >= 44);
        const overflow = await card.locator('button, .feed-case-cell, .feed-case-value, .feed-case-row')
          .evaluateAll(nodes => nodes.filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.textContent));
        assert.deepEqual(overflow, []);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        if (kind === 'slots') {
          assert.equal(await card.locator('.feed-case-strip .filled').count(), [19, 20, 16][option]);
          if (option === 1) {
            await render();
            await capture('fill');
          }
        }
      }
      await render();
      await capture(kind);
      const result = await card.locator('.feed-case-live').innerText();
      const before = await position();
      await page.evaluate(() => sessionStorage.setItem('feed-case-left', String(scrollY)));
      const switcher = await page.locator('.topbar .lang-btn').boundingBox();
      const point = [switcher.x + switcher.width / 2, switcher.y + switcher.height / 2];
      if (mobile) await page.touchscreen.tap(...point);
      else await page.mouse.click(...point);
      // the Chinese page's switch says ?lang=en, so a browser that saved 中文 still gets English
      await page.waitForURL(english ? destination(paths[index], false)
        : new URL(paths[index] + '.html?lang=en#feed-case', base).href);
      await render();
      const translated = await position();
      assert.ok(translated > 45 && translated < 155, 'switch to ' + translated);
      await page.goBack();
      await page.waitForURL(target);
      await render();
      assert.ok(Math.abs(await position() - before) < 36, 'back to ' + await position());
      assert.equal(await card.locator('.feed-case-live').innerText(), result);
      assert.equal(await buttons.last().getAttribute('aria-pressed'), 'true');
      assert.equal(await page.locator('.katex-error').count(), 0);
      // the switch saved 中文, and plain addresses follow the saved choice: this reader goes on in English
      if (english) await page.evaluate(() => localStorage.setItem('cooking-agi:' +
        new URL(document.querySelector('script[data-site-root]').dataset.siteRoot || './', location.href).pathname + ':language:v1', 'en'));
      await activate(card.locator('a'));
    }
    await page.waitForURL(destination('learn/mle-interview', english, '#project'));
    assert.deepEqual(errors, []);
    console.log(language, width, 'five cases, language and return OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const width of [390, 1380, 320]) for (const english of [false, true]) {
      try { await check(browser, width, english); }
      catch (error) { console.error(width, english, error); process.exitCode = 1; }
    }
  } finally { await browser.close(); }
})();
