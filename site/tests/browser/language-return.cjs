const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2];
const examples = [
  ['00-foundations/deep-dives/position-and-context', 'forwarding-address', true],
  ['11-frontier/diffusion-lm/index', 'tea-loss', false]
];

async function check(browser, width, language) {
  const phone = width < 600;
  const page = await browser.newPage({
    ...(phone ? devices['Pixel 7'] : {}), deviceScaleFactor: 1,
    viewport: {width, height: phone ? 844 : 960}, reducedMotion: width === 390 ? 'reduce' : 'no-preference'
  });
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  page.setDefaultTimeout(8000);
  try {
    for (const [note, id, linked] of examples) {
      const suffix = language === 'en' ? '.html?lang=en' : '.zh.html';
      const original = new URL(note + suffix + (linked ? '#' + id : ''), base).href;
      await page.goto(original);
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(200);
      const marker = page.locator('#' + id);
      const top = () => marker.evaluate(node => node.getBoundingClientRect().top);
      if (linked) assert.ok(await top() > 45 && await top() < 155, 'arrival at ' + id);
      await marker.evaluate((node, offset) => {
        history.replaceState({exercise: 3}, '');
        scrollBy({top: node.getBoundingClientRect().top - offset, behavior: 'instant'});
      }, linked ? 215 : 104);
      const before = await top();
      const switcher = await page.locator('.topbar [data-language-switch]').boundingBox();
      const center = [switcher.x + switcher.width / 2, switcher.y + switcher.height / 2];
      if (phone) await page.touchscreen.tap(...center);
      else await page.mouse.click(...center);
      await page.waitForURL(address => address.hash === '#' + id && address.href !== original);
      assert.notEqual(await page.evaluate(() => document.documentElement.lang.slice(0, 2)), language);
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(200);
      const translated = await top();
      assert.ok(translated > 45 && translated < 155, 'switch to ' + id + ' at ' + translated);
      await page.goBack();
      assert.equal(page.url(), original);
      assert.equal(await page.evaluate(() => performance.getEntriesByType('navigation')[0].type), 'back_forward');
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(200);
      const restored = await top();
      assert.ok(Math.abs(restored - before) < 3, id + ' returned to ' + restored + ' instead of ' + before);
      assert.deepEqual(await page.evaluate(() => history.state), {exercise: 3});

      await page.evaluate(() => {
        document.documentElement.style.overflowAnchor = 'none';
        document.querySelector('.article-body').style.paddingTop = '175px';
      });
      await page.waitForTimeout(120);
      assert.ok(Math.abs(await top() - before) < 3, 'late layout shift moved ' + id);
      await page.keyboard.press('ArrowDown');
      await page.evaluate(() => {
        document.querySelector('.article-body').style.paddingTop = '375px';
      });
      await page.waitForTimeout(220);
      assert.ok(await top() > before + 60, 'restoration fought reader input');
      console.log(language, width, id, 'Back without BFCache:', before, '→', restored);
    }
    assert.deepEqual(errors, []);
  } finally {
    await page.close();
  }
}

(async () => {
  const browser = await chromium.launch({
    channel: process.env.CHROME_CHANNEL, args: ['--disable-back-forward-cache']
  });
  try {
    for (const width of [320, 390, 1380]) {
      await Promise.all(['zh', 'en'].map(language => check(browser, width, language)));
    }
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
