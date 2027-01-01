const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2];
// Note, example, opened by a link to it, and how far the example's start is from the top of the screen.
const examples = [
  ['00-foundations/deep-dives/position-and-context', 'forwarding-address', true, 215],
  ['00-foundations/deep-dives/position-and-context', 'forwarding-address', true, -300],
  ['11-frontier/diffusion-lm/index', 'tea-loss', false, 104],
  ['11-frontier/diffusion-lm/index', 'tea-loss', false, -60]
];
const address = (note, language, hash = '') =>
  new URL(note + (language === 'en' ? '.html?lang=en' : '.zh.html') + hash, base).href;

async function pressSwitch(page, phone) {
  const box = await page.locator('.topbar [data-language-switch]').boundingBox();
  const center = [box.x + box.width / 2, box.y + box.height / 2];
  if (phone) await page.touchscreen.tap(...center);
  else await page.mouse.click(...center);
}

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
    for (const [note, id, linked, offset] of examples) {
      const original = address(note, language, linked ? '#' + id : '');
      await page.goto(original);
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(200);
      const marker = page.locator('#' + id);
      const top = () => marker.evaluate(node => node.getBoundingClientRect().top);
      if (linked) assert.ok(await top() > 45 && await top() < 155, 'arrival at ' + id);
      await marker.evaluate((node, offset) => {
        history.replaceState({exercise: 3}, '');
        scrollBy({top: node.getBoundingClientRect().top - offset, behavior: 'instant'});
      }, offset);
      const before = await top();
      await pressSwitch(page, phone);
      await page.waitForURL(url => url.hash === '#' + id && url.href !== original);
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

      // The browser may still be gliding to the offset it saved itself.
      await page.evaluate(() => scrollBy({top: -54, behavior: 'smooth'}));
      await page.waitForTimeout(250);
      assert.ok(Math.abs(await top() - before) < 3, 'a late scroll by the browser moved ' + id);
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

// The switch is pressed but the other page never opens (an empty 204 answer stands in for a stopped load).
// The reader scrolls on and leaves by another way: Back must not pull them to the example again.
async function checkStopped(browser, width, language) {
  const phone = width < 600;
  const page = await browser.newPage({
    ...(phone ? devices['Pixel 7'] : {}), deviceScaleFactor: 1,
    viewport: {width, height: phone ? 844 : 960}, reducedMotion: 'reduce'
  });
  page.setDefaultTimeout(8000);
  try {
    const note = '11-frontier/diffusion-lm/index';
    const original = address(note, language);
    await page.goto(original);
    await page.evaluate(() => document.fonts.ready);
    const top = () => page.locator('#tea-loss').evaluate(node => node.getBoundingClientRect().top);
    await page.evaluate(() => {
      history.replaceState({exercise: 3}, '');
      scrollBy({top: document.getElementById('tea-loss').getBoundingClientRect().top - 104, behavior: 'instant'});
    });
    await page.waitForTimeout(100);
    const other = new URL(address(note, language === 'en' ? 'zh' : 'en')).pathname;
    await page.route(url => url.pathname === other, route => route.fulfill({status: 204}));
    const answered = page.waitForResponse(response => new URL(response.url()).pathname === other);
    await pressSwitch(page, phone);
    await answered;
    await page.waitForTimeout(100);
    assert.equal(page.url(), original);
    assert.equal(await page.evaluate(() => history.state.languageReturn?.id), 'tea-loss');
    await page.evaluate(() => scrollBy({top: 1500, behavior: 'instant'}));
    await page.waitForTimeout(100);
    assert.deepEqual(await page.evaluate(() => history.state), {exercise: 3});
    const before = await top();
    await page.goto(address('00-foundations/core/decoding', language));
    await page.goBack();
    assert.equal(page.url(), original);
    await page.evaluate(() => document.fonts.ready);
    await page.waitForTimeout(200);
    const restored = await top();
    assert.ok(Math.abs(restored - 104) > 200, 'a stopped switch pulled the reader from ' + before + ' to ' + restored);
    console.log(language, width, 'Back after a stopped switch:', before, '→', restored);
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
    await Promise.all([390, 1380].flatMap(width =>
      ['zh', 'en'].map(language => checkStopped(browser, width, language))));
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
