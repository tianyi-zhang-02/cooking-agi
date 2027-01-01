// Back to the middle of a note the browser did not keep (Playwright turns the back/forward cache off): the reader
// is where they left, and the page does not glide there. On a phone the lines in the note's head, how much was read
// and the place to pick up from (static/library.js, static/note-reading.js), take rows of their own, so they stay
// as the reader left them. Smooth jumps inside the page return with the first click (static/page-transitions.js).
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2];

// every offset the page was drawn at
function recordOffsets() {
  const offsets = window.__offsets = [];
  requestAnimationFrame(function look() {
    const y = Math.round(scrollY);
    if (offsets[offsets.length - 1] !== y) offsets.push(y);
    requestAnimationFrame(look);
  });
}

async function check(browser, width, suffix) {
  const context = await browser.newContext({...devices['Pixel 7'], viewport: {width, height: 840}});
  const errors = [];
  try {
    await context.addInitScript(recordOffsets);
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    const url = new URL('00-foundations/deep-dives/optimizers' + suffix, base).href;
    const head = page.locator('.head-meta');
    const section = page.locator('.article-body h2[id]').nth(3);
    const top = () => section.evaluate(node => node.getBoundingClientRect().top);

    // a first visit, then one by a reader whose head already names a place to pick up from
    for (const visit of ['first', 'second']) {
      const tag = `${width}px ${suffix} ${visit} visit`;
      await page.goto(url);
      await page.evaluate(() => document.fonts.ready);
      assert.equal(await page.locator('[data-note-resume]').isVisible(), visit === 'second', tag);
      await section.evaluate(node => scrollBy({top: node.getBoundingClientRect().top - 120, behavior: 'instant'}));
      await page.waitForTimeout(400);   // note-reading.js saves the place 250 ms after scrolling stops
      const before = {top: await top(), head: await head.innerText()};

      await page.evaluate(() => { location.href = document.querySelector('.article-head .crumbs a').href; });
      await page.waitForURL(address => address.href !== url);
      await page.goBack();
      await page.waitForURL(url);
      await page.waitForTimeout(900);
      assert.equal(await page.evaluate(() => performance.getEntriesByType('navigation')[0].type), 'back_forward', tag);
      assert.equal(await head.innerText(), before.head, `${tag}: the head changed`);
      const after = await top();
      assert.ok(Math.abs(after - before.top) < 3, `${tag}: left at ${before.top}, back at ${after}`);
      const offsets = await page.evaluate(() => window.__offsets);
      assert.ok(offsets.length <= 4, `${tag}: the page glided through ${offsets.join(', ')}`);

      const smooth = () => page.evaluate(() => getComputedStyle(document.documentElement).scrollBehavior);
      assert.equal(await smooth(), 'auto', tag);
      await section.tap();
      assert.equal(await smooth(), 'smooth', tag);
    }
    assert.deepEqual(errors, []);
    console.log(`${width}px ${suffix} Back to the middle of a note: OK`);
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    await Promise.all([320, 412].flatMap(width => ['.html', '.zh.html'].map(suffix => check(browser, width, suffix))));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
