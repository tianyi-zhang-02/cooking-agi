// Design 04 (learn/system-design/choose-the-fix; site/choice_case.py, static/choice-case.js and .css): the "Which
// fix" case starts on failure A with no fix picked; a pick shows its verdict and costs; another failure clears the
// pick; the seat move with RL draws its groups of attempts. Where each fix lands is a wide drawing and a table on a
// desktop, a narrow drawing and three cards on a phone. Nothing scrolls sideways and no page error is raised.
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2].replace(/\/?$/, '/');

async function check(browser, lang, mobile) {
  const tag = `${lang} ${mobile ? 'phone' : 'desktop'}`;
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}), viewport: {width: mobile ? 390 : 1360, height: mobile ? 844 : 900},
    deviceScaleFactor: 1, reducedMotion: 'reduce'
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto(new URL(`learn/system-design/choose-the-fix${lang === 'en' ? '' : '.zh'}.html`, base).href);
    const root = page.locator('[data-choice-case]');
    const visible = selector => root.locator(`${selector}:visible`);
    const pressed = async selector => (await root.locator(`${selector}[aria-pressed="true"]`).count());
    const press = locator => mobile ? locator.tap() : locator.click();
    await root.locator('.choice-work').waitFor();
    assert.equal(await root.locator('[data-case-pick="a"]').getAttribute('aria-pressed'), 'true', tag);
    assert.equal(await pressed('[data-fix-pick]'), 0, tag + ' no fix picked yet');
    assert.equal(await visible('.feed-case-title').count(), 1, tag);
    assert.ok(await root.locator('.choice-hint').isVisible(), tag + ' the hint asks for a pick');
    assert.equal(await visible('.choice-verdict').count(), 0, tag);

    // A with retrieval: the best fit, with its three costs
    await press(root.locator('[data-fix-pick="rag"]'));
    const verdict = visible('.choice-verdict');
    assert.equal(await verdict.count(), 1, tag);
    assert.equal(await verdict.getAttribute('data-for'), 'a-rag', tag);
    assert.equal(await verdict.getAttribute('data-verdict'), 'fit', tag);
    assert.equal(await verdict.locator('.choice-costs > span').count(), 3, tag);
    assert.equal(await root.locator('.choice-hint').isVisible(), false, tag);
    // the picked fix wears its own colour
    await page.waitForFunction(() => getComputedStyle(document.querySelector('[data-fix-pick="rag"]')).color === 'rgb(44, 107, 166)');
    await press(root.locator('[data-fix-pick="tune"]'));
    assert.equal(await visible('.choice-verdict').getAttribute('data-verdict'), 'miss', tag);

    // another failure clears the pick; the seat move with RL draws twelve groups of eight attempts
    await press(root.locator('[data-case-pick="c"]'));
    assert.equal(await pressed('[data-fix-pick]'), 0, tag + ' a new failure clears the pick');
    assert.equal(await visible('.choice-verdict').count(), 0, tag);
    assert.equal(await visible('.feed-case-title').getAttribute('data-for'), 'c', tag);
    await press(root.locator('[data-fix-pick="rl"]'));
    const groups = visible('.choice-verdict .choice-group');
    assert.equal(await groups.count(), 12, tag);
    assert.equal(await visible('.choice-verdict .choice-group:not(.is-empty)').count(), 7, tag);
    assert.equal(await visible('.choice-verdict .choice-group i').count(), 96, tag);

    // where each fix lands: the drawing and the comparison for this width
    const shown = selector => page.locator(selector).evaluate(node => getComputedStyle(node).display !== 'none');
    assert.equal(await shown('.fix-map .map-wide'), !mobile, tag);
    assert.equal(await shown('.fix-map .map-narrow'), mobile, tag);
    assert.equal(await shown('.fix-compare .table-wrap'), !mobile, tag);
    assert.equal(await shown('.fix-cards'), mobile, tag);
    assert.equal(await page.locator('.fix-card').count(), 3, tag);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    assert.ok(wide <= 0, `${tag} scrolls sideways by ${wide}px`);
    assert.deepEqual(errors, [], tag);
    console.log(tag, 'which-fix case and fix map OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const lang of ['en', 'zh']) for (const mobile of [false, true]) await check(browser, lang, mobile);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
