const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

async function check(browser, base, mobile, english) {
  const context = await browser.newContext(mobile ? devices['Pixel 7'] : {viewport: {width: 1390, height: 900}});
  try {
    const page = await context.newPage();
    const suffix = english ? '.en.html' : '.html';
    const url = new URL('00-foundations/core/multi-head-attention' + suffix + '#coffee-receipt', base);
    const receipt = page.locator('.coffee-slip');
    const anchor = page.locator('#coffee-receipt');
    const script = '**/static/coffee.js*';
    await page.route(script, route => route.fulfill({contentType: 'text/javascript', body: ''}), {times: 1});
    await page.goto(url.href);
    await page.evaluate(() => document.fonts.ready);
    await anchor.evaluate(node => node.scrollIntoView({block: 'start', behavior: 'instant'}));
    const before = (await anchor.boundingBox()).y;
    assert.ok(before > 50 && before < 120);
    const source = await page.locator('script[src*="/static/coffee.js"]').evaluate(node => node.src);
    await page.addScriptTag({url: source});
    await receipt.waitFor();
    async function checkPosition() {
      const top = (await receipt.boundingBox()).y;
      assert.ok(Math.abs(top - before) < 24, `receipt moved from ${before} to ${top} on ${page.url()}`);
    }
    await checkPosition();
    const activate = locator => mobile ? locator.tap() : locator.click();
    await activate(receipt.locator('button'));
    const math = receipt.locator('.coffee-math');
    assert.match(await math.innerText(), /3\.5$/);
    await activate(receipt.locator('a'));
    await page.waitForURL(new URL('00-foundations/deep-dives/training-step' + suffix + '#coffee-receipt', base).href);
    await page.goBack();
    await page.waitForURL(url.href);
    await receipt.waitFor();
    await checkPosition();
    assert.match(await math.innerText(), /3\.5$/);
    console.log(mobile ? 'mobile' : 'desktop', suffix, 'late receipt and history return OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const mobile of [true, false]) for (const english of [true, false])
      await check(browser, process.argv[2], mobile, english);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
