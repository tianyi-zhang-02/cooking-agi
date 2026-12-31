const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

async function check(browser, base, english, mobile) {
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}),
    viewport: {width: mobile ? 390 : 1380, height: 844},
    reducedMotion: 'reduce'
  });
  try {
    const page = await context.newPage();
    const suffix = english ? '.html' : '.zh.html';
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    async function choose(name) {
      if (mobile) await page.locator('.topbar .menu').tap();
      const link = page.locator(mobile ? '.side .topbar-tabs' : '.topbar .topbar-tabs').getByRole('link', {name, exact: true});
      if (mobile) await link.tap(); else await link.click();
    }
    await page.goto(new URL('topics/agents' + suffix + '#all-topic-notes', base).href);
    await choose(english ? 'Self-check' : '自测题');
    // The menu button only works once the page's deferred scripts have run.
    await page.waitForURL(url => url.pathname.endsWith('/learn/self-check' + suffix));
    assert.equal(await page.locator('.side .lib-topic').count(), 0);
    if (mobile) await page.locator('.topbar .menu').tap();
    await page.locator('.check-tracks > summary').click();
    await page.locator('.check-nav a[href="#q-agents"]').click();
    await page.waitForURL(new URL('learn/self-check' + suffix + '#q-agents', base).href);
    if (mobile) assert.equal(await page.locator('.topbar .menu').getAttribute('aria-expanded'), 'false');
    await choose(english ? 'Notes' : '笔记');
    await page.waitForURL(new URL('topics/index' + suffix, base).href);
    await page.locator('#topic-transformer a.nl-open').click();
    await page.waitForURL(new URL('topics/transformer' + suffix, base).href);
    await page.locator('.topbar-brand').click();
    await page.waitForURL(new URL(english ? 'index.html?lang=en' : 'index.zh.html', base).href);
    assert.equal(await page.locator('.topbar .topbar-tabs [aria-current]').count(), 0);
    assert.deepEqual(errors, []);
    console.log(english ? 'en' : 'zh', mobile ? 'mobile' : 'desktop', 'section navigation OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const english of [false, true]) for (const mobile of [true, false])
      await check(browser, process.argv[2], english, mobile);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
