const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium} = require('playwright');

// GitHub Pages serves this site under its base path and answers every missing address there with
// 404.html (status 404). The tests serve _site at the root of a port, so the browser does that
// mapping itself: <base path>X -> <port>/X, and a 404 becomes the site's 404 page.
const nav = fs.readFileSync(path.join(__dirname, '../../nav.toml'), 'utf8');
const basePath = nav.match(/^base_url\s*=\s*"([^"]+)"/m)[1].replace(/\/$/, '') + '/';

async function servedLikePages(context, base) {
  const origin = new URL(base).origin;
  await context.route(url => url.origin === origin && url.pathname.startsWith(basePath), async route => {
    const request = new URL(route.request().url());
    const response = await route.fetch({url: new URL(request.pathname.slice(basePath.length) + request.search, base).href});
    if (response.status() !== 404) return route.fulfill({response});
    const notFound = await route.fetch({url: new URL('404.html', base).href, method: 'GET'});
    return route.fulfill({status: 404, contentType: 'text/html; charset=utf-8',
      body: route.request().method() === 'HEAD' ? '' : await notFound.text()});
  });
}

async function checkMissing(browser, base, width) {
  const phone = width < 600;
  const context = await browser.newContext({viewport: {width, height: phone ? 844 : 900}, isMobile: phone, hasTouch: phone});
  try {
    await servedLikePages(context, base);
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const address = new URL(basePath + 'learn/no/such/page.html#part', base).href;
    const response = await page.goto(address);
    assert.equal(response.status(), 404);
    assert.equal(await page.locator('h1').innerText(), 'Page not found');
    assert.equal(await page.evaluate(() => document.documentElement.lang), 'en');
    // two folders deep, every stylesheet and script still loads: their addresses are absolute
    await page.waitForLoadState('networkidle');
    assert.ok(await page.evaluate(() => [...document.querySelectorAll('link[rel=stylesheet][href^="/"]')].every(link => link.sheet)));
    assert.equal(await page.evaluate(() => typeof window.SITE), 'object');
    const relative = await page.evaluate(base => [...document.querySelectorAll('a[href], script[src], link[href]')]
      .map(node => node.getAttribute('href') || node.getAttribute('src'))
      .filter(value => !/^(#|https?:|data:)/.test(value) && !value.startsWith(base)), basePath);
    assert.deepEqual(relative, []);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    // an address that is not a file-name guess stays where it is
    await page.waitForTimeout(800);
    assert.equal(page.url(), address);
    // search runs from the page itself
    const search = page.locator('.not-found-links button[data-search-open]');
    assert.ok(await search.isVisible());
    await search.click();
    await page.waitForSelector('#note-search[open]');
    assert.deepEqual(errors, []);
  } finally {
    // a guess can still be fetching the page it moved to: drop those routes before closing
    await context.unrouteAll({behavior: 'ignoreErrors'});
    await context.close();
  }
}

async function checkGuesses(browser, base) {
  const context = await browser.newContext({viewport: {width: 1360, height: 900}});
  try {
    await servedLikePages(context, base);
    const page = await context.newPage();
    // GitHub file names lead to their page in that file's language, keeping the #section: X.en.md is
    // English at X.html, X.md Chinese at X.zh.html, a folder's README.md Chinese, the repository's English
    const guesses = [['topics/README.en.html', 'en', 'topics/index.html'], ['topics/README.en.md', 'en', 'topics/index.html'],
      ['topics/README.md', 'zh-Hans', 'topics/index.zh.html'], ['README.zh.md', 'zh-Hans', 'index.zh.html'],
      ['README.md', 'en', 'index.html'], ['04-search/rag-evidence.md', 'zh-Hans', '04-search/rag-evidence.zh.html'],
      ['04-search/rag-evidence.en.md', 'en', '04-search/rag-evidence.html']];
    const follow = async (guess, language, address) => {
      const from = new URL(basePath + guess, base);
      await page.goto(from.href + '#start');
      await page.waitForURL(url => url.pathname !== from.pathname);
      const landed = new URL(page.url());
      assert.equal(landed.pathname, basePath + address, guess);
      assert.equal(landed.hash, '#start', guess);
      assert.equal(await page.evaluate(() => document.documentElement.lang), language, guess);
      assert.notEqual(await page.locator('h1').first().innerText(), 'Page not found', guess);
    };
    for (const [guess, language, address] of guesses) await follow(guess, language, address);
    // a file name with no page behind it stays on the 404 page
    const nothing = new URL(basePath + 'topics/no-such-note.md', base).href;
    await page.goto(nothing);
    await page.waitForTimeout(800);
    assert.equal(page.url(), nothing);
    assert.equal(await page.locator('h1').innerText(), 'Page not found');

    // with 中文 saved (the 404 page's own switch): a missing address still shows the 404 page, an
    // English file name still opens English, and the rest follow the saved choice
    await page.locator('.topbar [data-language-switch]').click();
    await page.waitForURL(url => url.pathname === basePath + 'index.zh.html');
    const deep = new URL(basePath + 'learn/no/such/page.html#part', base).href;
    const response = await page.goto(deep);
    assert.equal(response.status(), 404);
    await page.waitForTimeout(800);
    assert.equal(page.url(), deep);
    assert.equal(await page.locator('h1').innerText(), 'Page not found');
    for (const [guess, language, address] of [['04-search/rag-evidence.en.md', 'en', '04-search/rag-evidence.html'],
      ['topics/README.en.md', 'en', 'topics/index.html'], ['README.md', 'zh-Hans', 'index.zh.html'],
      ['04-search/rag-evidence.md', 'zh-Hans', '04-search/rag-evidence.zh.html']]) {
      await follow(guess, language, address);
      assert.equal(new URL(page.url()).searchParams.get('lang'), language === 'en' ? 'en' : null, guess);
    }
  } finally {
    // a guess can still be fetching the page it moved to: drop those routes before closing
    await context.unrouteAll({behavior: 'ignoreErrors'});
    await context.close();
  }
}

(async () => {
  const base = process.argv[2];
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    await checkMissing(browser, base, 1360);
    await checkMissing(browser, base, 390);
    await checkGuesses(browser, base);
  } finally {
    await browser.close();
  }
  console.log('not-found: ok');
})().catch(error => {
  console.error(error);
  process.exit(1);
});
