const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

async function check(browser, base, language, mobile) {
  const context = await browser.newContext({...(mobile ? devices['Pixel 7'] : {}), viewport: {width: mobile ? 390 : 1380, height: 844}, reducedMotion: 'reduce'});
  try {
    const page = await context.newPage();
    const suffix = language === 'en' ? '.en.html' : '.html';
    const home = new URL('topics/agents' + suffix + '#all-topic-notes', base);
    await page.goto(home.href);
    const button = page.locator('[data-topic-index] [data-deep-toggle]').first();
    await button.click();
    const parent = await button.getAttribute('data-deep-toggle');
    const row = page.locator('[data-deep-of="' + parent + '"]').first();
    await row.evaluate(el => el.scrollIntoView({block: 'center', behavior: 'instant'}));
    const top = await row.evaluate(el => el.getBoundingClientRect().top);
    for (const back of ['browser', 'link', 'other-language-browser', 'other-language-link']) {
      const trigger = page.locator('.topbar [data-search-open]');
      const bounds = await trigger.boundingBox();
      const x = bounds.x + bounds.width / 2, y = bounds.y + bounds.height / 2;
      if (mobile) await page.touchscreen.tap(x, y); else await page.mouse.click(x, y);
      const dialog = page.locator('.note-search[open]');
      await dialog.locator('input').fill('NoPE');
      const crossLanguage = back.startsWith('other-language');
      const targetLanguage = crossLanguage ? (language === 'en' ? 'zh' : 'en') : language;
      if (crossLanguage) await dialog.locator('[data-search-scope="all"]').click();
      const hit = dialog.locator('a[href*="nope-and-order"][lang="' + targetLanguage + '"]').first();
      assert.equal(await hit.locator('.note-search-depth').innerText(), language === 'en' ? 'Deep dive' : '深读');
      await hit.click();
      await page.waitForURL(url => url.pathname.endsWith('nope-and-order' + (targetLanguage === 'en' ? '.en.html' : '.html')));
      if (back.endsWith('browser')) await page.goBack();
      else await page.locator('.topic-return-link').click({timeout:4000});
      await page.waitForURL(url => url.pathname === home.pathname);
      assert.equal(await button.getAttribute('aria-expanded'), 'true');
      await page.waitForFunction(({parent, top}) => {
        const row = document.querySelector('[data-deep-of="' + parent + '"]');
        return !document.querySelector('.note-search[open]') && Math.abs(row.getBoundingClientRect().top - top) < 40;
      }, {parent, top}, {timeout:4000}).catch(async error => {
        const info = await row.evaluate(el => ({top: el.getBoundingClientRect().top, saved: history.state?.topicView,
          scroll: scrollY, hash: location.hash, modal: !!document.querySelector('.note-search[open]')}));
        throw new Error(language + ' ' + back + ' expected ' + top + ', got ' + JSON.stringify(info), {cause:error});
      });
    }
    console.log(language, mobile ? 'mobile' : 'desktop', 'search, Back and return link OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try {
    for (const language of ['zh','en']) for (const mobile of [true,false]) await check(browser, process.argv[2], language, mobile);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
