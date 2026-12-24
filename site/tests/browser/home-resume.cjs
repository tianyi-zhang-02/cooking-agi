const assert = require('node:assert/strict');
const fs = require('node:fs');
const {chromium, devices} = require('playwright');

const [base, fixtureFile, mode] = process.argv.slice(2);
const article = '00-foundations/from-linear-to-neural';
const suffix = lang => lang === 'en' ? '.html' : '.zh.html';
const target = path => new URL(path, base).href;

async function capture(browser) {
  const page = await browser.newPage();
  try {
    for (const [index, lang] of ['zh', 'en'].entries()) {
      await page.goto(target(article + suffix(lang)));
      await page.evaluate(({lang, index}) => {
        const id = document.querySelector('[data-reading-note]').dataset.progressId;
        const anchor = document.querySelectorAll('.article-body h2[id]')[index + 1].id;
        const updatedAt = new Date().toISOString();
        window.PreparationProgress.updateWorkspace({
          ['position-' + lang + '-' + id]: {anchor, updatedAt},
          ['bookmark-' + id]: {saved: true, updatedAt},
          ['visit-' + id]: {visitedAt: updatedAt, updatedAt}
        });
      }, {lang, index});
    }
    fs.writeFileSync(fixtureFile, await page.evaluate(() => window.PreparationProgress.exportBackup()), {flag: 'wx'});
  } finally { await page.close(); }
}

async function check(browser, backup, lang, mobile) {
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}), viewport: {width: mobile ? 390 : 1360, height: 844}, reducedMotion: 'reduce'
  });
  try {
    const page = await context.newPage();
    const home = target(lang === 'zh' ? 'index.zh.html' : 'index.html?lang=en');
    const records = JSON.parse(backup).workspace.records;
    const key = Object.keys(records).find(key => key.startsWith('position-' + lang + '-'));
    const note = target(article + suffix(lang));
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(home);
    const resume = page.locator('#shelf-resume');
    assert.equal(await resume.evaluate(link => link.href), target('my-reading' + suffix(lang)));
    assert.equal(await page.locator('.home-topics .home-list a').count(), 11);
    // under the search box: Start Core 75, Browse all notes (wide screens) and, once there is a place to return to, Resume
    const actions = page.locator('.shelf-actions a');
    assert.deepEqual(await actions.evaluateAll(links => links.map(link => link.href)),
      ['learn/plans/core-75', 'topics/index', 'my-reading'].map(path => target(path + suffix(lang))));
    assert.equal(await page.locator('.shelf-actions a:visible').count(), mobile ? 1 : 2);
    // the bar holds Notes and Self-check (beside Study plans) and My reading at its end
    const navigation = page.locator('.topbar .topbar-tabs a:not([href*="learn/plans/"]), .topbar .topbar-reading');
    if (!mobile) assert.deepEqual(await navigation.evaluateAll(links => links.map(link => link.href)),
      ['topics/index', 'learn/self-check', 'my-reading'].map(path => target(path + suffix(lang))));
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      document.querySelector('.shelf-actions .home-button').getBoundingClientRect().bottom <= innerHeight &&
      document.querySelector('.home-plans').getBoundingClientRect().top >= document.querySelector('.home-hook').getBoundingClientRect().bottom &&
      document.querySelector('.home-topics').getBoundingClientRect().top >= document.querySelector('.home-plans').getBoundingClientRect().bottom &&
      [...document.querySelectorAll('.home-list a,.home-practice a,.shelf-home .home-button')].every(link => link.offsetHeight >= 44)));
    if (mobile) assert.ok(await page.locator('.shelf-actions a:visible').evaluateAll(links => links.every(link => link.offsetHeight >= 44)));
    assert.equal(await page.evaluate(data => window.PreparationProgress.importBackup(data).persisted, backup), true);
    await page.reload();
    const restored = await page.evaluate(() => JSON.parse(window.PreparationProgress.exportBackup()).workspace.records);
    for (const [id, value] of Object.entries(records)) {
      if (id !== 'library-migrated') assert.deepEqual(restored[id], value, id);
    }
    async function follow(anchor) {
      await resume.locator('small:visible').waitFor();
      assert.equal(decodeURIComponent(new URL(await resume.evaluate(link => link.href)).hash.slice(1)), anchor);
      await resume.click();
      await page.waitForURL(url => url.href.split('#')[0] === note && decodeURIComponent(url.hash.slice(1)) === anchor);
      await page.waitForFunction(anchor => {
        const bounds = document.getElementById(anchor).getBoundingClientRect();
        return bounds.top >= document.querySelector('.topbar').getBoundingClientRect().bottom - 2 && bounds.bottom <= innerHeight;
      }, anchor);
    }
    await follow(records[key].anchor);
    await page.evaluate(() => document.fonts.ready);
    const next = await page.locator('.article-body h2[id]').nth(3).evaluate(heading => {
      window.scrollTo(0, scrollY + heading.getBoundingClientRect().top - 100);
      return heading.id;
    });
    await page.waitForFunction(({key, next}) => window.PreparationProgress.getState().workspace.records[key]?.anchor === next, {key, next});
    const point = await page.locator('.topbar-brand').evaluate(link => {
      const box = link.getBoundingClientRect();
      const x = box.left + box.width / 2, y = box.top + box.height / 2;
      return link.contains(document.elementFromPoint(x, y)) ? [x, y] : null;
    });
    assert.ok(point, 'the home link is reachable without moving the article');
    if (mobile) await page.touchscreen.tap(...point);
    else await page.mouse.click(...point);
    await page.waitForURL(home);
    await follow(next);
    assert.deepEqual(errors, []);
    console.log(lang, mobile ? 'mobile' : 'desktop', 'old backup round-trip and actual section resume OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    if (mode === 'capture') await capture(browser);
    else for (const lang of ['zh', 'en']) for (const mobile of [false, true])
      await check(browser, fs.readFileSync(fixtureFile, 'utf8'), lang, mobile);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
