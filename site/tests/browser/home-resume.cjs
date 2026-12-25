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
    assert.equal(await page.locator('.topic-column li a').count(), 11);
    // a first visit: under the search box, Start Core 75 and (wide screens) Browse all notes
    assert.equal(await page.locator('.home-back').isVisible(), false);
    const actions = page.locator('.shelf-actions a');
    assert.deepEqual(await actions.evaluateAll(links => links.map(link => link.href)),
      ['learn/plans/core-75', 'topics/index'].map(path => target(path + suffix(lang))));
    assert.equal(await page.locator('.shelf-actions a:visible').count(), mobile ? 1 : 2);
    // the bar holds Notes and Self-check (beside Study plans) and My reading at its end
    const navigation = page.locator('.topbar .topbar-tabs a:not([href*="learn/plans/"]), .topbar .topbar-reading');
    if (!mobile) assert.deepEqual(await navigation.evaluateAll(links => links.map(link => link.href)),
      ['topics/index', 'learn/self-check', 'my-reading'].map(path => target(path + suffix(lang))));
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      document.querySelector('.shelf-actions .home-button').getBoundingClientRect().bottom <= innerHeight &&
      document.querySelector('.home-ways').getBoundingClientRect().top >= document.querySelector('.home-hook').getBoundingClientRect().bottom &&
      document.querySelector('.home-topics').getBoundingClientRect().top >= document.querySelector('.home-ways').getBoundingClientRect().bottom &&
      [...document.querySelectorAll('.topic-column li a,.way-guides a,.home-first .home-button')].every(link => link.offsetHeight >= 44)));
    if (mobile) assert.ok(await page.locator('.shelf-actions a:visible').evaluateAll(links => links.every(link => link.offsetHeight >= 44)));
    assert.equal(await page.evaluate(data => window.PreparationProgress.importBackup(data).persisted, backup), true);
    await page.reload();
    const restored = await page.evaluate(() => JSON.parse(window.PreparationProgress.exportBackup()).workspace.records);
    for (const [id, value] of Object.entries(records)) {
      if (id !== 'library-migrated') assert.deepEqual(restored[id], value, id);
    }
    // a returning reader: the note to continue, the progress card and the reading lists replace the first visit's screen
    assert.equal(await page.locator('.home-hero').isVisible(), false);
    assert.equal(await page.locator('.home-ways').isVisible(), false);
    await page.locator('.back-continue').waitFor();
    const facts = await page.evaluate(() => ({
      title: document.querySelector('[data-resume-title]').textContent,
      at: document.querySelector('[data-resume-at]').textContent,
      squares: document.querySelectorAll('.back-squares i').length,
      notes: [...document.querySelectorAll('.topic-count')].reduce((sum, node) => sum + Number(node.textContent), 0),
      half: document.querySelectorAll('.back-squares i.is-half').length,
      saved: document.querySelectorAll('[data-lib-list="home-saved"] .lib-item').length,
      recent: document.querySelectorAll('[data-lib-list="home-recent"] .lib-item').length,
      search: document.querySelector('.front-form')?.closest('.home-back') !== null,
    }));
    assert.ok(facts.title.length > 0);
    assert.match(facts.at, lang === 'zh' ? /^第 \d+ \/ \d+ 节 · / : /^Section \d+ of \d+ · /);
    assert.equal(facts.squares, facts.notes);
    assert.ok(facts.half >= 1);
    assert.equal(facts.saved, 1);
    assert.ok(facts.recent >= 1);
    assert.ok(facts.search, 'the search box moves into the returning reader\'s first screen');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth &&
      [...document.querySelectorAll('.home-returning .home-button,.reading-box .lib-item,.home-strip a')].every(link => link.offsetHeight >= 44)));
    async function follow(anchor) {
      await page.waitForFunction(anchor => decodeURIComponent(new URL(document.getElementById('shelf-resume').href).hash.slice(1)) === anchor, anchor);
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
