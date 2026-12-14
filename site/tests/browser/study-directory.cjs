const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium, devices} = require('playwright');

const [base, output] = process.argv.slice(2);
const target = relative => new URL(relative, base).href;

async function check(browser, lang, mobile) {
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}), viewport: {width:mobile ? 390 : 1360, height:mobile ? 844 : 900},
    deviceScaleFactor:1, reducedMotion:'reduce'
  });
  try {
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const suffix = lang === 'en' ? '.en.html' : '.html';
    const other = lang === 'en' ? '.html' : '.en.html';
    const checkWidth = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'no horizontal page scroll');
    const capture = async view => {
      if (output) await page.screenshot({path:path.join(output, [view, lang, mobile ? 'phone' : 'desktop'].join('-') + '.png')});
    };
    await page.goto(target('topics/index' + suffix));
    await checkWidth();
    assert.equal(await page.locator('.directory-shelf').count(), 3);
    assert.equal(await page.locator('.directory-shelf .home-topic').count(), 11);
    await capture('notes');
    await page.locator('.directory-jumps a').last().click();
    await page.waitForURL(url => url.hash === '#shelf-applications');
    await page.locator('.directory-jumps a').first().click();
    await page.locator('.directory-shelf a[href="transformer' + suffix + '"]').click();
    await page.locator('.article-body a[href$="multi-head-attention' + suffix + '"]').first().click();
    const entry = page.locator('.head-practice');
    const href = await entry.evaluate(link => link.href);
    assert.ok(href.includes('learn/self-check' + suffix + '#practice-note-'));
    assert.equal(await page.locator('.note-practice').evaluate(link => link.href), href);
    await entry.click();
    await page.waitForURL(href, {waitUntil: 'domcontentloaded'});
    const select = page.locator('#practice-scope');
    const note = new URL(href).hash.slice(10);
    assert.equal(await select.inputValue(), note);
    const rows = page.locator('[data-practice-note]:visible');
    assert.ok(await rows.count() > 1);
    assert.deepEqual(await rows.evaluateAll(nodes => [...new Set(nodes.map(row => row.dataset.practiceNote))]), [note]);
    assert.ok((await page.locator('.practice-source').getAttribute('href')).includes('multi-head-attention' + suffix));
    await checkWidth();
    await capture('self-check');
    await page.locator('.topbar .lang-btn').click();
    await page.waitForURL(target('learn/self-check' + other + '#practice-' + note));
    assert.equal(await select.inputValue(), note);
    await page.locator('.desk-change').click();
    await select.selectOption('inference');
    await page.waitForURL(url => url.hash === '#practice-inference');
    assert.deepEqual(await rows.evaluateAll(nodes => [...new Set(nodes.map(row => row.dataset.practiceTopic))]), ['inference']);
    await page.locator('.practice-options > summary').click();
    await page.locator('[data-qb-show="answered"]').click();
    if (await rows.count()) {
      await page.locator('[data-qb="random"]').click();
      assert.equal(await page.locator('.is-picked:visible').getAttribute('data-practice-topic'), 'inference');
      await page.locator('.is-picked summary').click();
      assert.ok(await page.locator('.is-picked .qa-answer').isVisible());
    }
    await page.goBack();
    assert.equal(await select.inputValue(), note);
    await page.goto(target('learn/self-check' + suffix + '#q-agents'));
    assert.equal(await select.inputValue(), '');
    assert.ok(await page.locator('#q-agents').isVisible());
    assert.ok(await rows.count() > 100);
    assert.deepEqual(errors, []);
    console.log(lang, mobile ? 'mobile' : 'desktop', 'catalogue, contextual questions, source, switch language, topic filter, Back and old anchor OK');
  } finally { await context.close(); }
}

(async () => {
  if (output) fs.mkdirSync(output, {recursive:true});
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try { for (const lang of ['zh','en']) for (const mobile of [true,false]) await check(browser,lang,mobile); }
  finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
