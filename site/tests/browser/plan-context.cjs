// A note opened from a study plan (?plan=core-75; site/study_plans.py, the first script in template.html,
// static/plan-context.css): the plan's line replaces the topic line, the top bar lights Study plans, the end turns
// to the plan's neighbours, and the plan stays on through those turns and a language switch. Without the query,
// or with a plan the note is not in, the note reads as before. Nothing scrolls sideways on a phone.
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2].replace(/\/?$/, '/');

async function check(browser, lang, mobile) {
  const suffix = lang === 'en' ? '.html' : '.zh.html';
  const tag = `${lang} ${mobile ? 'phone' : 'desktop'}`;
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}), viewport: {width: mobile ? 390 : 1360, height: mobile ? 844 : 900},
    deviceScaleFactor: 1, reducedMotion: 'reduce'
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const count = (n) => lang === 'en' ? `${n} of 75` : `第 ${n} / 75 篇`;
  const shown = selector => page.locator(selector).first().evaluate(node => getComputedStyle(node).display !== 'none');
  const tab = key => page.locator(`.topbar .topbar-tabs a[data-tab="${key}"]`);
  const lit = async key => (await tab(key).getAttribute('class') || '').split(/\s+/).includes('active') && await tab(key).getAttribute('aria-current') === 'page';
  try {
    // the plan page opens its eighth note inside the plan
    await page.goto(new URL(`learn/plans/core-75${suffix}`, base).href);
    const row = page.locator('a.plan-row').nth(7);
    assert.match(await row.getAttribute('href'), /multi-head-attention[^"]*\?plan=core-75$/, tag);
    await row.click();
    await page.waitForURL(/multi-head-attention.*\?plan=core-75/);
    assert.equal(await page.locator('html').getAttribute('data-plan'), 'core-75', tag);
    assert.ok(await shown('.article-head .plan-context.plan-on'), tag + ' plan line shows');
    assert.equal(await shown('.article-head .crumbs'), false, tag + ' topic line steps aside');
    assert.equal((await page.locator('.plan-context-count').textContent()).trim(), count(8), tag);
    assert.ok(await lit('plans'), tag + ' Study plans is lit');
    assert.equal(await lit('notes'), false, tag);
    assert.ok(await shown('.note-end .plan-turn.plan-on'), tag + ' the end turns inside the plan');
    assert.equal(await shown('.note-end .page-turn:not(.plan-turn)'), false, tag);
    assert.match(await page.locator('.plan-turn .page-turn-next').getAttribute('href'), /residual-connections[^"]*\?plan=core-75$/, tag);
    assert.match(await page.locator('.plan-turn .page-turn-prev').getAttribute('href'), /embeddings-and-similarity[^"]*\?plan=core-75$/, tag);
    if (mobile) {
      assert.equal(await shown('.plan-context-ticks'), false, tag + ' the ticks give way on a phone');
      const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      assert.ok(wide <= 0, `${tag} scrolls sideways by ${wide}px`);
    }

    // the line's next step and the end's turn both stay in the plan
    await page.locator('.plan-context [data-plan-step="next"]').click();
    await page.waitForURL(/residual-connections.*\?plan=core-75/);
    assert.equal((await page.locator('.plan-context-count').textContent()).trim(), count(9), tag);
    await page.locator('.plan-turn .page-turn-next').click();
    await page.waitForURL(/normalization.*\?plan=core-75/);
    assert.equal((await page.locator('.plan-context-count').textContent()).trim(), count(10), tag);
    assert.ok(await lit('plans'), tag);

    // switching the language keeps the plan
    await page.locator('.topbar [data-language-switch]').click();
    await page.waitForURL(/normalization.*plan=core-75/);
    assert.ok(await shown('.article-head .plan-context.plan-on'), tag + ' plan line survives the language switch');

    // the plan's ends: no previous before the first note, no next after the last
    await page.goto(new URL(`learn/start-small${suffix}?plan=core-75`, base).href);
    assert.equal(await page.locator('.plan-context [data-plan-step="prev"]').count(), 0, tag);
    assert.equal(await page.locator('.plan-turn .page-turn-prev').count(), 0, tag);

    // the same note without the plan, or with a plan it is not in, reads as before
    for (const query of ['', '?plan=no-such-plan']) {
      await page.goto(new URL(`00-foundations/core/multi-head-attention${suffix}${query}`, base).href);
      assert.equal(await page.locator('html').getAttribute('data-plan'), null, `${tag} ${query}`);
      assert.ok(await shown('.article-head .crumbs'), `${tag} ${query} topic line`);
      assert.equal(await shown('.article-head .plan-context'), false, `${tag} ${query}`);
      assert.ok(await lit('notes'), `${tag} ${query} Notes stays lit`);
      assert.ok(await shown('.note-end .page-turn:not(.plan-turn)'), `${tag} ${query} topic turns`);
    }
    // a note outside the plan carries no plan line at all
    await page.goto(new URL(`00-foundations/core/bert${suffix}?plan=core-75`, base).href);
    assert.equal(await page.locator('[data-plan-context]').count(), 0, tag);
    assert.ok(await lit('notes'), tag);
    assert.deepEqual(errors, [], tag);
    console.log(`${tag} plan context OK`);
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const lang of ['en', 'zh']) for (const mobile of [false, true]) await check(browser, lang, mobile);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exit(1); });
