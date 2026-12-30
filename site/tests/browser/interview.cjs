// Interview 50 (learn/plans/interview-50, site/interview.py). A first visit shows no progress; "Got it" marks a
// question, counts it, moves the button on and survives a reload, on the catalog card too; the filter and the
// random pick follow the marks; a link to a question opens it; without JavaScript every answer still opens.
// Usage: node site/tests/browser/interview.cjs http://127.0.0.1:8000/
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const at = path => new URL(path, process.argv[2]).href;
const PAGES = {en: 'learn/plans/interview-50.html', zh: 'learn/plans/interview-50.zh.html'};

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  const errors = [];
  async function run(lang, options) {
    const context = await browser.newContext({...options, reducedMotion: 'reduce'});
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(at(PAGES[lang]));
    const item = id => page.locator(`[data-iq="${id}"]`);
    const label = () => page.locator('[data-iq-go-label]').innerText();
    const shown = () => page.locator('[data-iq]:visible').count();
    const count = name => page.locator(`[data-iq-count="${name}"]`).innerText();
    assert.equal(await shown(), 50);
    assert.equal(await page.locator('.plan-tally').isVisible(), false);
    assert.match(await label(), /1/);

    // open the first question from the button, then mark it
    await page.locator('[data-iq-go]').click();
    assert.equal(await item('sqrt-dk').evaluate(node => node.open), true);
    await item('sqrt-dk').locator('[data-iq-got]').click();
    assert.equal(await item('sqrt-dk').evaluate(node => node.open), false);
    assert.match(await label(), /2/);
    assert.match(await page.locator('.plan-count').innerText(), /1\D+50/);
    await page.reload();
    assert.equal(await count('known'), '1');
    assert.equal(await item('sqrt-dk').locator('summary').evaluate(node => node.classList.contains('is-done')), true);

    // the filter
    await page.locator('[data-iq-filter="known"]').click();
    assert.equal(await shown(), 1);
    await page.locator('[data-iq-filter="left"]').click();
    assert.equal(await shown(), 49);
    await item('separate-q-k').locator('summary').click();
    await item('separate-q-k').locator('[data-iq-got]').click();
    assert.equal(await shown(), 48);

    // a random question is one not yet known, and opens
    await page.locator('[data-iq-random]').click();
    const picked = await page.locator('[data-iq][open]').evaluateAll(nodes => nodes.map(node => node.dataset.iq));
    assert.equal(picked.length, 1);
    assert.ok(!['sqrt-dk', 'separate-q-k'].includes(picked[0]));

    // taking a mark back
    await page.locator('[data-iq-filter="known"]').click();
    await item('sqrt-dk').locator('summary').click();
    await item('sqrt-dk').locator('[data-iq-again]').click();
    assert.equal(await count('known'), '1');
    await page.locator('[data-iq-filter="all"]').click();

    // the note's section, a link to one question, and the catalog card
    const href = await item('lora-memory').locator('.iq-foot a').getAttribute('href');
    const target = new URL(href, page.url());
    assert.ok((await (await page.request.get(target.href)).text()).includes(`id="${decodeURIComponent(target.hash.slice(1))}"`));
    await page.goto(at(PAGES[lang]) + '#temperature');
    await page.waitForFunction(() => document.querySelector('[data-iq="temperature"]').open);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'no sideways scroll');
    await page.locator('.plan-crumbs a').click();
    await page.waitForSelector('[data-iq-card] [data-iq-progress]:not([hidden])');
    assert.match(await page.locator('[data-iq-card]').innerText(), /1\D+50/);
    await context.close();
    console.log(lang, options.viewport.width, 'OK');
  }
  try {
    const phone = {...devices['Pixel 7'], viewport: {width: 390, height: 844}};
    await Promise.all([run('en', {viewport: {width: 1360, height: 900}}), run('zh', phone)]);
    const plain = await browser.newContext({javaScriptEnabled: false, viewport: {width: 1360, height: 900}});
    const page = await plain.newPage();
    await page.goto(at(PAGES.en));
    assert.equal(await page.locator('.interview-plan button:visible').count(), 0);
    await page.locator('[data-iq="rope"] summary').click();
    assert.ok(await page.locator('[data-iq="rope"] .iq-say').isVisible());
    assert.deepEqual(errors, []);
    console.log('no script OK');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
