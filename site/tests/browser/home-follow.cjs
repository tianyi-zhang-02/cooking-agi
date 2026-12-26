const assert = require('node:assert/strict');
const {chromium} = require('playwright');

async function checkPage(browser, base, language, width) {
  const phone = width < 600;
  const context = await browser.newContext({viewport: {width, height: 844}, isMobile: phone, hasTouch: phone, reducedMotion: 'reduce'});
  try {
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const home = new URL(language === 'zh' ? 'index.zh.html' : 'index.html', base);
    // a first visit: no reading records (opening a note writes one, and then the home greets a returning reader).
    // Cleared on the home itself: a note writes where it was read as it is left.
    const firstVisit = async () => {
      await page.goto(home.href);
      await page.evaluate(() => localStorage.clear());
      await page.reload();
      assert.equal(await page.evaluate(() => document.documentElement.classList.contains('reader-back')), false);
    };
    await page.goto(home.href);
    // every worked guide is a visible row on the three ways' band: no tabs to pick first
    assert.equal(await page.locator('.way-guides a:visible').count(), 3);
    const suffix = language === 'zh' ? '.zh.html' : '.html';
    const paths = [
      ['prepare-mle', 'mle-interview'],
      ['prepare-llm', 'llm-interview'],
      ['prepare-serving', 'inference-serving'],
      ['start-here', 'start-small'],
    ];
    let starterId;
    for (const [id, slug] of paths) {
      await firstVisit();
      // Starting out is the first note of Core 75: the plan's card's button opens it
      const guide = page.locator(id === 'start-here' ? '.way-plan:has(#start-here) .way-start' : '.way-guides li:has(#' + id + ') > a');
      assert.equal(await guide.count(), 1);
      // the plan's card opens its first note inside the plan (?plan=core-75); a guide is no plan
      const target = 'learn/' + slug + suffix + (id === 'start-here' ? '?plan=core-75' : '');
      assert.equal(new URL(await guide.getAttribute('href'), home).href, new URL(target, home).href);
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
      if (phone) await guide.tap();
      else await guide.click();
      await page.waitForURL(url => url.href === new URL(target, home).href);
      const body = page.locator('.article-body');
      assert.match(await page.locator('.head-meta').innerText(), /6 (步练习|steps)/);
      assert.equal(await body.locator('h2').count(), 6);
      const steps = body.locator(':scope > details');
      assert.equal(await steps.count(), 6);
      assert.equal(await body.locator(':scope > details[open]').count(), 0);
      if (phone && language === 'zh') {
        const title = page.locator('.article-head h1');
        assert.ok(await title.evaluate(node => node.clientHeight <= Math.ceil(parseFloat(getComputedStyle(node).lineHeight))));
      }
      if (slug === 'start-small') {
        assert.equal(await body.locator('pre:visible').count(), 0);
        await body.locator('details').filter({has: page.locator('pre')}).locator('summary').click();
        assert.equal(await body.locator('pre:visible').count(), 2);
        await body.locator('.practice-times summary').click();
        const schedules = body.locator('.practice-times .table-wrap');
        assert.equal(await schedules.count(), 3);
        for (const schedule of await schedules.all()) {
          assert.ok(await schedule.evaluate(node => node.scrollWidth <= node.clientWidth));
          if (phone) assert.ok((await schedule.boundingBox()).width >= width - 64);
        }
        await body.locator('.home-start summary').click();
        const start = body.locator('.home-start-link').first();
        starterId = await start.getAttribute('data-progress-id');
        assert.ok(starterId);
        const [number, title] = await start.locator('span').evaluateAll(spans => spans.map(span => span.getBoundingClientRect().toJSON()));
        assert.ok(number.right <= title.left && Math.abs(number.y - title.y) < 10);
        assert.ok((await start.boundingBox()).height >= 44);
      } else {
        await steps.nth(1).locator('summary').click();
        await body.locator('details[open] pre').first().waitFor();
      }
      if (slug === 'inference-serving' || slug === 'start-small') {
        for (const index of slug === 'start-small' ? [2] : [0, 2]) {
          const step = steps.nth(index);
          await step.locator('summary').click();
          const table = step.locator('.table-wrap');
          await table.waitFor();
          assert.ok(await table.evaluate(node => node.scrollWidth <= node.clientWidth));
          if (language === 'en') {
            const wordsFit = await table.locator('th').evaluateAll(headers => headers.every(header => {
              const range = document.createRange();
              for (const word of header.textContent.matchAll(/\S+/g)) {
                range.setStart(header.firstChild, word.index);
                range.setEnd(header.firstChild, word.index + word[0].length);
                if (range.getClientRects().length > 1) return false;
              }
              return true;
            }));
            assert.ok(wordsFit, 'Keep short table headings readable on narrow screens');
          }
        }
      }
      assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    }
    await firstVisit();
    assert.equal(await page.locator('.home-start-link').count(), 0);
    // every topic is a visible row with its note count, under its group: nothing folded
    const topics = page.locator('.topic-column li a');
    assert.equal(await topics.count(), 11);
    assert.equal(await page.locator('.topic-column li a:visible').count(), 11);
    for (const meta of await topics.locator('.topic-count').allTextContents()) assert.match(meta, /^\d+$/);
    assert.equal(await page.locator('.topic-read:visible').count(), 0);
    assert.ok(await topics.evaluateAll(links => links.every(link => link.offsetHeight >= 44)));
    // the card beside the title: the uphill step shows first, the other rate is one tap away, no script needed;
    // each answer is a verdict (No when the loss rises, Yes when it falls)
    const calculation = page.locator('#first-calculation');
    const shown = () => calculation.locator('.hook-answer:visible').allTextContents();
    assert.equal(await page.locator('.home-demo').count(), 0);
    assert.deepEqual((await shown()).map(text => text.includes('40')), [true]);
    const rates = calculation.locator('.hook-seg label');
    for (const [index, value] of [[0, '0.625'], [1, '40']]) {
      if (phone) await rates.nth(index).tap();
      else await rates.nth(index).click();
      const answers = await shown();
      assert.equal(answers.length, 1);
      assert.ok(answers[0].includes(value), answers[0]);
      assert.equal(await calculation.locator('.hook-answer:visible').getAttribute('class'), 'hook-answer ' + (index ? 'is-bad' : 'is-good'));
      assert.equal(await calculation.locator('g[data-step]:visible').count(), 1);
    }
    assert.ok((await calculation.boundingBox()).width <= width);
    // old links still land on their place: the first plan (Starting out), the card, the topic list
    for (const [anchor, shown] of [['start-here', '.way-plan .way-kicker'], ['first-calculation', '.hook-top'], ['whats-inside', '#home-topics-title']]) {
      await page.goto(new URL('#' + anchor, page.url()).href);
      await page.locator('#' + anchor).waitFor({state: 'attached'});
      await page.waitForFunction(selector => {
        const box = document.querySelector(selector).getBoundingClientRect();
        return box.top >= document.querySelector('.topbar').getBoundingClientRect().bottom && box.bottom < innerHeight;
      }, shown);
    }
    // Watch project and Follow author sit in the footer row; the Recently updated heading links to itself
    const github = page.locator('.home-foot nav a[href="https://github.com/tianyi-zhang-02/cooking-agi"], .home-foot nav a[href="https://github.com/tianyi-zhang-02"]');
    assert.deepEqual(await github.evaluateAll(items => items.map(item => item.getAttribute('href'))), [
      'https://github.com/tianyi-zhang-02/cooking-agi', 'https://github.com/tianyi-zhang-02', 'https://github.com/tianyi-zhang-02/cooking-agi'
    ]);
    const links = page.locator('#recently-updated a');
    assert.equal(await links.getAttribute('href'), '#recently-updated');
    for (const link of [...await links.all(), ...await github.all()]) {
      const box = await link.boundingBox();
      assert.ok(box && box.height >= 44 && box.x >= 0 && box.x + box.width <= width + 1);
    }
    const saved = await page.evaluate(id => {
      const key = 'bookmark-' + id;
      const record = {saved: true, updatedAt: '2026-11-30T12:00:00.000Z'};
      window.PreparationProgress.updateWorkspace({[key]: record});
      return {key, record};
    }, starterId);
    if (phone) await links.first().tap();
    else {
      await links.first().focus();
      await links.first().press('Enter');
    }
    await page.waitForURL(url => url.hash === '#recently-updated');
    await page.waitForFunction(() => {
      const rect = document.getElementById('recently-updated').getBoundingClientRect();
      return rect.top >= document.querySelector('.topbar').getBoundingClientRect().bottom && rect.bottom < innerHeight;
    });
    const row = page.locator('.home-update-link').first();
    const destination = await row.getAttribute('href');
    await row.locator('time').click();
    assert.equal(new URL(page.url()).pathname, new URL(destination, home).pathname);
    await page.goBack();
    assert.equal(new URL(page.url()).hash, '#recently-updated');
    const after = await page.evaluate(({key}) => JSON.parse(window.PreparationProgress.exportBackup()).workspace.records[key], saved);
    assert.deepEqual(after, saved.record);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.deepEqual(errors, []);
  } finally { await context.close(); }
}

(async () => {
  const base = process.argv[2];
  if (!base) throw Error('Pass the served site root with its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const language of ['en', 'zh']) {
      for (const width of [320, 390, 1380]) await checkPage(browser, base, language, width);
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
