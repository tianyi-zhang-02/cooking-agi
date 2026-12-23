const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const [base, dir, filter, onlyGuide] = process.argv.slice(2);
const guides = [
  ['llm-interview', 'evaluation', ['notice', 'values', 'targets', 'cutoff', 'preference', 'replay']],
  ['inference-serving', 'benchmark', ['pairs', 'blocks', 'queue', 'reuse', 'clock', 'goodput']],
  ['multimodal', 'modality-checks', ['pixel', 'album', 'rows', 'label', 'prefix', 'check']]
];

async function check(browser, guide, width, english) {
  const [slug, end, steps] = guide;
  const lang = english ? 'en' : 'zh';
  const mobile = width < 720;
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}),
    viewport: {width, height: mobile ? 844 : 930}, deviceScaleFactor: 1, reducedMotion: 'reduce'
  });
  // Back can put back the old scroll offset before the page above the exercise has its final height (on
  // phones, mobile-reading.js widens tables after load). Chromium does that only now and then, so do it on
  // every Back here: the page itself has to bring the exercise back to where the reader left it.
  await context.addInitScript(() => {
    const left = sessionStorage.getItem('event-case-left');
    if (left === null || performance.getEntriesByType('navigation')[0]?.type !== 'back_forward') return;
    sessionStorage.removeItem('event-case-left');
    history.scrollRestoration = 'manual';
    addEventListener('DOMContentLoaded', () => scrollTo(0, Number(left)));
  });
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const use = locator => mobile ? locator.tap() : locator.click();
    const settle = async () => {
      await page.evaluate(() => document.fonts.ready);
      await page.waitForTimeout(230);
    };
    const capture = async name => {
      if (dir) await page.screenshot({path: dir + '/' + lang + width + '-' + name + '.png'});
    };
    const timetable = slug === 'multimodal';
    const widget = timetable ? 'timetable-case' : 'event-case';
    const suffix = english ? '.html' : '.zh.html';
    const position = async () => (await page.locator('#' + widget).boundingBox()).y;
    const route = new URL((timetable ? 'topics/' : 'learn/') + slug + suffix, base).href;
    const recap = timetable ? new URL('03-multimodal-learning/index' + suffix, base).href : route;
    await page.goto(route);
    let next = page.locator('.article-body a[href$="#' + widget + '"]').first();
    for (const kind of steps) {
      const target = await next.evaluate(link => link.href);
      assert.ok(target.endsWith('#' + widget));
      await use(next);
      await page.waitForURL(target);
      const card = page.locator('[data-' + widget + '="' + kind + '"]');
      await card.locator('.event-live').waitFor();
      await settle();
      const start = await position();
      console.log(width, lang, kind, 'arrival', start.toFixed(1));
      await capture(kind + '-first');
      assert.ok(start > 45 && start < 155, 'arrival at ' + start);
      const buttons = card.locator('button');
      assert.equal(await buttons.count(), 3);
      if (kind === 'reuse') {
        const tiles = card.locator('.event-tile');
        const labels = await tiles.locator('span:first-child').allTextContents();
        assert.deepEqual(labels, english ? ['Note', 'Thu', '6', 'pm', 'Q1', 'A:'] : ['通知', '周四', '18', '点', '问甲', '答']);
        const boxes = await tiles.evaluateAll(nodes => nodes.map(node => node.getBoundingClientRect().toJSON()));
        for (const [index, box] of boxes.entries()) {
          assert.ok(Math.abs(box.top - boxes[0].top) < 1 && box.width >= 28, 'unexpected prefix cell size');
          if (index) assert.ok(boxes[index - 1].right < box.left, 'out-of-order prefix cells');
        }
      }
      const results = new Set();
      for (const button of await buttons.all()) {
        await use(button);
        await page.waitForTimeout(65);
        assert.equal(await button.getAttribute('aria-pressed'), 'true');
        assert.ok((await button.boundingBox()).height >= 44);
        const content = await card.locator('.event-live').innerText();
        results.add(content);
        if (kind === 'pixel') {
          const cells = card.locator('.rail-pixels span');
          assert.equal(await cells.count(), 32);
          assert.equal(await cells.evaluateAll(nodes => nodes.findIndex(node => node.classList.contains('marked'))),
            [0, 15, 16][results.size - 1]);
        }
        if (kind === 'rows') {
          assert.deepEqual(await card.locator('.rail-board b').allTextContents(),
            [['06:10', '22:40'], ['06:10', '23:10'], ['23:10', '06:10']][results.size - 1]);
        }
        if (kind === 'check') {
          assert.equal(await card.locator('.rail-miss').count(), results.size < 3 ? 1 : 0);
        }
        if (english) assert.doesNotMatch(await card.innerText(), /\p{Script=Han}/u);
        assert.deepEqual(await card.locator('button, .event-tile, .event-row, .event-round, .event-chart')
          .evaluateAll(nodes => nodes.filter(node => node.scrollWidth > node.clientWidth + 1).map(node => node.textContent)), []);
        assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
        if (results.size === 2) await capture(kind + '-second');
      }
      assert.equal(results.size, 3);
      await settle();
      await capture(kind);
      const before = await position();
      const answer = await card.locator('.event-live').innerText();
      await page.evaluate(() => sessionStorage.setItem('event-case-left', String(scrollY)));
      // the Chinese page's switch says ?lang=en, so a browser that saved 中文 still gets English
      const translated = english ? target.replace('.html#', '.zh.html#') : target.replace('.zh.html#', '.html?lang=en#');
      const bounds = await page.locator('.topbar .lang-btn').boundingBox();
      const point = [bounds.x + bounds.width / 2, bounds.y + bounds.height / 2];
      if (mobile) await page.touchscreen.tap(...point);
      else await page.mouse.click(...point);
      await page.waitForURL(url => {
        const canonical = new URL(url);
        if (kind === 'blocks' && canonical.searchParams.get('view') === 'full') canonical.searchParams.delete('view');
        return canonical.href === translated;
      });
      await settle();
      const after = await position();
      assert.ok(after > 45 && after < 155, 'translated to ' + after);
      assert.equal(await buttons.last().getAttribute('aria-pressed'), 'true', 'translation reset the selection');
      await page.goBack();
      await page.waitForURL(target);
      await settle();
      assert.ok(Math.abs(await position() - before) < 36, 'back to ' + await position() + ' from ' + before);
      assert.equal(await card.locator('.event-live').innerText(), answer);
      assert.equal(await page.locator('.katex-error').count(), 0);
      // the switch saved 中文, and plain addresses follow the saved choice: this reader goes on in English
      if (english) await page.evaluate(() => localStorage.setItem('cooking-agi:' +
        new URL(document.querySelector('script[data-site-root]').dataset.siteRoot || './', location.href).pathname + ':language:v1', 'en'));
      next = card.locator('a');
    }
    await use(next);
    await page.waitForURL(recap + '#' + end);
    await page.locator('#' + end).waitFor({state: 'attached'});
    assert.deepEqual(errors, []);
    console.log(width, lang, slug, 'all six exercises OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    const runGuide = async guide => {
      if (onlyGuide && onlyGuide !== guide[0]) return;
      for (const width of [390, 1380, 320]) for (const english of [false, true]) {
        if (filter && !filter.split(',').includes(width + (english ? 'en' : 'zh'))) continue;
        try { await check(browser, guide, width, english); }
        catch (error) { console.error(width, english, guide[0], error); process.exitCode = 1; }
      }
    };
    await Promise.all(guides.map(runGuide));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
