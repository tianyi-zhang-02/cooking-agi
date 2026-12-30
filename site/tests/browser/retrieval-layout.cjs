const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const base = process.argv[2];
const url = (path, suffix) => new URL(path + suffix + '.html', base).href;

async function catalogIsVisible(page) {
  await page.waitForFunction(() => {
    const target = document.querySelector('#all-topic-notes')?.getBoundingClientRect();
    return target && target.top >= document.querySelector('.topbar').getBoundingClientRect().bottom
      && target.bottom < innerHeight;
  });
}

async function checkTopic(page, suffix, phone) {
  const english = !suffix;
  const home = url('topics/agents', suffix);
  await page.goto(home);
  const jump = page.locator('.retrieval-route-bar a');
  assert.equal(await jump.textContent(), english ? 'All notes ↓' : '完整目录 ↓');
  const links = page.locator('.article-body > ol').first().locator('li > a:first-child');
  assert.deepEqual(await links.evaluateAll(items => items.map(link => link.hash)),
    ['#mask-keywords', '#mask-vectors', '#mask-shortlist']);
  await jump.click();
  await page.waitForURL(home + '#all-topic-notes');
  const heading = page.locator('#all-topic-notes');
  assert.ok(await heading.evaluate(el => el === document.activeElement));
  await catalogIsVisible(page);
  const switcher = page.locator('.topbar [data-language-switch]');
  if (phone) await switcher.tap();
  else await switcher.click();
  // the Chinese page's switch says ?lang=en, so a browser that saved 中文 still gets English
  await page.waitForURL(english ? url('topics/agents', '.zh') + '#all-topic-notes'
    : new URL('topics/agents.html?lang=en#all-topic-notes', base).href);
  await catalogIsVisible(page);
  // and back: the switch saved the other language, so switch again before opening plain addresses
  if (phone) await switcher.tap();
  else await switcher.click();
  await page.waitForURL(destination => destination.pathname.endsWith('/topics/agents' + suffix + '.html'));
  for (const [index, example] of ['mask-keywords', 'mask-vectors', 'mask-shortlist'].entries()) {
    await page.goto(home);
    await links.nth(index).click();
    await page.waitForURL(destination => destination.hash === '#' + example);
    await page.waitForFunction(id => {
      const anchor = document.getElementById(id);
      const paragraph = anchor.closest('p') || anchor;
      const start = paragraph.nextElementSibling.getBoundingClientRect();
      return start.top >= 0 && start.top < innerHeight;
    }, example);
  }
}

async function checkArticle(page, suffix, phone) {
  const english = !suffix;
  const article = url('04-search/tfidf-and-bm25', suffix);
  if (phone) {
    // the note opens with a scene; the topic page links straight to the worked search, so the first score shows there
    await page.goto(article + '#mask-keywords');
    const score = page.locator('.article-body li strong').filter({hasText:'3.283'});
    await page.waitForFunction(() => scrollY > 0);
    const box = await score.boundingBox();
    const bar = await page.locator('.topbar').boundingBox();
    assert.ok(box.y >= bar.y + bar.height && box.y + box.height <= page.viewportSize().height,
      'first score out of view from #mask-keywords: ' + JSON.stringify(box));
    assert.ok(box.x >= 0 && box.x + box.width <= page.viewportSize().width);
    console.log(page.viewportSize().width + 'px ' + (english ? 'en' : 'zh') + ': first BM25 score at ' + Math.round(box.y) + 'px');
  }
  await page.goto(article);
  const outline = page.locator('.retrieval-outline');
  const points = outline.locator('.brief-points');
  assert.equal(await points.isVisible(), false);
  assert.equal(await page.locator('.note-brief').count(), 1);
  if (!phone) {
    // the rail is "On this page": section headings only; the one-line summaries stay in the outline below the title
    assert.equal(await page.locator('.rail .rail-title').textContent(), english ? 'On this page' : '本页内容');
    assert.equal(await page.locator('.rail-summary-option, .rail .toc li.has-line').count(), 0);
    assert.ok(await page.locator('.rail .toc a[href="#bm25-score"]').isVisible());
    assert.ok(await outline.locator('li.has-line a[href="#bm25-score"] > span').count() > 0);
  }
  const summary = outline.locator('summary');
  await summary.focus();
  await summary.press('Enter');
  assert.ok(await points.isVisible());
  await summary.press('Enter');
  assert.equal(await points.isVisible(), false);
  if (phone) await summary.tap();
  else await summary.click();
  assert.ok(await points.isVisible());
  await outline.locator('li.has-line a[href="#bm25-score"]').click();
  await page.waitForURL(article + '#bm25-score');
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
}

(async () => {
  if (!base) throw Error('Pass the served site root with its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try {
    for (const suffix of ['.zh', '']) {
      for (const width of [320, 390, 1380]) {
        const phone = width < 1000;
        const context = await browser.newContext({
          ...(phone ? devices['Pixel 7'] : {}), viewport:{width, height:width === 320 ? 640 : 844}, reducedMotion:'reduce'
        });
        try {
          const page = await context.newPage();
          await checkTopic(page, suffix, phone);
          await checkArticle(page, suffix, phone);
          await page.goto(url('03-multimodal-learning/clip', suffix));
          assert.equal(await page.locator('.retrieval-outline').count(), 0);
          assert.equal(await page.locator('.rail-summary-option').count(), 0);
          assert.equal(await page.locator('.rail .toc li.has-line a > span:visible').count(), 0);
        } finally { await context.close(); }
      }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
