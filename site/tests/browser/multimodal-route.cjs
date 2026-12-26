const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const base = process.argv[2];
const routes = [
  {topicName:'multimodal', folder:'03-multimodal-learning', deep:'siglip',
    steps:[['vit', 'timetable-patches'], ['clip', 'timetable-match'], ['vision-to-language', 'timetable-answer']]},
  {topicName:'agents', folder:'04-search', deep:'vector-indexes',
    steps:[['tfidf-and-bm25', 'mask-keywords'], ['dual-encoder', 'mask-vectors'], ['hybrid-and-reranking', 'mask-shortlist']]}
];
const url = path => new URL(path, base).href;
async function readOnPhone(page, suffix, other, {topicName, folder, deep, steps:route}) {
  const topic = suffix => url('topics/' + topicName + suffix + '.html');
  const note = (slug, suffix) => url(folder + '/' + slug + suffix + '.html');
  await page.goto(topic(suffix));
  await page.locator('button.menu').tap();
  // the drawer opens on the site's places in one row that fits it, and has no width control
  assert.equal(await page.locator('#side-width, [data-side-measure]').count(), 0);
  assert.ok(await page.locator('#side').evaluate(side => [...side.querySelectorAll('.side-primary .topbar-tabs a')].every(link =>
    link.getBoundingClientRect().right <= side.getBoundingClientRect().right && link.scrollWidth <= link.clientWidth + 1)));
  await page.keyboard.press('Escape');
  const group = page.locator('.topic-group').first();
  const visible = group.locator('.topic-row:visible .topic-link');
  assert.deepEqual(await visible.evaluateAll(links => links.map(link => link.href)), route.map(([slug]) => note(slug, suffix)));
  for (const [slug, anchor] of route) {
    const href = note(slug, suffix) + '#' + anchor;
    await page.locator('main ol a[href$="#' + anchor + '"]').tap();
    await page.waitForURL(href);
    const button = await page.locator('.topbar [data-language-switch]').boundingBox();
    await page.touchscreen.tap(button.x + button.width / 2, button.y + button.height / 2);
    // the Chinese page's switch says ?lang=en, so a browser that saved 中文 still gets English
    await page.waitForURL(note(slug, other) + (other ? '' : '?lang=en') + '#' + anchor);
    const marker = await page.locator('#' + anchor).boundingBox();
    assert.ok(marker.y >= 0 && marker.y < 185);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (anchor === 'mask-keywords') {
      const score = await page.locator('.article-body li strong').filter({hasText:'3.283'}).boundingBox();
      assert.ok(score && score.x >= 0 && score.x + score.width <= page.viewportSize().width);
    }
    // switch back: the tap saved the other language, and plain addresses follow the saved choice
    const back = await page.locator('.topbar [data-language-switch]').boundingBox();
    await page.touchscreen.tap(back.x + back.width / 2, back.y + back.height / 2);
    await page.waitForURL(destination => destination.pathname.endsWith('/' + slug + suffix + '.html'));
    await page.goto(topic(suffix));
  }
  await visible.first().tap();
  for (const [slug] of route.slice(1)) {
    await page.locator('.page-turn:not(.plan-turn) .page-turn-next').tap();
    await page.waitForURL(note(slug, suffix));
  }
  await page.goto(topic(suffix));
  const child = page.locator('.topic-row').filter({has: page.locator('a[href$="/' + deep + suffix + '.html"]')});
  const parent = await child.getAttribute('data-deep-of');
  const toggle = page.locator('[data-deep-toggle="' + parent + '"]');
  await toggle.tap();
  await child.evaluate(row => row.scrollIntoView({block: 'center', behavior: 'instant'}));
  const top = (await child.boundingBox()).y;
  await child.locator('a').tap();
  await page.waitForURL(note(deep, suffix));
  await page.locator('.page-turn:not(.plan-turn) .page-turn-context a').tap();
  await page.waitForURL(topic(suffix));
  assert.equal(await toggle.getAttribute('aria-expanded'), 'true');
  assert.ok(Math.abs((await child.boundingBox()).y - top) < 50);
}

// The sidebar keeps one width: no slider or Reset, and a width an earlier version stored is ignored.
async function oneWidthOnDesktop(page) {
  const topic = suffix => url('topics/multimodal' + suffix + '.html');
  await page.goto(topic('.zh'));
  const pixels = () => page.locator('#side').evaluate(el => Math.round(el.getBoundingClientRect().width));
  assert.equal(await pixels(), 268);
  assert.equal(await page.locator('#side-width, [data-side-measure], [data-side-width-reset]').count(), 0);
  const noteId = await page.locator('.topic-row').first().getAttribute('data-progress-id');
  await page.evaluate(id => {
    window.PreparationProgress.updateWorkspace({['bookmark-' + id]: {saved:true, updatedAt:'2026-01-01T00:00:00.000Z'}});
  }, noteId);
  const backup = () => page.evaluate(() => {
    const value = JSON.parse(window.PreparationProgress.exportBackup());
    delete value.exportedAt;
    return value;
  });
  const before = await backup();
  await page.evaluate(() => localStorage.setItem('cooking-agi:sidebar-width:v1', '384'));
  await page.reload();
  assert.equal(await pixels(), 268);
  assert.deepEqual(await backup(), before);
  await page.goto(topic(''));
  assert.equal(await pixels(), 268);
  await page.setViewportSize({width: 390, height: 844});
  await page.locator('button.menu').click();
  assert.ok(await pixels() <= 320);
  await page.setViewportSize({width: 1280, height: 844});
  assert.equal(await pixels(), 268);
}

(async () => {
  if (!base) throw Error('Pass the served site root, including its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try {
    for (const [suffix, other, width] of [['.zh', '', 320], ['', '.zh', 390]]) {
      const context = await browser.newContext({...devices['Pixel 7'], viewport:{width,height:844}, reducedMotion:'reduce'});
      try {
        const page = await context.newPage();
        for (const route of routes) {
          await readOnPhone(page, suffix, other, route);
          console.log(width + 'px ' + (suffix ? 'zh' : 'en') + ' ' + route.topicName + ': route, examples and deep return OK');
        }
      }
      finally { await context.close(); }
    }
    const page = await browser.newPage({viewport:{width:1440,height:900}});
    await oneWidthOnDesktop(page);
    console.log('Sidebar keeps one width (an old stored width is ignored), mobile drawer and independent reading records OK');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
