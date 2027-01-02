// What the search box lists while a reader types. On a slow connection the titles (search-titles.*.json) come first and
// stay in place when the full index arrives; a question the notes answer outright shows that answer above the notes.
// Usage: node site/tests/browser/search-typing.cjs http://127.0.0.1:8000/
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2];

const words = {
  zh: {page: 'topics/index.zh.html', bare: '注意力', asked: '为什么要除以根号dk', answer: /维度变大/, note: /multi-head-attention/, loading: '正文加载中…', only: '只搜了标题', nothing: 'zzqx'},
  en: {page: 'topics/index.html?lang=en', bare: 'kv cache', asked: 'why divide by sqrt d', answer: /larger dimensions/, note: /multi-head-attention/, loading: 'Loading the text…', only: 'Titles only', nothing: 'zzqx'},
};

async function open(browser, language, width, index, titles) {
  const context = await browser.newContext({...(width < 900 ? devices['Pixel 7'] : {}), viewport: {width, height: 844}, reducedMotion: 'reduce'});
  context.setDefaultTimeout(8000);
  const errors = [];
  if (index) await context.route('**/search-index.*', index);
  if (titles) await context.route('**/search-titles.*', titles);
  const page = await context.newPage();
  page.on('pageerror', error => errors.push(error.message));
  await page.goto(new URL(words[language].page, base).href);
  await page.keyboard.press('Control+k');
  const field = page.locator('.lookup input');
  const status = page.locator('.study [role=status]');
  const places = () => page.locator('#study-hits .hit').evaluateAll(rows => rows.map(row => [row.getAttribute('href'), Math.round(row.getBoundingClientRect().top)]));
  return {context, page, field, status, places, errors};
}

async function slow(browser, language, width) {
  const text = words[language], held = [];
  const {context, page, field, status, places, errors} = await open(browser, language, width, route => { held.push(route); });
  const arrive = async () => { for (const route of held.splice(0)) await route.continue(); };
  await field.fill(text.bare);
  await page.locator('#study-hits .hit').first().waitFor();
  assert.equal(await status.textContent(), text.loading);
  const before = await places();
  assert.ok(before.length > 1, `${before.length} titles`);
  const over = await page.evaluate(() => document.querySelector('.study .below').scrollWidth - document.querySelector('.study .below').clientWidth);
  assert.ok(over <= 1, `the line above the list is ${over}px too wide`);
  await field.press('ArrowDown');
  await field.press('ArrowDown');
  const chosen = await field.getAttribute('aria-activedescendant');
  await arrive();
  await page.locator('.study .scope-link').waitFor();
  assert.deepEqual((await places()).slice(0, before.length), before, 'the rows moved when the text arrived');
  assert.equal(await field.getAttribute('aria-activedescendant'), chosen);
  assert.match(await status.textContent(), /^\d+ (?:篇笔记|notes)$/);
  assert.equal(new Set((await places()).map(([href]) => href.split('#')[0])).size, (await places()).length, 'a note is listed twice');
  const preview = async page => {
    await page.locator('.study .paper .article').waitFor();
    return page.locator('.study .paper .article').innerText();
  };
  await page.locator('.study .peek').first().click();
  const usual = await preview(page);
  assert.deepEqual(errors, []);
  await context.close();

  // a row listed by its title opens the same preview: the click waits for the text
  const early = await open(browser, language, width, route => { held.push(route); });
  await early.field.fill(text.bare);
  await early.page.locator('.study .peek').first().click();
  await arrive();
  assert.equal(await preview(early.page), usual);
  assert.deepEqual(early.errors, []);
  await early.context.close();
}

async function broken(browser, language) {
  const text = words[language];
  let down = true;
  const {context, page, field, status, errors} = await open(browser, language, 390, route => down ? route.abort() : route.continue());
  await field.fill(text.bare);
  await page.locator('.study .retry').waitFor();
  assert.equal(await status.textContent(), text.only);
  assert.ok(await page.locator('#study-hits .hit').count() > 1);
  down = false;
  await page.locator('.study .retry').click();
  await page.locator('.study .scope-link').waitFor();
  assert.equal(await page.locator('.study .retry').count(), 0);
  assert.deepEqual(errors, []);
  await context.close();

  // without the titles, search waits for the index, as before
  const plain = await open(browser, language, 390, null, route => route.abort());
  await plain.field.fill(text.bare);
  await plain.page.locator('.study .scope-link').waitFor();
  assert.deepEqual(plain.errors, []);
  await plain.context.close();
}

async function answer(browser, language, width) {
  const text = words[language];
  const {context, page, field, status, errors} = await open(browser, language, width);
  await field.fill(text.asked);
  const known = page.locator('#study-hits .known');
  await known.waitFor();
  assert.match(await known.locator('strong').innerText(), text.answer);
  await page.locator('.study .scope-link').waitFor();
  assert.match(await page.locator('#study-hits .hit').first().getAttribute('href'), text.note, 'the note it comes from leads the list');
  assert.equal(parseInt(await status.textContent(), 10) > 0, true);
  const marks = await page.locator('#study-hits mark').allTextContents();
  assert.ok(!marks.some(mark => /^(?:by|why)$/i.test(mark)), `marked ${marks}`);
  for (const mark of await page.locator('#study-hits mark').all()) {
    const single = await mark.evaluate(node => node.textContent.length === 1 && /[a-z0-9]/i.test(node.textContent) &&
      /^[a-z0-9]/i.test(node.nextSibling?.textContent || ''));
    assert.equal(single, false, 'a letter inside a word is marked');
  }
  const shown = await known.locator('strong').innerText();
  await field.press('ArrowDown');
  await field.press('Enter');
  await page.locator('.study .story strong').first().waitFor();
  assert.equal(await page.locator('.study .story strong').first().innerText(), shown);

  // bare words are a search; so is a question no note lists
  await page.keyboard.press('Control+k');
  for (const query of [text.bare, text.nothing]) {
    await field.fill(query);
    await page.locator('#study-hits .suggest').waitFor();
    assert.equal(await known.count(), 0, query);
  }
  assert.equal(await page.locator('.study .tree-hint').count(), 1);
  assert.deepEqual(errors, []);
  await context.close();
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    await Promise.all(['zh', 'en'].map(async language => {
      for (const width of [320, 1280]) await slow(browser, language, width);
      await broken(browser, language);
      for (const width of [390, 1280]) await answer(browser, language, width);
      console.log(`search typing ${language} OK`);
    }));
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
