// Read status (static/note-reading.js, static/library.js): a note read to its last section stays "Read"
// after the reader scrolls back up, and counts as read in the other language too. Addresses come from
// the build's catalog and the pages' own links, not from file names.
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const SOURCE = '00-foundations/deep-dives/optimizers.md';

async function scrollToHeading(page, which) {
  await page.evaluate(which => {
    const headings = [...document.querySelectorAll('.article-body h2[id]')];
    const heading = which === 'last' ? headings[headings.length - 1] : headings[0];
    window.scrollTo({top: heading.getBoundingClientRect().top + window.scrollY - 100, behavior: 'instant'});
  }, which);
  await page.waitForTimeout(600);   // note-reading.js writes 250 ms after scrolling stops
}

// the note's row is marked read, and the topic's progress line counts it
async function topicRead(page, id, line) {
  await page.waitForFunction(id => document.querySelector(`[data-topic-row][data-progress-id="${id}"]`)?.classList.contains('is-done'), id);
  assert.ok((await page.locator('[data-topic-progress-text]').textContent()).startsWith(line));
}

async function check(browser, base, profile) {
  const context = await browser.newContext({...profile, reducedMotion: 'reduce'});
  const errors = [];
  try {
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    const catalog = await (await page.request.get(new URL('static/prep-progress-catalog.json', base).href)).json();
    const [id, note] = Object.entries(catalog.notes).find(([, entry]) => entry.source === SOURCE);

    // read the Chinese page to its last section, then go back to the top
    await page.goto(new URL(note.pages.zh.url, base).href);
    const sections = await page.locator('.article-body h2[id]').evaluateAll(items => items.map(item => item.id));
    await scrollToHeading(page, 'last');
    await scrollToHeading(page, 'first');
    const record = await page.evaluate(key => window.PreparationProgress.getState().workspace.records[key], `position-zh-${id}`);
    assert.equal(record.anchor, sections[0]);
    assert.equal(record.furthest, sections[sections.length - 1]);

    // still read on the Chinese topic page, and in the note's own head
    const zhTopic = await page.locator('.article-head .crumbs a').first().getAttribute('href');
    await page.reload();
    await page.locator('[data-read-state]:not([hidden])').waitFor();
    assert.equal((await page.locator('[data-read-state]').textContent()).trim(), '读完了');
    await page.goto(new URL(zhTopic, page.url()).href);
    await topicRead(page, id, '读完 1 篇');

    // the English note and topic page count the Chinese reading
    await page.goto(new URL(note.pages.en.url, base).href);
    await page.locator('[data-read-state]:not([hidden])').waitFor();
    await page.waitForFunction(() => document.querySelector('[data-read-state]').textContent.trim() === 'Read');
    assert.equal(await page.locator('[data-note-resume]').isHidden(), true);   // no English place to pick up from
    const enTopic = await page.locator('.article-head .crumbs a').first().getAttribute('href');
    await page.goto(new URL(enTopic, page.url()).href);
    await topicRead(page, id, '1 read');
    await page.locator('[data-topic-filter="done"]').click();
    assert.deepEqual(await page.locator('[data-topic-row]:visible').evaluateAll(rows => rows.map(row => row.dataset.progressId)), [id]);
    assert.deepEqual(errors, []);
  } finally { await context.close(); }
}

(async () => {
  const base = process.argv[2];
  if (!base) throw new Error('Pass the served site root, including its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const profile of [{viewport: {width: 1360, height: 900}}, {...devices['Pixel 7'], viewport: {width: 390, height: 844}}]) {
      await check(browser, base, profile);
      console.log(`${profile.viewport.width}px read status: OK`);
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
