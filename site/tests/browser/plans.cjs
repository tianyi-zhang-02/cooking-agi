// Study plans (learn/plans/, site/study_plans.py). A first visit starts at note 1 and shows no progress. Once
// notes 1-5 are read and note 6 is open, the plan counts 5 read and continues at note 6, on the plan page and in
// the catalog. Phones get no sideways scroll, and without JavaScript every row still links to its note.
// Addresses come from the site's own search index and links, so this test follows however the build names pages.
// Usage: node site/tests/browser/plans.cjs http://127.0.0.1:8000/
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const base = process.argv[2];
const at = path => new URL(path, base).href;

async function addresses(request) {
  const find = async (language, title) => {
    const index = await (await request.get(at(`search-index.${language}.json`))).json();
    const entry = index.find(item => item.t === title && item.u.startsWith('learn/plans/'));
    assert.ok(entry, `${title} is in the ${language} search index`);
    return at(entry.u);
  };
  return {en: await find('en', 'Core 75'), zh: await find('zh', '核心 75 篇'), catalog: await find('en', 'Study plans')};
}

// reading records for the first `read` rows (last section reached) and one more row half read
async function seed(page, language, read) {
  await page.evaluate(async ({language, read}) => {
    const headings = await (await fetch(new URL(`static/note-headings.${language}.json`, new URL(window.SITE.prefix, location.href)))).json();
    const rows = [...document.querySelectorAll('[data-plan-row]')];
    const updatedAt = new Date().toISOString();
    const records = {};
    rows.slice(0, read + 1).forEach((row, index) => {
      const anchors = Object.keys(headings[row.dataset.progressId] || {});
      if (anchors.length < 2) throw new Error(`no sections for ${row.href}`);
      records[`position-${language}-${row.dataset.progressId}`] = {anchor: index < read ? anchors.at(-1) : anchors[0], updatedAt};
    });
    window.PreparationProgress.updateWorkspace(records);
  }, {language, read});
}

async function state(page) {
  return page.evaluate(() => {
    const go = document.querySelector('[data-plan-go]');
    const rows = [...document.querySelectorAll('[data-plan-row]')];
    return {
      label: go.querySelector('[data-plan-go-label]').textContent, href: go.href, rows: rows.map(row => row.href),
      labels: rows.map(row => row.dataset.planLabel),
      done: rows.map(row => row.classList.contains('is-done')), next: rows.findIndex(row => row.classList.contains('is-next')),
      tally: document.querySelector('.plan-tally').hidden ? '' : document.querySelector('.plan-count').innerText.replace(/\s+/g, ' ').trim(),
      section: document.querySelector('[data-plan-section] .plan-section-meta').innerText.replace(/\s+/g, ' ').trim(),
      stops: [...document.querySelectorAll('[data-plan-stop]')].slice(0, 3).map(stop => stop.className),
      wide: document.documentElement.scrollWidth <= innerWidth,
    };
  });
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  const errors = [];
  try {
    const desktop = await browser.newContext({viewport: {width: 1360, height: 900}, reducedMotion: 'reduce'});
    const page = await desktop.newPage();
    page.on('pageerror', error => errors.push(error.message));
    const urls = await addresses(page.request);

    // a first visit: Start at note 1, no counts, no marks
    await page.goto(urls.en);
    let now = await state(page);
    assert.equal(now.rows.length, 75);
    assert.equal(now.label, `Start: ${now.labels[0]}`);
    assert.equal(now.href, now.rows[0]);
    assert.equal(now.tally, '');
    assert.equal(now.next, -1);
    assert.match(now.section, /^5 notes · \d+ min$/);
    assert.ok(await page.locator('.plan-index').isVisible(), 'the section index sits in the rail');
    assert.equal(await page.locator('.shell > .rail').isVisible(), false);

    // notes 1-5 read, note 6 open
    await seed(page, 'en', 5);
    await page.reload();
    await page.waitForFunction(() => /^5\b/.test(document.querySelector('.plan-count')?.textContent.trim() || '') &&
      !document.querySelector('.plan-tally').hidden);
    now = await state(page);
    assert.equal(now.tally, '5 of 75 read');
    assert.equal(now.label, `Continue: ${now.labels[5]}`);
    assert.equal(now.href, now.rows[5]);
    assert.deepEqual(now.done.slice(0, 7), [true, true, true, true, true, false, false]);
    assert.equal(now.next, 5);
    assert.match(now.section, /5 of 5 read$/);
    assert.deepEqual(now.stops.map(name => name.includes('is-done') ? 'done' : name.includes('is-current') ? 'current' : ''),
      ['done', 'current', '']);
    assert.ok(await page.locator('[data-plan-index].is-current').isVisible());

    // wide screens have no sidebar here, so the row keeps title, topic and minutes on one line
    await page.setViewportSize({width: 1280, height: 900});
    assert.equal(await page.locator('.shell > .side').isVisible(), false);
    assert.ok(await page.locator('.plan-index').isVisible());
    assert.ok(await page.locator('[data-plan-row]').first().evaluate(link =>
      link.querySelector('.plan-min').getBoundingClientRect().top < link.querySelector('.plan-title').getBoundingClientRect().bottom));
    // where the list is narrow (700px), each row's topic and minutes go under its title
    await page.setViewportSize({width: 700, height: 900});
    assert.ok(await page.locator('[data-plan-row]').first().evaluate(link =>
      link.querySelector('.plan-facts').getBoundingClientRect().top >= link.querySelector('.plan-title').getBoundingClientRect().bottom - 1));
    await page.setViewportSize({width: 1360, height: 900});

    // the button opens note 6
    await page.locator('[data-plan-go]').click();
    await page.waitForURL(now.rows[5]);

    // the catalog counts the same, and links to the plan in its own language
    await page.goto(urls.en);
    await page.locator('.plan-crumbs a').click();
    await page.waitForURL(urls.catalog);
    const card = page.locator('.plan-card[data-plan-notes]');
    await page.waitForFunction(() => !document.querySelector('.plan-card [data-plan-progress]').hidden);
    assert.match((await card.textContent()).replace(/\s+/g, ' '), /· 5 of 75 read/);
    assert.equal(await card.evaluate(link => link.href), urls.en);
    assert.equal(await page.locator('.plan-card:not([data-plan-notes])').count(), 3);
    assert.deepEqual((await page.locator('.plan-card:not([data-plan-notes]) .plan-card-meta').allTextContents()), ['6 steps', '6 steps', '6 steps']);

    // the Chinese page: its own words, and the reader's English places do not count as read in Chinese
    await page.goto(urls.en);
    await page.locator('.topbar [data-language-switch]').click();
    await page.waitForURL(url => url.href.split('?')[0] === urls.zh);
    await page.waitForFunction(() => !document.querySelector('.plan-tally').hidden);
    now = await state(page);
    assert.equal(now.tally, '读完 0 / 75 篇');
    assert.equal(now.label, `继续：${now.labels[0]}`);
    await seed(page, 'zh', 5);
    await page.reload();
    await page.waitForFunction(() => /读完 5 \/ 75 篇/.test(document.querySelector('.plan-count')?.textContent || ''));
    now = await state(page);
    assert.equal(now.label, `继续：${now.labels[5]}`);

    // a phone: no rail, the count under the head, rows on two lines, nothing wider than the screen
    const backup = await page.evaluate(() => window.PreparationProgress.exportBackup());
    const phone = await browser.newContext({...devices['Pixel 7'], viewport: {width: 390, height: 844}, reducedMotion: 'reduce'});
    const small = await phone.newPage();
    small.on('pageerror', error => errors.push(error.message));
    await small.goto(urls.en);
    await small.evaluate(data => window.PreparationProgress.importBackup(data), backup);
    await small.reload();
    await small.waitForFunction(() => !document.querySelector('.plan-tally').hidden);
    now = await state(small);
    assert.ok(now.wide, 'no horizontal scroll on a phone');
    assert.equal(now.tally, '5 of 75 read');
    assert.equal(await small.locator('.plan-index').isVisible(), false);
    const row = await small.locator('[data-plan-row]').first().evaluate(link => {
      const title = link.querySelector('.plan-title').getBoundingClientRect(), facts = link.querySelector('.plan-facts').getBoundingClientRect();
      return {below: facts.top >= title.bottom - 1, inside: link.getBoundingClientRect().right <= innerWidth};
    });
    assert.deepEqual(row, {below: true, inside: true});
    await small.goto(urls.catalog);
    assert.ok(await small.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'the catalog fits a phone');

    // without JavaScript: every row and the button still link to their notes
    const plain = await browser.newContext({javaScriptEnabled: false, viewport: {width: 1360, height: 900}});
    const still = await plain.newPage();
    await still.goto(urls.en);
    assert.equal(await still.locator('a[data-plan-row]').count(), 75);
    assert.equal(await still.locator('[data-plan-go]').getAttribute('href'), await still.locator('a[data-plan-row]').first().getAttribute('href'));
    assert.equal(await still.locator('.plan-tally').isVisible(), false);
    assert.deepEqual(errors, []);
    console.log('plans: ok');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exit(1); });
