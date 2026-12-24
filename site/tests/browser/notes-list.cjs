// The All notes list at topics/ (site/notes_list.py, library.js): a first visit, then a returning reader with six
// notes read and one half read; the groups, topics, reading status, deep-dive switch and filter box; the view kept
// on Back; no page scroll sideways and touch-sized controls on a phone.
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
  try {
    const url = new URL('topics/index' + suffix, base).href;
    await page.goto(url);
    const rows = page.locator('[data-note-row]');
    const visible = () => page.locator('[data-note-row]:visible').count();
    const core = await page.locator('[data-note-row]:not([data-deep-of])').count();
    const total = await rows.count();
    const count = key => page.locator(`[data-notes-count="${key}"]`).textContent().then(Number);
    const noSideways = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), tag + ' scrolls sideways');

    // a first visit: nothing read, the core notes listed, one square per note, the plan starts at its first note
    assert.equal(await visible(), core);
    assert.equal(await page.locator('[data-notes-waffle] i').count(), total);
    assert.equal(await page.locator('[data-notes-read="total"]').textContent(), '0');
    assert.equal(await count('all'), core);
    assert.match(await page.locator('[data-plan-go]').textContent(), lang === 'en' ? /^Start: / : /^开始：/);
    await noSideways();

    // a returning reader: the first five core notes read to the end, the sixth half read, and the first note of
    // GPUs & systems read (a topic whose id, systems, is also a group's)
    await page.evaluate(async () => {
      const headings = await (await fetch(new URL('static/note-headings.' + (document.documentElement.lang.startsWith('zh') ? 'zh' : 'en') + '.json',
        new URL(window.SITE.prefix, location.href)))).json();
      const lang = document.documentElement.lang.startsWith('zh') ? 'zh' : 'en';
      const updatedAt = new Date().toISOString();
      const records = {};
      const core = [...document.querySelectorAll('[data-note-row]:not([data-deep-of])')];
      [...core.slice(0, 6), core.find(row => row.dataset.topic === 'systems')].forEach((row, index) => {
        const anchors = Object.keys(headings[row.dataset.progressId] || {});
        records[`position-${lang}-${row.dataset.progressId}`] = {anchor: index === 5 ? anchors[0] : anchors.at(-1), updatedAt};
      });
      window.PreparationProgress.updateWorkspace(records);
    });
    await page.reload();
    await page.waitForFunction(() => document.querySelector('[data-notes-read="total"]').textContent === '6');
    assert.equal(await page.locator('[data-note-row].is-done').count(), 6);
    assert.equal(await page.locator('[data-note-row].is-half').count(), 1);
    assert.equal(await page.locator('[data-notes-waffle] i.is-done').count(), 6);
    assert.deepEqual([await count('unread'), await count('half'), await count('done')], [core - 7, 1, 6]);
    const read = key => page.locator(`[data-notes-read="${key}"]`).first().textContent();
    assert.deepEqual([await read('group-models'), await read('group-systems'), await read('topic-basics'), await read('topic-systems')],
      ['5', '1', '5', '1']);
    assert.match(await page.locator('[data-plan-go]').textContent(), lang === 'en' ? /^Continue: / : /^继续：/);
    assert.ok(await page.locator('[data-notes-sub]').isVisible());

    // reading status
    await page.locator('[data-notes-status="done"]').click();
    assert.equal(await visible(), 6);
    assert.equal(await page.locator('[data-note-row]:visible:not(.is-done)').count(), 0);
    await page.locator('[data-notes-status="unread"]').click();
    assert.equal(await visible(), core - 7);
    await page.locator('[data-notes-status="all"]').click();

    // the deep-dive switch
    await page.locator('.nl-switch').click();
    assert.equal(await visible(), total);
    assert.equal(await page.locator('.nl-deep:visible').count(), 0);
    await page.locator('.nl-switch').click();
    assert.equal(await visible(), core);

    // a group: its topics only, in the address; the chips narrow to its topics
    await page.locator('[data-notes-group="systems"]').click();
    await page.waitForURL(link => link.hash === '#shelf-systems');
    const systems = await page.locator('[data-notes-section][data-group="systems"]').count();
    assert.equal(await page.locator('[data-notes-section]:visible').count(), systems);
    assert.equal(await page.locator('[data-notes-topic]:visible').count(), systems + 1);
    assert.equal(await page.locator('[data-notes-group="systems"]').getAttribute('aria-pressed'), 'true');
    // a topic chip, then Back from one of its notes keeps the topic and the status
    await page.locator('[data-notes-topic="inference"]').click();
    await page.waitForURL(link => link.hash === '#topic-inference');
    await page.locator('[data-notes-status="unread"]').click();
    assert.equal(await page.locator('[data-notes-section]:visible').count(), 1);
    const shown = await visible();
    await page.locator('#topic-inference a.nl-link').first().click();
    await page.waitForURL(link => !link.pathname.includes('/topics/index'));
    await page.goBack();
    await page.waitForFunction(() => document.querySelector('[data-notes-topic="inference"]').getAttribute('aria-pressed') === 'true');
    assert.equal(await page.locator('[data-notes-status="unread"]').getAttribute('aria-pressed'), 'true');
    assert.equal(await visible(), shown);

    // the filter box, nothing found, and clearing every filter
    const query = page.locator('[data-notes-query]');
    await page.locator('[data-notes-status="all"]').click();
    await page.locator('[data-notes-topic="all"]').click();
    await page.locator('[data-notes-group="all"]').click();
    await query.fill('KV');
    const matches = await page.locator('[data-note-row]:visible').evaluateAll(list => list.map(row => row.textContent.toLowerCase()));
    assert.ok(matches.length > 0 && matches.every(text => text.includes('kv')));
    assert.match(await page.locator('[data-notes-shown]').textContent(), new RegExp(String(matches.length)));
    await query.fill('zzqqxx');
    assert.ok(await page.locator('[data-notes-none]').isVisible());
    await page.locator('[data-notes-clear]').click();
    assert.equal(await visible(), core);
    assert.equal(await query.inputValue(), '');
    assert.equal(new URL(page.url()).hash, '');
    await noSideways();

    if (mobile) {
      // touch targets: the group cards, chips, status buttons, switch, topic links and note rows
      const small = await page.evaluate(() => [...document.querySelectorAll(
        '[data-notes-group], [data-notes-topic], [data-notes-status], .nl-switch, a.nl-open, a.nl-link')]
        .filter(node => node.offsetParent && node.getBoundingClientRect().height < 44)
        .map(node => node.className || node.textContent.trim()));
      assert.deepEqual(small, []);
    }
    assert.deepEqual(errors, []);
    console.log(tag, 'first visit, returning reader, status, deep dives, group, topic, Back, filter and clear OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const lang of ['en', 'zh']) for (const mobile of [false, true]) await check(browser, lang, mobile);
    // without JavaScript: every topic and its core notes are there, the deep dives folded
    const page = await browser.newPage({javaScriptEnabled: false});
    await page.goto(new URL('topics/index.html', base).href);
    assert.equal(await page.locator('.nl-topic:visible').count(), 11);
    assert.equal(await page.locator('[data-note-row]:visible').count(), await page.locator('[data-note-row]:not([data-deep-of])').count());
    console.log('No JS: every topic and its core notes OK');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
