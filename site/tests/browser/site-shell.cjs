// The shell around every page: the top bar's places with My reading and GitHub at its end, the sidebar on the
// page's own paper with one-line topic rows, the rail's headings, the end of a note and its feedback menu,
// the topic filters as one segmented control, and the phone drawer. Usage: node site-shell.cjs <served site root/>
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const base = process.argv[2];
const note = suffix => new URL('00-foundations/core/multi-head-attention' + suffix + '.html', base).href;
const topic = suffix => new URL('topics/basics' + suffix + '.html', base).href;
const words = {
  zh: {plans: '学习计划', notes: '笔记', check: '自测题', mine: '我的阅读', repo: 'GitHub 仓库', rail: '本页内容',
    heading: '这页有问题？', report: '反馈问题', edit: '在 GitHub 上编辑 ↗', read: '读完'},
  en: {plans: 'Study plans', notes: 'Notes', check: 'Self-check', mine: 'My reading', repo: 'GitHub repository', rail: 'On this page',
    heading: 'Something off on this page?', report: 'Report a problem', edit: 'Edit on GitHub ↗', read: 'Read'},
};
const light = color => {           // relative brightness of an rgb()/rgba() colour, 0-1
  const [r, g, b] = color.match(/[\d.]+/g).map(Number);
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
};

async function desktop(browser, lang) {
  const suffix = lang === 'en' ? '.en' : '';
  const say = words[lang];
  const page = await browser.newPage({viewport: {width: 1360, height: 900}, reducedMotion: 'reduce'});
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto(note(suffix));
    // the bar: its places, then search, language, GitHub, theme and My reading at the end, all on one line
    const tabs = page.locator('.topbar .topbar-tabs a');
    const labels = await tabs.allTextContents();
    const plans = await page.locator('.topbar .topbar-tabs a[href*="learn/plans/"]').count();
    assert.deepEqual(labels, [...(plans ? [say.plans] : []), say.notes, say.check]);
    assert.equal(await page.locator('.topbar .topbar-tabs [aria-current]').textContent(), say.notes);
    const mine = page.locator('.topbar .topbar-reading');
    assert.equal((await mine.textContent()).trim(), say.mine);
    assert.match(await mine.getAttribute('href'), /my-reading/);
    const github = page.locator('.topbar .topbar-github');
    assert.equal(await github.getAttribute('href'), 'https://github.com/tianyi-zhang-02/cooking-agi');
    assert.equal(await github.getAttribute('aria-label'), say.repo);
    const bar = await page.evaluate(() => {
      const box = selector => document.querySelector(selector).getBoundingClientRect();
      const order = ['.topbar .search-toggle', '.topbar .lang-btn', '.topbar .topbar-github', '.topbar .theme', '.topbar .topbar-reading'].map(selector => box(selector).left);
      return {fits: document.querySelector('.topbar').scrollWidth <= innerWidth, order, search: box('.topbar .search-toggle').width,
        hub: getComputedStyle(document.querySelector('.topbar .reader-hub-toggle')).display};
    });
    assert.ok(bar.fits);
    assert.deepEqual(bar.order, [...bar.order].sort((a, b) => a - b));
    assert.ok(bar.search > 200 && bar.search <= 270, 'a compact search field: ' + bar.search);
    assert.equal(bar.hub, 'none');                         // the labelled button stands in for the drawer's icon here

    // the sidebar: the page's paper and a hairline; eleven one-line topic rows with an icon, short name and count
    const side = await page.evaluate(() => {
      const panel = document.querySelector('#side');
      const style = getComputedStyle(panel);
      const rows = [...panel.querySelectorAll('.lib-topic > details > summary')];
      return {background: style.backgroundColor, body: getComputedStyle(document.body).backgroundColor, border: style.borderRightWidth,
        rows: rows.length, glyphs: rows.filter(row => row.querySelector('svg.lib-glyph')).length,
        titled: rows.filter(row => row.querySelector('.lib-topic-link')?.title).length,
        oneLine: rows.every(row => row.getBoundingClientRect().height < 40),
        retired: panel.querySelectorAll('.side-repo, .side-measure, .side-directory-actions').length};
    });
    assert.deepEqual(side, {background: side.body, body: side.body, border: '1px', rows: 11, glyphs: 11, titled: 11, oneLine: true, retired: 0});

    // the rail: "On this page", headings only; section headings carry no numbers
    assert.equal(await page.locator('.rail .rail-title').textContent(), say.rail);
    assert.equal(await page.locator('.rail input, .rail-summary-option, .rail .toc li.has-line').count(), 0);
    assert.ok(await page.evaluate(() => [...document.querySelectorAll('.article-body > h2')].every(heading =>
      ['none', 'normal'].includes(getComputedStyle(heading, '::before').content))));

    // the end of a note: no box, the previous and next note side by side as two cards
    const end = await page.evaluate(() => {
      const box = document.querySelector('.note-end');
      const prev = document.querySelector('.note-end .page-turn-prev').getBoundingClientRect();
      const next = document.querySelector('.note-end .page-turn-next').getBoundingClientRect();
      return {background: getComputedStyle(box).backgroundColor, sideBySide: Math.abs(prev.top - next.top) < 1 && prev.right < next.left,
        border: getComputedStyle(document.querySelector('.note-end .page-turn-next')).borderTopWidth};
    });
    assert.deepEqual(end, {background: 'rgba(0, 0, 0, 0)', sideBySide: true, border: '1px'});

    // the feedback row: a question, a menu with every kind and the ways to contribute, and Edit on GitHub
    const feedback = page.locator('.page-feedback');
    await feedback.scrollIntoViewIfNeeded();
    assert.equal(await feedback.locator('.pf-heading').textContent(), say.heading);
    assert.equal(await feedback.locator('.pf-edit').textContent(), say.edit);
    const menu = feedback.locator('.pf-menu');
    const report = menu.locator('summary');
    assert.equal((await report.textContent()).trim(), say.report);
    const kinds = menu.locator('.pf-kind');
    assert.equal(await kinds.first().isVisible(), false);
    await report.click();
    assert.equal(await kinds.count(), 5);
    assert.ok(await kinds.nth(4).isVisible());
    assert.equal(await menu.locator('.pf-more a').count(), 3);
    await page.keyboard.press('Escape');
    assert.equal(await menu.evaluate(details => details.open), false);
    assert.ok(await report.evaluate(summary => document.activeElement === summary));
    await report.click();
    await page.locator('.article-head h1').click();               // a click elsewhere closes it
    assert.equal(await menu.evaluate(details => details.open), false);
    await report.click();
    const unclear = kinds.nth(2);
    const hint = await unclear.getAttribute('data-hint');
    await unclear.click();
    assert.equal(page.url(), note(suffix));                       // the form opens here; nothing goes to GitHub yet
    assert.equal(await menu.evaluate(details => details.open), false);
    const field = feedback.locator('.pf-text');
    assert.ok(await field.isVisible());
    assert.equal(await field.getAttribute('placeholder'), hint);
    await feedback.locator('[data-pf-cancel]').click();
    assert.equal(await field.isVisible(), false);
    assert.ok(await report.evaluate(summary => document.activeElement === summary));

    // a topic page: the filters are one segmented control, the chosen one on a light thumb, never a black fill
    await page.goto(topic(suffix));
    const filters = page.locator('.topic-filters');
    const filter = async name => filters.getByRole('button', {name, exact: true});
    await (await filter(say.read)).click();
    await page.evaluate(() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done))));   // past the 0.01ms transition
    const segmented = await filters.evaluate(group => {
      const pressed = group.querySelector('[aria-pressed="true"]');
      const box = group.getBoundingClientRect();
      return {pressed: pressed.textContent, thumb: getComputedStyle(pressed).backgroundColor, track: getComputedStyle(group).backgroundColor,
        oneRow: [...group.children].every(button => Math.abs(button.getBoundingClientRect().top - box.top - 2) < 2)};
    });
    assert.equal(segmented.pressed, say.read);
    assert.ok(light(segmented.thumb) > 0.9, 'a light thumb: ' + segmented.thumb);
    assert.notEqual(segmented.track, 'rgba(0, 0, 0, 0)');
    assert.ok(segmented.oneRow);
    assert.deepEqual(errors, []);
  } finally { await page.close(); }
}

async function phone(browser, lang) {
  const suffix = lang === 'en' ? '.en' : '';
  const say = words[lang];
  const context = await browser.newContext({...devices['Pixel 7'], viewport: {width: 390, height: 844}, reducedMotion: 'reduce'});
  try {
    const page = await context.newPage();
    await page.goto(note(suffix));
    // the bar keeps the drawer's bookmark icon; the labelled My reading and the GitHub icon leave it
    assert.equal(await page.locator('.topbar .topbar-reading').isVisible(), false);
    assert.equal(await page.locator('.topbar .topbar-github').isVisible(), false);
    assert.ok(await page.locator('.topbar .reader-hub-toggle').isVisible());
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    // the drawer: the places as one segmented row that fits, then rows tall enough to tap
    await page.locator('.topbar .menu').tap();
    const drawer = await page.locator('#side').evaluate(side => {
      const edge = side.getBoundingClientRect();
      const places = [...side.querySelectorAll('.side-primary .topbar-tabs a')];
      const rows = [...side.querySelectorAll('.lib-topic > details > summary, .lib-group > summary, .lib-notes > li > a')].filter(row => row.offsetHeight);
      return {labels: places.map(link => link.textContent), fit: places.every(link => link.getBoundingClientRect().left >= edge.left
          && link.getBoundingClientRect().right <= edge.right - 8 && link.scrollWidth <= link.clientWidth + 1),
        oneRow: new Set(places.map(link => Math.round(link.getBoundingClientRect().top))).size === 1,
        short: rows.filter(row => row.getBoundingClientRect().height < 40).length};
    });
    const plans = drawer.labels.includes(say.plans);
    assert.deepEqual(drawer, {labels: [...(plans ? [say.plans] : []), say.notes, say.check], fit: true, oneRow: true, short: 0});
    await page.locator('.topbar .menu').tap();
    // the previous and next note stack on a phone
    const stacked = await page.evaluate(() => {
      const prev = document.querySelector('.note-end .page-turn-prev').getBoundingClientRect();
      const next = document.querySelector('.note-end .page-turn-next').getBoundingClientRect();
      return next.top >= prev.bottom;
    });
    assert.ok(stacked);
  } finally { await context.close(); }
}

async function dark(browser) {
  const context = await browser.newContext({viewport: {width: 1360, height: 900}, reducedMotion: 'reduce'});
  await context.addInitScript(() => localStorage.setItem('theme', 'dark'));
  try {
    const page = await context.newPage();
    await page.goto(note('.en'));
    const colors = await page.evaluate(() => {
      const style = selector => getComputedStyle(document.querySelector(selector));
      return {page: style('body').backgroundColor, side: style('#side').backgroundColor, mine: style('.topbar .topbar-reading').color,
        active: style('.lib-notes a.active').color};
    });
    assert.equal(colors.side, colors.page);
    assert.ok(light(colors.page) < 0.2, 'a dark page: ' + colors.page);
    assert.ok(light(colors.mine) > 0.6 && light(colors.active) > 0.5, JSON.stringify(colors));
  } finally { await context.close(); }
}

(async () => {
  if (!base) throw Error('Pass the served site root, including its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const lang of ['zh', 'en']) {
      await desktop(browser, lang);
      await phone(browser, lang);
      console.log(lang, 'top bar, sidebar, rail, note end, feedback menu, topic filters and phone drawer OK');
    }
    await dark(browser);
    console.log('dark theme: sidebar on the page colour, readable bar and current note OK');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
