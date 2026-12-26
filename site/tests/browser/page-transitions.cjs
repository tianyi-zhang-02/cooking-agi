// Page switches (static/page-transitions.css and page-transitions.js, linked from template.html): a link that
// opens a page plays a view transition of the right kind. A study plan's row opens its note and the row's title
// carries over into the note's title; the plan's next step turns the page; Back turns it back and Forward on;
// the top bar's language switch fades; a sidebar note keeps its item at the height it was clicked at. The coffee
// slip still carries over to the next receipt (static/coffee.js), and other switches from a coffee page now play.
// A switch the browser drops (the pointer moving right after the click) leaves no page error, and a reader who
// asks for less motion gets the plain switch.
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2].replace(/\/?$/, '/');

// what the new page's switch was, read after the site's own pagereveal listeners have run
function recordSwitches() {
  addEventListener('pagereveal', event => {
    const transition = event.viewTransition;
    const record = {url: location.href, played: Boolean(transition), types: [], settled: !transition};
    window.__switch = record;
    if (!transition) return;
    const heading = () => document.querySelector('.article-head h1');
    setTimeout(() => {
      record.types = transition.types ? [...transition.types].sort() : [];
      record.title = heading() ? heading().style.viewTransitionName : null;
    }, 0);
    transition.ready.then(() => { record.ran = true; }, () => { record.ran = false; });
    transition.finished.then(() => {}, () => {}).then(() => {
      record.after = heading() ? heading().style.viewTransitionName : null;
      record.settled = true;
    });
  });
}

async function settled(page, pattern) {
  await page.waitForURL(pattern);
  await page.waitForFunction(() => window.__switch && window.__switch.url === location.href && window.__switch.settled);
  return page.evaluate(() => window.__switch);
}

async function played(page, pattern, types, tag) {
  const record = await settled(page, pattern);
  assert.ok(record.played && record.ran, `${tag}: the switch to ${record.url} played`);
  assert.deepEqual(record.types, types, `${tag}: ${record.url}`);
  return record;
}

async function desktop(browser, lang) {
  const suffix = lang === 'en' ? '.html' : '.zh.html';
  const tag = `${lang} desktop`;
  const context = await browser.newContext({viewport: {width: 1390, height: 900}, deviceScaleFactor: 1});
  await context.addInitScript(recordSwitches);
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    // a plan row opens its note; the row's title becomes the note's title, and lets go of the name afterwards
    await page.goto(new URL(`learn/plans/core-75${suffix}`, base).href);
    await page.locator('a.plan-row').nth(7).click();
    let record = await played(page, /multi-head-attention.*\?plan=core-75/, ['deeper'], tag);
    assert.equal(record.title, 'note-title', tag);
    assert.equal(record.after, '', tag);
    // the shell holds still: the top bar and the wide sidebar are named, the page moves under them
    assert.equal(await page.locator('.topbar').evaluate(node => getComputedStyle(node).viewTransitionName), 'topbar', tag);
    assert.equal(await page.locator('#side').evaluate(node => getComputedStyle(node).viewTransitionName), 'side', tag);

    // the plan's next step turns the page; Back turns it back, Forward on
    await page.locator('.plan-context [data-plan-step="next"]').click();
    record = await played(page, /residual-connections.*\?plan=core-75/, ['next'], tag);
    assert.equal(record.title, '', tag + ' a page turn carries no title');
    await page.goBack();
    await played(page, /multi-head-attention.*\?plan=core-75/, ['back'], tag);
    await page.goForward();
    await played(page, /residual-connections.*\?plan=core-75/, ['forward'], tag);
    await page.locator('.plan-context [data-plan-step="prev"]').click();
    await played(page, /multi-head-attention.*\?plan=core-75/, ['prev'], tag);

    // the language switch in the top bar fades; switching back keeps this run's language for the links below
    const other = lang === 'en' ? /multi-head-attention\.zh\.html/ : /multi-head-attention\.html/;
    await page.locator('.topbar [data-language-switch]').click();
    await played(page, other, ['top'], tag);
    await page.locator('.topbar [data-language-switch]').click();
    await played(page, lang === 'en' ? /multi-head-attention\.html/ : /multi-head-attention\.zh\.html/, ['top'], tag);

    // a sidebar note opens with its item where it was clicked
    const item = await page.locator('#side-directory a[data-note]:not(.active)').evaluateAll(links => {
      const box = document.querySelector('#side .side-scroll').getBoundingClientRect();
      const link = links.find(node => {
        const rect = node.getBoundingClientRect();
        return node.checkVisibility() && rect.top > box.top + 200 && rect.bottom < box.bottom - 40;
      });
      if (!link) return null;
      link.dataset.pick = '1';
      return {top: link.getBoundingClientRect().top, href: link.href};
    });
    assert.ok(item, tag + ' a sidebar note in view');
    await page.locator('#side-directory a[data-pick]').click();
    await played(page, url => url.href === item.href, ['side'], tag);
    const top = await page.locator('#side-directory a.active[data-note]').evaluate(node => node.getBoundingClientRect().top);
    assert.ok(Math.abs(top - item.top) <= 2, `${tag}: the sidebar item moved from ${item.top} to ${top}`);

    // the pointer moving right after a click may make the browser drop the switch: the page still opens, quietly
    await page.goto(new URL(`learn/plans/core-75${suffix}`, base).href);
    const row = page.locator('a.plan-row').nth(8);
    const box = await row.boundingBox();
    await row.click();
    for (let step = 1; step <= 12; step++) {
      await page.mouse.move(box.x + box.width / 2 + step * 6, box.y + box.height / 2 + step * 3);
      await page.waitForTimeout(25);
    }
    await settled(page, /residual-connections.*\?plan=core-75/);

    // the coffee slip carries over to the next receipt; any other switch from a coffee page plays
    await page.goto(new URL(`00-foundations/core/multi-head-attention${suffix}#coffee-receipt`, base).href);
    await page.locator('.coffee-slip').waitFor();
    await page.locator('.coffee-slip .coffee-foot a').click();
    await played(page, /training-step.*#coffee-receipt/, ['coffee-receipt', 'deeper'], tag);
    await page.locator('.note-end .page-turn:not(.plan-turn) .page-turn-next').click();
    await played(page, /generalization/, ['next'], tag);
    assert.deepEqual(errors, [], tag);
    console.log(tag, 'deeper, next, back, forward, prev, language, sidebar, dropped switch and coffee OK');
  } finally { await context.close(); }
}

async function phone(browser) {
  const context = await browser.newContext({...devices['Pixel 7'], viewport: {width: 390, height: 844}});
  await context.addInitScript(recordSwitches);
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  try {
    await page.goto(new URL('learn/plans/core-75.html', base).href);
    await page.locator('a.plan-row').nth(7).tap();
    const record = await played(page, /multi-head-attention.*\?plan=core-75/, ['deeper'], 'phone');
    assert.equal(record.title, 'note-title', 'phone');
    // the drawer leaves with the page
    assert.equal(await page.locator('#side').evaluate(node => getComputedStyle(node).viewTransitionName), 'none', 'phone');
    await page.locator('.note-end .plan-turn .page-turn-next').tap();
    await played(page, /residual-connections.*\?plan=core-75/, ['next'], 'phone');
    assert.deepEqual(errors, [], 'phone');
    console.log('phone deeper and next OK');
  } finally { await context.close(); }
}

async function calm(browser) {
  const context = await browser.newContext({viewport: {width: 1390, height: 900}, reducedMotion: 'reduce'});
  await context.addInitScript(recordSwitches);
  const page = await context.newPage();
  try {
    await page.goto(new URL('learn/plans/core-75.html', base).href);
    await page.locator('a.plan-row').nth(7).click();
    const record = await settled(page, /multi-head-attention.*\?plan=core-75/);
    assert.equal(record.played, false, 'less motion: the plain switch');
    assert.equal(await page.locator('.topbar').evaluate(node => getComputedStyle(node).viewTransitionName), 'none');
    console.log('reduced motion: plain switch OK');
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const lang of ['en', 'zh']) await desktop(browser, lang);
    await phone(browser);
    await calm(browser);
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
