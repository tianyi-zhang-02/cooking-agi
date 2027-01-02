// A note's path (site/note_path.py, static/note-path.js): the steps in the head, the slim bar and the rail follow the
// reader; the answer opens behind its button; the optional sections stay folded until a link, a landing address or
// the reader opens one; nothing scrolls sideways on a phone. Where the rail has no room, the bar opens its contents.
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2].replace(/\/?$/, '/');

// the contents under the bar: the rail's list with the reader's place marked, one tap from anywhere in the note
async function contents(browser, lang, width, theme) {
  const tag = `contents ${lang} ${width}px ${theme}`;
  const context = await browser.newContext({...(width < 700 ? devices['Pixel 7'] : {}), viewport: {width, height: 780}, reducedMotion: 'reduce'});
  await context.addInitScript(value => localStorage.setItem('theme', value), theme);
  const page = await context.newPage();
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const scrolled = () => page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(scrollY)))));
  try {
    await page.goto(new URL('00-foundations/core/multi-head-attention' + (lang === 'en' ? '.html' : '.zh.html'), base).href);
    const opener = page.locator('.path-bar-open');
    const list = page.locator('.path-contents');
    assert.equal(await opener.isVisible(), false, tag + ' nothing to open before the bar shows');
    await page.evaluate(() => scrollTo({top: document.querySelector('.path-badge[data-path-step="3"]').getBoundingClientRect().top + scrollY - 80, behavior: 'instant'}));
    await page.waitForFunction(() => document.querySelector('.path-bar').classList.contains('is-on'));
    if (width >= 1280) {
      assert.equal(await opener.isVisible(), false, tag + ' the rail is there');
      return;
    }
    await opener.waitFor();
    const box = await opener.boundingBox();
    assert.ok(box.height >= 44 && box.width > width * .5, `${tag}: the bar is ${box.width} by ${box.height}`);
    assert.ok(await page.locator('.path-bar-title').isVisible(), tag + ' the bar names the step');

    // opens with the third step marked, lists what the rail lists, and covers the text
    const at = await scrolled();
    await opener.click();
    assert.equal(await opener.getAttribute('aria-expanded'), 'true', tag);
    const links = await list.locator('li a').evaluateAll(nodes => nodes.map(node => node.getAttribute('href')));
    assert.deepEqual(links, await page.locator('.rail .toc a').evaluateAll(nodes => nodes.map(node => node.getAttribute('href'))), tag);
    assert.equal(await list.locator('li.toc-step').count(), 6, tag);
    assert.equal(await list.locator('[aria-current] i').textContent(), '3', tag);
    for (const link of await list.locator('a').all()) assert.ok((await link.boundingBox()).height >= 44, tag + ' rows big enough to tap');
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), tag + ' scrolls sideways');
    const bounds = await list.boundingBox();
    assert.ok(bounds.y + bounds.height < 780 && Math.abs(bounds.y - box.y - box.height) <= 2, tag + ' hangs under the bar, inside the screen');
    if (process.env.SCREENSHOT_DIR) await page.screenshot({path: `${process.env.SCREENSHOT_DIR}/contents-${lang}-${width}-${theme}.png`});

    // Esc, a tap beside it and the button itself close it; the page has not moved
    await page.keyboard.press('Escape');
    assert.equal(await list.isVisible(), false, tag);
    assert.ok(await opener.evaluate(node => node === document.activeElement), tag + ' focus returns to the bar');
    await opener.click();
    await page.mouse.click(bounds.x + bounds.width / 2, bounds.y + bounds.height + 40);
    assert.equal(await list.isVisible(), false, tag);
    await opener.press('Enter');
    await opener.press('Enter');
    assert.equal(await list.isVisible(), false, tag);
    assert.equal(await scrolled(), at, tag + ' the page stays where it was');

    // a step, then an optional section, which opens; each lands under the bar, and Back returns
    const landed = async id => {
      await page.waitForFunction(target => {
        const top = document.getElementById(target).getBoundingClientRect().top;
        return top >= document.querySelector('.path-bar').getBoundingClientRect().bottom - 1 && top < innerHeight / 2;
      }, id);
      assert.equal(await list.isVisible(), false, tag);
    };
    const fifth = (await page.locator('.rail .toc li[data-path-stop="5"] a').getAttribute('href')).slice(1);
    await opener.click();
    await list.locator('li[data-path-stop="5"] a').click();
    await landed(fifth);
    await opener.click();
    assert.equal(await list.locator('[aria-current] i').textContent(), '5', tag);
    await list.locator('a[href="#compare-heads"]').click();
    await landed('compare-heads');
    assert.ok(await page.evaluate(() => document.getElementById('compare-heads').closest('details').open), tag);
    await page.goBack();
    await landed(fifth);

    // and the top, where the bar goes away
    await opener.click();
    await list.locator('.path-contents-top').click();
    await page.waitForFunction(() => scrollY < 200 && !document.querySelector('.path-bar').classList.contains('is-on'));
    assert.deepEqual(errors, [], tag);
  } finally { await context.close(); }
}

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
  const url = (note, hash = '') => new URL(`00-foundations/core/${note}${suffix}${hash}`, base).href;
  const label = () => page.locator('.path-bar-step').textContent();
  const stepOf = (i, n) => lang === 'en' ? `Step ${i} of ${n}` : `第 ${i} / ${n} 步`;
  const to = async (selector, offset = 0) => {
    await page.evaluate(([sel, off]) => {
      const node = document.querySelector(sel);
      scrollTo({top: node.getBoundingClientRect().top + scrollY - off, behavior: 'instant'});
    }, [selector, offset]);
    await page.waitForFunction(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(() => resolve(true)))));
  };
  try {
    await page.goto(url('multi-head-attention'));
    const road = page.locator('.path-road');
    const bar = page.locator('.path-bar');

    // the head: six numbered stops and the optional rest; the first step is current; the bar waits
    assert.equal(await road.locator('li[data-path-stop]').count(), 6, tag);
    assert.equal(await road.locator('[data-path-label]').textContent(), stepOf(1, 6), tag);
    assert.ok(await road.locator('li[data-path-stop="1"]').evaluate(node => node.classList.contains('is-current')), tag);
    assert.equal(await bar.evaluate(node => node.classList.contains('is-on')), false, tag);
    assert.equal(await page.locator('details.path-opt').count(), 5, tag);
    assert.equal(await page.locator('details.path-opt[open]').count(), 0, tag + ' optional sections start folded');
    if (mobile) {
      for (const stop of await road.locator('li[data-path-stop] a').all()) {
        const box = await stop.boundingBox();
        assert.ok(box.width >= 24 && box.height >= 24, tag + ' stops big enough to tap');
      }
    }

    // reading step three: the bar shows, the head, bar and rail agree on where the reader is
    await to('.path-badge[data-path-step="3"]', 80);
    assert.ok(await bar.evaluate(node => node.classList.contains('is-on')), tag + ' bar on');
    assert.equal(await label(), stepOf(3, 6), tag);
    const states = await page.locator('.path-bar [data-path-stop]').evaluateAll(nodes => nodes.map(node =>
      node.classList.contains('is-current') ? 'current' : node.classList.contains('is-done') ? 'done' : ''));
    assert.deepEqual(states, ['done', 'done', 'current', '', '', ''], tag);
    if (!mobile) {
      assert.ok(await page.locator('.rail li.toc-step[data-path-stop="3"]').evaluate(node => node.classList.contains('is-current')), tag);
      assert.equal(await page.locator('.rail li.toc-label').count(), 1, tag);
    }

    // the answer to Your turn opens behind its button
    const turn = page.locator('.path-turn').first();
    await to('.path-turn', 200);
    assert.equal(await turn.locator('.path-answer').isVisible(), false, tag);
    await turn.locator('summary').click();
    assert.ok(await turn.locator('.path-answer').isVisible(), tag + ' answer shown');

    // past the main path: the bar says so; the folded sections keep their headings in view
    await to('#path-optional', 60);
    assert.equal(await label(), lang === 'en' ? 'Main path done' : '主线读完了', tag);
    assert.ok(await page.locator('details.path-opt[data-path-opt="compare-heads"] summary h2').isVisible(), tag);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), tag + ' scrolls sideways');

    // a link into a folded section opens it
    const optional = page.locator('details.path-opt').nth(3);
    const id = await optional.locator('summary h2').getAttribute('id');
    if (mobile) {
      await page.evaluate(target => { location.hash = target; }, id);
    } else {
      await page.locator(`.rail a[href="#${id}"]`).click();
    }
    await page.waitForFunction(target => document.getElementById(target).closest('details').open, id);

    // landing on an address inside a folded section opens it and brings the target into view
    await page.goto(url('multi-head-attention', '#sketch-heads'));
    await page.waitForFunction(() => document.querySelector('details.path-opt[data-path-opt="compare-heads"]').open);
    await page.waitForFunction(() => {
      const box = document.getElementById('sketch-heads').getBoundingClientRect();
      return box.top < innerHeight && box.bottom > 0;
    });

    // optional sections between steps fold too; the head counts only the optional rest after the main path
    await page.goto(url('tokenization'));
    assert.equal(await page.locator('.path-road li[data-path-stop]').count(), 7, tag);
    assert.match(await page.locator('.path-road .path-stop-rest').textContent(), lang === 'en' ? /\+1 optional/ : /\+1 节选读/);
    assert.equal(await page.locator('details.path-opt').count(), 2, tag);
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), tag + ' scrolls sideways');
    assert.deepEqual(errors, [], tag);
  } finally {
    await context.close();
  }
}

(async () => {
  const browser = await chromium.launch({channel: process.env.CHROME_CHANNEL || undefined});
  try {
    await check(browser, 'en', false);
    await check(browser, 'zh', false);
    await check(browser, 'en', true);
    await Promise.all([['zh', 320, 'light'], ['en', 390, 'dark'], ['zh', 820, 'light'], ['en', 1180, 'light'], ['en', 1280, 'light']]
      .map(([lang, width, theme]) => contents(browser, lang, width, theme)));
  } finally {
    await browser.close();
  }
  console.log('note path: ok');
})().catch(error => { console.error(error); process.exit(1); });
