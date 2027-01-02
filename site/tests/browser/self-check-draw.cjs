// The self-check's random question (static/app.js): it opens under the button as the only question on the page, each
// question comes once a round, Back from its note returns to it, and the list comes back as it was.
const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2].replace(/\/?$/, '/');

async function check(browser, lang, width, theme) {
  const tag = `${lang} ${width}px ${theme}`;
  const zh = lang === 'zh';
  const context = await browser.newContext({
    ...(width < 700 ? devices['Pixel 7'] : {}), deviceScaleFactor: 1, viewport: {width, height: 844}, reducedMotion: 'reduce'
  });
  await context.addInitScript(value => localStorage.setItem('theme', value), theme);
  const page = await context.newPage();
  page.setDefaultTimeout(8000);
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  const url = hash => new URL('learn/self-check' + (zh ? '.zh.html' : '.html') + hash, base).href;
  const rows = page.locator('[data-practice-note]:visible');
  const picked = page.locator('.is-picked');
  const count = page.locator('.qb-drawn-count');
  const act = name => page.locator('.qb-drawn-acts').getByText(name, {exact: true});
  const words = zh ? {reveal: '看答案', next: '换一题', note: '打开笔记 →', back: '回到题目列表', quick: '作答'}
    : {reveal: 'Show the answer', next: 'Another question', note: 'Open the note →', back: 'Back to the list', quick: 'Answer it'};
  const place = (i, n) => zh ? `第 ${i} / ${n} 题` : `Question ${i} of ${n}`;
  const inView = async (locator, why) => {
    const box = await locator.boundingBox();
    assert.ok(box && box.y >= 0 && box.y + Math.min(box.height, 60) <= 844, `${tag}: ${why} at ${box && box.y}`);
  };
  const fits = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), tag + ' scrolls sideways');
  try {
    await page.goto(url(''));
    const listed = await rows.count();
    const answered = await page.locator('details.qa:visible').count();
    assert.ok(listed > answered && answered > 3, `${tag}: ${listed} listed, ${answered} answered here`);
    const list = await rows.evaluateAll(nodes => nodes.map(node => node.querySelector('.qa-q').textContent));

    // one question, under the button, its answer still closed
    await page.locator('.qb-random').click();
    assert.equal(await rows.count(), 1, tag);
    assert.ok((await count.textContent()).startsWith(place(1, answered)), tag);
    await inView(picked, 'the question');
    await inView(act(words.reveal), 'the button under it');
    assert.equal(await picked.locator('.qa-answer').isVisible(), false, tag);
    for (const control of await page.locator('.qb-drawn-acts > *, .qb-drawn-head > button').all()) {
      assert.ok((await control.boundingBox()).height >= 44, tag + ' big enough to tap');
    }
    await fits();

    // the answer opens in place, and its own button steps aside
    await act(words.reveal).click();
    assert.ok(await picked.locator('.qa-answer').isVisible(), tag);
    assert.equal(await act(words.reveal).isVisible(), false, tag);
    assert.equal(await picked.locator('.desk-next').isVisible(), false, tag + ' no next question in a hidden list');
    await fits();

    // a round asks every question once; the next round starts with another one
    const seen = [await picked.locator('.qa-q').textContent()];
    for (let i = 2; i <= answered; i++) {
      await act(words.next).click();
      assert.ok((await count.textContent()).startsWith(place(i, answered)), tag);
      assert.equal(await picked.locator('.qa-answer').isVisible(), false, tag);
      await inView(picked, 'question ' + i);
      seen.push(await picked.locator('.qa-q').textContent());
    }
    assert.equal(new Set(seen).size, answered, tag + ' each question once');
    await act(words.next).click();
    assert.ok((await count.textContent()).startsWith(place(1, answered)), tag);
    assert.notEqual(await picked.locator('.qa-q').textContent(), seen.at(-1), tag);

    // its note, and back to the same question
    const question = await picked.locator('.qa-q').textContent();
    await act(words.note).click();
    await page.waitForURL(link => !link.pathname.includes('self-check'));
    await page.goBack();
    await picked.waitFor();
    assert.equal(await picked.locator('.qa-q').textContent(), question, tag + ' Back returns to it');
    assert.equal(await rows.count(), 1, tag);

    // the list comes back as it was, and a reload stays on it
    await page.getByText(words.back, {exact: true}).click();
    assert.equal(await page.locator('.qb-drawn-head, .qb-drawn-acts, .is-picked').count(), 0, tag);
    assert.deepEqual(await rows.evaluateAll(nodes => nodes.map(node => node.querySelector('.qa-q').textContent)), list, tag);
    assert.ok(await page.locator('.qb-random').evaluate(node => node === document.activeElement), tag);
    await page.reload();
    assert.equal(await rows.count(), listed, tag);

    // opening all shows the list again; so does another set
    await page.locator('.qb-random').click();
    await page.locator('.practice-options > summary').click();
    await page.locator('[data-qb="open"]').click();
    assert.equal(await rows.count(), listed, tag);
    await page.locator('.qb-random').click();
    await page.locator('.review-modes [data-review="quick"]').click();
    await page.locator('[data-review="quick"][aria-current]').waitFor();
    assert.ok(await rows.count() > 1, tag);

    // a quick check is answered by its choices
    await page.locator('.qb-random').click();
    await act(words.quick).click();
    await picked.locator('.quick-options button').first().click();
    assert.ok(await picked.locator('.quick-solution').isVisible(), tag);
    await fits();

    // questions whose answer is in a note: no answer to open here, the note is one tap away
    await page.goto(url('#practice-all'));
    await page.locator('[data-review="all"][aria-current]').waitFor();
    await page.locator('.practice-options').evaluate(node => { node.open = true; });
    await page.locator('[data-qb-show="ask"]').click();
    await page.locator('.qb-random').click();
    assert.equal(await rows.count(), 1, tag);
    assert.equal(await act(words.reveal).count(), 0, tag);
    assert.ok(await act(words.note).isVisible(), tag);
    assert.doesNotMatch(await count.textContent(), /↗/, tag);
    assert.equal(await page.locator('.q-meta:visible').count(), 0, tag + ' no counts of the list beside one question');

    // the plus sign stays off the label of Filter & expand
    assert.ok(await page.locator('.practice-options > summary').evaluate(node => {
      const range = document.createRange();
      range.selectNodeContents(node);
      const sign = parseFloat(getComputedStyle(node, '::after').right) + parseFloat(getComputedStyle(node, '::after').width);
      return node.getBoundingClientRect().right - sign >= range.getBoundingClientRect().right;
    }), tag + ' the sign covers the label');

    // an address that asks for a question lands on one
    await page.goto(new URL('topics/index' + (zh ? '.zh.html' : '.html'), base).href);
    await page.goto(url('#random'));
    await picked.waitFor();
    assert.equal(await rows.count(), 1, tag);
    assert.deepEqual(errors, [], tag);
  } finally { await context.close(); }
}

(async () => {
  const browser = await chromium.launch({channel: process.env.CHROME_CHANNEL || undefined});
  try {
    await Promise.all([['zh', 320, 'light'], ['en', 390, 'dark'], ['zh', 820, 'light'], ['en', 1280, 'light']]
      .map(([lang, width, theme]) => check(browser, lang, width, theme)));
  } finally { await browser.close(); }
  console.log('self-check draw: ok');
})().catch(error => { console.error(error); process.exit(1); });
