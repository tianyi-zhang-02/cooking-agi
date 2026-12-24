const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {chromium, devices} = require('playwright');

const [base, output] = process.argv.slice(2);
const target = relative => new URL(relative, base).href;

async function check(browser, lang, mobile) {
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}), viewport: {width:mobile ? 390 : 1360, height:mobile ? 844 : 900},
    deviceScaleFactor:1, reducedMotion:'reduce'
  });
  try {
    const page = await context.newPage();
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    const suffix = lang === 'en' ? '.html' : '.zh.html';
    const other = lang === 'en' ? '.zh.html' : '.html';
    const checkWidth = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'no horizontal page scroll');
    const capture = async view => {
      if (output) await page.screenshot({path:path.join(output, [view, lang, mobile ? 'phone' : 'desktop'].join('-') + '.png')});
    };
    await page.goto(target('topics/index' + suffix));
    await checkWidth();
    assert.equal(await page.locator('[data-notes-group]').count(), 4);
    assert.equal(await page.locator('[data-notes-section]').count(), 11);
    await capture('notes');
    await page.locator('[data-notes-group="applications"]').click();
    await page.waitForURL(url => url.hash === '#shelf-applications');
    assert.equal(await page.locator('[data-notes-section]:visible').count(), 3);
    await page.locator('[data-notes-group="all"]').click();
    await page.locator('[data-notes-topic="transformer"]').click();
    await page.waitForURL(url => url.hash === '#topic-transformer');
    const preview = page.locator('#topic-transformer');
    assert.equal(await page.locator('[data-notes-section]:visible').count(), 1);
    assert.ok(await preview.locator('.nl-q:visible').count() > 3);
    await capture('transformer');
    await preview.locator('a.nl-link[href$="multi-head-attention' + suffix + '"]').click();
    const comparison = page.locator('.head-split').first();
    await comparison.waitFor();
    assert.deepEqual(await comparison.locator('span').evaluateAll(labels =>
      labels.map(label => label.textContent.split(' ').pop())), ['75%', '25%', '25%', '75%']);
    await checkWidth();
    await capture('attention');
    if (!mobile) {
      // the rail lists the section headings only, under "On this page"
      assert.equal(await page.locator('.rail .rail-title').textContent(), lang === 'zh' ? '本页内容' : 'On this page');
      assert.equal(await page.locator('.rail-summary-option, .rail .toc li.has-line').count(), 0);
      assert.ok(await page.locator('.rail .toc a').count() > 3);
    }
    await page.goBack();
    // back on the list, the topic is still chosen
    await page.waitForFunction(() => document.querySelector('[data-notes-topic="transformer"]')?.getAttribute('aria-pressed') === 'true');
    await preview.locator('a.nl-open').click();
    await page.locator('.article-body a[href$="multi-head-attention' + suffix + '"]').first().click();
    const menu = page.locator('.topbar .menu');
    if (mobile) await menu.tap();
    const tree = page.locator('#side-directory');
    const current = tree.locator('a.active[data-note]');
    // the tree opens on the current note, in view; another topic folds open from its row (no Current note / Collapse others row)
    assert.equal(await page.locator('[data-side-current], [data-side-collapse]').count(), 0);
    assert.ok(await current.evaluate(link => {
      const box = link.getBoundingClientRect(), view = link.closest('.side-scroll').getBoundingClientRect();
      return box.top >= view.top && box.bottom <= view.bottom;
    }));
    await tree.locator('details.lib-topic-d:not([open]) > summary').first().click({position:{x:12,y:15}});
    assert.equal(await tree.locator('details.lib-topic-d[open]').count(), 2);
    if (mobile) await menu.tap();
    const outline = page.locator('.note-outline');
    assert.equal(await page.locator('.mobile-toc').count(), 1);
    assert.equal(await outline.locator('.brief-points').isVisible(), false);
    const start = await page.locator('.article-body').boundingBox();
    assert.ok(start.y < page.viewportSize().height - 100, 'article body starts below the fold');
    await outline.locator('summary').click();
    assert.equal(await outline.locator('.brief-points li:visible').count(), 3);
    assert.equal(await outline.locator('nav').isVisible(), mobile);
    await outline.locator('summary').click();
    const entry = page.locator('.head-practice');
    const href = await entry.evaluate(link => link.href);
    assert.ok(href.includes('learn/self-check' + suffix + '#practice-note-'));
    assert.equal(await page.locator('.note-practice').evaluate(link => link.href), href);
    await entry.click();
    await page.waitForURL(href, {waitUntil: 'domcontentloaded'});
    const select = page.locator('#practice-scope');
    const note = new URL(href).hash.slice(10);
    assert.equal(await select.inputValue(), note);
    const rows = page.locator('[data-practice-note]:visible');
    assert.ok(await rows.count() > 1);
    const active = page.locator('.check-nav a[aria-current="location"]');
    assert.equal(await active.getAttribute('data-check-choice'), note);
    const setup = rows.nth(1).locator('.qa-given');
    assert.ok(await setup.isVisible());
    assert.match(await setup.textContent(), lang === 'zh' ? /^题设：/ : /^Given: /);
    assert.equal(await rows.nth(1).locator('.qa-answer').isVisible(), false);
    assert.deepEqual(await rows.evaluateAll(nodes => [...new Set(nodes.map(row => row.dataset.practiceNote))]), [note]);
    assert.ok((await page.locator('.practice-source').getAttribute('href')).includes('multi-head-attention' + suffix));
    await checkWidth();
    await capture('self-check');
    const warmup = page.locator('.mask-check');
    await warmup.waitFor();
    const choices = warmup.locator('.mask-choices button');
    const result = warmup.locator('.mask-result');
    assert.equal(await result.isVisible(), false);
    const weights = [0, 1, 4].map(mass => 100 * mass / (3 + 1 + mass) + '%');
    assert.deepEqual(await choices.allTextContents(), weights);
    const explanations = new Set();
    for (const weight of weights) {
      await warmup.getByRole('button', {name:weight, exact:true}).click();
      assert.equal(await warmup.locator('[aria-pressed=true]').textContent(), weight);
      explanations.add(await warmup.locator('.mask-reason').innerText());
      assert.deepEqual(await result.locator('tbody td:last-child').allTextContents(), weights);
      assert.equal(await result.locator('.mask-answer td:last-child').innerText(), '20%');
      assert.ok(await result.locator('.table-wrap').evaluate(table => table.scrollWidth <= table.clientWidth + 1),
        'all four columns of the answer must fit without swiping');
      await checkWidth();
    }
    assert.equal(explanations.size, 3);
    await capture('feedback');
    await warmup.locator('.mask-actions button').click();
    assert.equal(await result.isVisible(), false);
    assert.equal(await choices.first().evaluate(button => button === document.activeElement), true);
    const anchor = lang === 'zh' ? '#3-softmax' : '#3-apply-softmax-to-every-row';
    await warmup.locator('.mask-actions a').click();
    await page.waitForURL(target('00-foundations/core/multi-head-attention' + suffix + anchor));
    assert.ok(await page.evaluate(() => !!document.getElementById(location.hash.slice(1))));
    await page.goBack();
    await warmup.waitFor();
    await page.locator('.topbar .lang-btn').click();
    // a switch to English says ?lang=en, so a browser that saved 中文 still gets English
    await page.waitForURL(target('learn/self-check' + other + (lang === 'en' ? '' : '?lang=en') + '#practice-' + note));
    assert.equal(await select.inputValue(), note);
    if (mobile) await menu.tap();
    assert.ok(await active.isVisible());
    const topicLink = page.locator('.check-topic[open] > summary a[data-check-choice="transformer"]');
    const topicCount = Number(await topicLink.locator('.lib-count').textContent());
    await topicLink.click();
    await page.waitForURL(url => url.hash === '#practice-transformer');
    await page.waitForFunction(() => document.querySelector('#practice-scope').value === 'transformer');
    assert.equal(await warmup.isVisible(), false);
    assert.equal(await rows.count(), topicCount);
    assert.equal(await active.getAttribute('data-check-choice'), 'transformer');
    if (mobile) {
      assert.equal(await menu.getAttribute('aria-expanded'), 'false');
      await menu.tap();
    }
    await page.locator('.check-nav a[data-check-choice="' + note + '"]').click();
    await page.waitForURL(url => url.hash === '#practice-' + note);
    await page.waitForFunction(key => document.querySelector('#practice-scope').value === key, note);
    assert.equal(await select.inputValue(), note);
    await page.locator('.desk-change').click();
    await select.selectOption('inference');
    await page.waitForURL(url => url.hash === '#practice-inference');
    assert.deepEqual(await rows.evaluateAll(nodes => [...new Set(nodes.map(row => row.dataset.practiceTopic))]), ['inference']);
    await page.locator('.practice-options > summary').click();
    await page.locator('[data-qb-show="answered"]').click();
    if (await rows.count()) {
      await page.locator('[data-qb="random"]').click();
      assert.equal(await page.locator('.is-picked:visible').getAttribute('data-practice-topic'), 'inference');
      await page.locator('.is-picked summary').click();
      assert.ok(await page.locator('.is-picked .qa-answer').isVisible());
    }
    await page.goBack();
    assert.equal(await select.inputValue(), note);
    // the switch saved the other language; an explicit English address still opens English
    await page.goto(target('learn/self-check' + suffix + (lang === 'en' ? '?lang=en' : '') + '#q-agents'));
    assert.equal(await select.inputValue(), '');
    const givens = page.locator('.qa-given');
    assert.ok(await givens.count() > 0);
    assert.ok(await givens.locator('.katex').count() > 0);
    assert.equal(await givens.locator('.katex-error').count(), 0);
    assert.ok(await givens.evaluateAll(nodes => nodes.every(node => node.scrollWidth <= node.clientWidth + 2)));
    assert.ok(await page.locator('#q-agents').isVisible());
    assert.equal(await active.getAttribute('href'), '#q-agents');
    assert.ok(await rows.count() > 100);
    assert.deepEqual(errors, []);
    console.log(lang, mobile ? 'mobile' : 'desktop', 'catalogue, contextual questions, source, switch language, topic filter, Back and old anchor OK');
  } finally { await context.close(); }
}

(async () => {
  if (output) fs.mkdirSync(output, {recursive:true});
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try { for (const lang of ['zh','en']) for (const mobile of [true,false]) await check(browser,lang,mobile); }
  finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
