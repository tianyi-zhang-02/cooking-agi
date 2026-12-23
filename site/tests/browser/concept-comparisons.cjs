const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const base = process.argv[2];
const examples = [
  ['core/normalization', 'norm', ['(1 − 2) ÷ 1 = −1', '(1 − 0.5) ÷ 0.5 = 1', '1 ÷ √5 ≈ 0.447']],
  ['core/residual-connections', 'skip', ['∂L/∂x = 0.8', '∂L/∂x = 0', '∂L/∂x = 2']],
  ['core/embeddings-and-similarity', 'direction', ['a = 2', 'a ≈ 0.707']],
  ['moe/load-balancing', 'slots', ['6 / 4', '6 / 6', '4 / 4']]
];

async function compare(page, suffix, mobile) {
  for (const [note, kind, results] of examples) {
    const selector = '#sketch-' + kind;
    // each comparison ends on the language switch, which saves the other language; ?lang=en opens English regardless
    await page.goto(new URL('00-foundations/' + note + (suffix ? '.zh.html' : '.html?lang=en') + selector, base).href);
    const figure = page.locator(selector);
    await figure.waitFor();
    const buttons = figure.getByRole('button');
    assert.equal(await buttons.count(), results.length);
    for (const index of [...results.keys(), 0]) {
      const button = buttons.nth(index);
      if (mobile) await button.tap();
      else await button.press('Enter');
      assert.equal(await button.getAttribute('aria-pressed'), 'true');
      assert.equal(await figure.locator('[aria-pressed=true]').count(), 1);
      assert.ok((await figure.locator('.plot-body').innerText()).includes(results[index]), kind);
      assert.equal(/[\u4e00-\u9fff]/.test(await figure.innerText()), Boolean(suffix));
      assert.ok(await figure.evaluate(node => node.scrollWidth <= node.clientWidth + 1));
      if (kind === 'slots') {
        assert.equal(await figure.locator('.plot-slot-row .plot-negative').count(), [2, 0, 0][index]);
        assert.equal(await figure.locator('.plot-slot-row .plot-cut').count(), [2, 4, 0][index]);
      }
      if (kind === 'norm') {
        assert.deepEqual(await figure.locator('.plot-axis .plot-blue').allTextContents(),
          index === 1 ? ['1', '0'] : ['1', '3']);
      }
    }
    assert.equal(await page.locator('.katex-error').count(), 0);
    await figure.evaluate(node => node.scrollIntoView({block: 'center', behavior: 'instant'}));
    const switcher = await page.locator('.topbar [data-language-switch]').boundingBox();
    const centerX = switcher.x + switcher.width / 2;
    const centerY = switcher.y + switcher.height / 2;
    if (mobile) await page.touchscreen.tap(centerX, centerY);
    else await page.mouse.click(centerX, centerY);
    // the Chinese page's switch says ?lang=en, so a browser that saved 中文 still gets English
    const translated = '00-foundations/' + note + (suffix ? '.html?lang=en' : '.zh.html') + selector;
    await page.waitForURL(new URL(translated, base).href, {timeout: 5000});
    await page.waitForFunction(id => {
      const plot = document.querySelector(id);
      const header = document.querySelector('.topbar').getBoundingClientRect();
      const bounds = plot.getBoundingClientRect();
      return bounds.top >= header.bottom - 2 && bounds.top < innerHeight / 2;
    }, selector, {timeout: 5000});
  }
}

(async () => {
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const width of [320, 390, 1380]) {
      const mobile = width < 1000;
      const page = await browser.newPage({
        ...(mobile ? devices['Pixel 7'] : {}), viewport: {width, height: 844}, reducedMotion: 'reduce'
      });
      try {
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        for (const suffix of ['.zh', '']) await compare(page, suffix, mobile);
        assert.deepEqual(errors, []);
        console.log(width, 'bilingual comparisons OK');
      } finally { await page.close(); }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
