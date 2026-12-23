const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const base = process.argv[2];

async function checkBlip(page, suffix) {
  await page.goto(new URL('03-multimodal-learning/blip-and-q-former' + suffix + '.html', base).href);
  const graphs = page.locator('pre.mermaid svg');
  await graphs.nth(1).locator('.node').first().waitFor();
  const diagrams = await graphs.evaluateAll(roots => roots.map(root => {
    const view = root.viewBox.baseVal;
    const drawing = root.querySelector('g').getBBox();
    const clipped = [...root.querySelectorAll('foreignObject')].filter(label =>
      label.scrollWidth > label.clientWidth + 1 || label.scrollHeight > label.clientHeight + 1);
    return {
      nodes: root.querySelectorAll('.node').length,
      edges: [...root.querySelectorAll('.flowchart-link')].map(edge => edge.id),
      clipped: clipped.map(label => label.textContent),
      fits: drawing.x >= view.x - 1 && drawing.y >= view.y - 1 &&
        drawing.x + drawing.width <= view.x + view.width + 1 &&
        drawing.y + drawing.height <= view.y + view.height + 1
    };
  }));
  assert.deepEqual(diagrams.map(graph => graph.nodes), [7, 7]);
  assert.deepEqual(diagrams.map(graph => graph.edges.length), [6, 7]);
  assert.equal(new Set(diagrams.flatMap(graph => graph.edges)).size, 13);
  for (const diagram of diagrams) {
    assert.deepEqual(diagram.clipped, []);
    assert.ok(diagram.fits);
  }
}

async function checkQuantization(page, suffix) {
  await page.goto(new URL('12-infra/quantization/weight-only-and-ptq' + suffix + '.html', base).href);
  await page.locator('.article-body .katex-display').first().waitFor();
  assert.equal(await page.locator('.katex-error').count(), 0);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
  for (const value of ['0.491', '0.0079']) {
    const table = page.locator('.article-body .table-wrap').filter({hasText:value});
    await table.scrollIntoViewIfNeeded();
    assert.ok(await table.evaluate(frame => {
      frame.scrollLeft = frame.scrollWidth;
      const last = frame.querySelector('tr:last-child td:last-child').getBoundingClientRect();
      return last.right <= frame.getBoundingClientRect().right + 1 && last.right <= innerWidth + 1;
    }));
  }
}

(async () => {
  if (!base) throw Error('Pass the served site root, including its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try {
    for (const width of [320, 390]) {
      const page = await browser.newPage({...devices['Pixel 7'], viewport:{width,height:844}, reducedMotion:'reduce'});
      try {
        for (const suffix of ['.zh', '']) {
          await checkBlip(page, suffix);
          await checkQuantization(page, suffix);
          console.log(width + 'px ' + (suffix ? 'zh' : 'en') + ': BLIP diagrams, quantization formulas and tables OK');
        }
      } finally { await page.close(); }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
