const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');

const base = process.argv[2];
const url = (path, suffix) => new URL(path + suffix + '.html', base).href;

async function checkInferenceGuides(page, suffix) {
  const english = !suffix;
  await page.goto(url('00-foundations/deep-dives/kv-cache-and-inference', suffix) + '?view=quick');
  const preview = page.locator('#kv-quick .cache-preview');
  const cached = preview.locator('.mini-tokens span');
  const feed = preview.locator('#kv-feed-token');
  await feed.waitFor();
  assert.ok(await preview.getByRole('img', {name: english ? 'Sea otter' : '藏贝海獭'}).isVisible());
  assert.deepEqual(await cached.allTextContents(), ['A', 'B', 'C']);
  assert.equal(await preview.locator('.mini-new').textContent(), 'D');
  await feed.click();
  assert.deepEqual(await cached.allTextContents(), ['A', 'B', 'C', 'D']);
  assert.equal(await preview.locator('.mini-new').textContent(), 'E');
  assert.ok(await preview.evaluate(node => node.scrollWidth <= node.clientWidth + 1));
  await feed.click();
  assert.deepEqual(await cached.allTextContents(), ['A', 'B', 'C']);
  await page.locator('#kv-try-lab').click();
  assert.equal(await page.locator('#kv-current-input').textContent(), 'D');
  assert.equal(await page.locator('#kv-lab .plot-guide').count(), 0);

  await page.goto(url('00-foundations/deep-dives/attention-kernels', suffix) + '#sketch-rescale');
  const flash = page.locator('#sketch-rescale');
  const stages = flash.locator('.plot-choices button');
  const shares = flash.locator('.plot-share .plot-number');
  const result = flash.locator('.plot-mix-result .plot-number');
  await result.waitFor();
  assert.ok(await flash.getByRole('img', {name: english ? 'Lightning ray' : '闪电鳐'}).isVisible());
  assert.equal(await result.textContent(), '25 ÷ 1.5 ≈ 16.67');
  await stages.nth(1).click();
  assert.equal(await result.textContent(), '(50/3) ÷ 1 ≈ 16.67');
  assert.deepEqual(await shares.allTextContents(), ['1/3', '2/3', '—']);
  await stages.nth(2).click();
  assert.equal(await result.textContent(), '(50/3) ÷ 2 ≈ 8.33');
  assert.deepEqual(await shares.allTextContents(), ['1/6', '2/6', '3/6']);
  assert.ok(await flash.evaluate(node => node.scrollWidth <= node.clientWidth + 1));
}

async function checkHeads(page, suffix) {
  const english = !suffix;
  await page.goto(url('00-foundations/core/multi-head-attention', suffix) + '#sketch-heads');
  const row = page.locator('#sketch-row');
  await row.waitFor();
  const weights = row.locator('.plot-share .plot-number');
  const result = row.locator('.plot-mix-result .plot-number');
  assert.ok(await row.getByRole('img', {name: english ? 'Puff' : '泡芙'}).isVisible());
  assert.deepEqual(await weights.allTextContents(), ['75%', '25%', '0%']);
  assert.equal(await result.innerText(), '[1.5, 1]');
  await row.getByRole('button', {name: english ? 'Head B' : '头 B', exact: true}).click();
  assert.deepEqual(await weights.allTextContents(), ['25%', '75%', '0%']);
  assert.equal(await result.innerText(), '[0.5, 3]');
  await row.getByRole('button', {name: english ? /No mask/ : /不遮住/}).click();
  assert.deepEqual(await weights.allTextContents(), ['37.5%', '12.5%', '50%']);
  assert.equal(await result.innerText(), '[2.75, 2.5]');
  assert.ok(await row.evaluate(node => node.scrollWidth <= node.clientWidth));
  await row.getByRole('button', {name: english ? /Score 0/ : /设为 0/}).click();
  assert.deepEqual(await weights.allTextContents(), ['60%', '20%', '20%']);
  assert.equal(await result.innerText(), '[2, 1.6]');
  assert.ok(await row.getByRole('img', {name: english ? 'Pufferfish' : '蒙眼河豚'}).isVisible());
  assert.match(await row.locator('.plot-guide').innerText(), /e⁰ = 1.*20%.*−∞/);
  assert.ok(await row.evaluate(node => node.scrollWidth <= node.clientWidth));
  await row.getByRole('button', {name: english ? 'Head A' : '头 A', exact: true}).click();
  assert.equal(await result.innerText(), '[1.5, 1]');
  const figure = page.locator('#sketch-heads');
  await figure.waitFor();
  assert.ok(await figure.getByRole('img', {name: english ? 'Octopus' : '八爪领航员'}).isVisible());
  assert.equal(await figure.locator('.plot-wires path').count(), 8);
  for (const [method, count] of [['MHA', 8], ['GQA', 2], ['MQA', 1]]) {
    await figure.getByRole('button', {name: method, exact: true}).click();
    assert.equal(await figure.locator('.plot-nodes').last().locator('span').count(), count);
    assert.ok((await figure.locator('.plot-readout').innerText()).includes((count * 128).toLocaleString('en-US')));
  }
  assert.equal(await page.locator('.plot-table table').isVisible(), false);
  await page.locator('.plot-table summary').click();
  assert.equal(await page.locator('.plot-table table tbody tr').count(), 3);
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
}

(async () => {
  if (!base) throw Error('Pass the served site root with its trailing slash');
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try {
    for (const suffix of ['.zh', '']) {
      for (const width of [320, 390, 1380]) {
        const phone = width < 1000;
        const context = await browser.newContext({
          ...(phone ? devices['Pixel 7'] : {}), viewport:{width, height:width === 320 ? 640 : 844}, reducedMotion:'reduce'
        });
        try {
          const page = await context.newPage();
          const errors = [];
          page.on('pageerror', error => errors.push(error.message));
          await checkHeads(page, suffix);
          await checkInferenceGuides(page, suffix);
          assert.deepEqual(errors, []);
          console.log(width, suffix ? 'zh' : 'en', 'attention guides OK');
        } finally { await context.close(); }
      }
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
