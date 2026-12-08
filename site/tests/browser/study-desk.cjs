const {chromium, devices} = require('playwright');
const assert = require('node:assert/strict');
const base = process.argv[2].replace(/\/$/, '');

async function walkthrough(browser, en, width) {
  const suffix = en ? '.en.html' : '.html';
  const other = en ? '.html' : '.en.html';
  const tag = (en ? 'en' : 'zh') + '-' + width;
  const ctx = await browser.newContext({
    ...(width < 600 ? devices['Pixel 7'] : {}),
    deviceScaleFactor:1, viewport:{width,height:width < 600 ? 844 : 900}, reducedMotion:'reduce'
  });
  const errors = [];
  if (width === 320) await ctx.addInitScript(() => localStorage.setItem('theme','dark'));
  const page = await ctx.newPage();
  page.on('pageerror', error => errors.push(error.message));
  const clearWidth = async () => assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth),tag+' overflow');
  const url = '/topics/index'+suffix;
  const hash = '#topic-transformer';
  const entry = page.locator(hash);
  const panel = entry.locator('.desk-peek');
  await page.goto(base+url);
  const buttons = page.locator('[data-desk-peek]');
  assert.equal(await buttons.count(),11);
  assert.equal(await page.locator('.desk-peek:not([hidden])').count(),0);
  await entry.getByRole('button').click();
  assert.equal(new URL(page.url()).hash,hash);
  assert.equal(await panel.locator('ol li a').count(),3);
  const trigger = await entry.getByRole('button').boundingBox();
  const primary = await entry.locator('.home-topic').boundingBox();
  assert.ok(trigger.y < primary.y + primary.height && trigger.x >= primary.x + primary.width - 1, 'preview stays beside the topic title');
  await clearWidth();
  const quick = panel.locator('ol a').first();
  const expected = await quick.evaluate(link=>link.href);
  await quick.click();
  assert.equal(page.url(),expected);
  await page.goBack();
  await panel.waitFor();
  assert.equal(await entry.getByRole('button').getAttribute('aria-expanded'),'true');
  await page.locator('.topbar .lang-btn').click();
  await page.waitForURL(base+'/topics/index'+other+hash);
  await panel.waitFor();
  await page.locator('.topbar .lang-btn').click();
  await page.waitForURL(base+url+hash);
  await panel.locator('.desk-practise').click();
  await page.waitForURL(base+'/learn/self-check'+suffix+'#practice-transformer');
  await page.locator('.desk-scoped-page').waitFor();
  assert.equal(await page.locator('#practice-scope').inputValue(),'transformer');
  await page.locator('.desk-back').click();
  await panel.waitFor();
  await page.goto(base+'/learn/self-check'+suffix+'#practice-note-0b4d171a9eb6f957');
  const h1 = page.locator('.article-head h1');
  await page.locator('.desk-scoped-page').waitFor();
  assert.ok(/MHA|[Aa]ttention|注意力/.test(await h1.textContent()));
  assert.ok(await page.locator('.practice-source').isVisible());
  const visible = page.locator('details.qa:visible');
  await visible.first().locator('summary').click();
  const next = visible.first().locator('.desk-next');
  await next.waitFor();
  await next.click();
  assert.ok(await visible.nth(1).locator('summary').evaluate(el=>el===document.activeElement));
  await clearWidth();
  const select = page.locator('#practice-scope');
  await page.locator('.desk-change').click();
  await select.waitFor();
  await page.keyboard.press('Escape');
  assert.ok(await page.locator('.desk-change').evaluate(el=>el===document.activeElement));
  await page.locator('.desk-change').click();
  await select.selectOption('inference');
  await page.waitForFunction(()=>location.hash==='#practice-inference' && document.querySelector('.desk-scoped:not(.desk-editing)'));
  await page.locator('.practice-options > summary').click();
  await page.locator('[data-qb-show=answered]').click();
  await page.locator('.qb-random').click();
  assert.equal(await page.locator('.is-picked:visible').getAttribute('data-practice-topic'),'inference');
  await page.goBack();
  assert.equal(await select.inputValue(),'note-0b4d171a9eb6f957');
  await page.goto(base+'/learn/self-check'+suffix+'#q-agents');
  assert.equal(await select.inputValue(),'');
  assert.ok(await page.locator('#q-agents').isVisible());
  assert.deepEqual(errors,[]);
  console.log(tag,'catalogue, preview, note, Back, languages, practice scope, next/focus, filters and old anchors OK');
  await ctx.close();
}

(async()=>{
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try {
    for (const width of [390,1360,320]) await Promise.all([false,true].map(en=>walkthrough(browser,en,width)));
    const page = await browser.newPage({javaScriptEnabled:false});
    await page.goto(base+'/topics/index.html');
    assert.equal(await page.locator('.home-topic:visible').count(),11);
    await page.goto(base+'/learn/self-check.en.html');
    assert.ok(await page.locator('.qa summary:visible').count()>100);
    console.log('No JS: catalogue and existing answers available');
  } finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
