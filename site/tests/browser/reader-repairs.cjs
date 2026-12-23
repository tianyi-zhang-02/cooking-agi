const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const base = process.argv[2];
const url = route => new URL(route, base).href;

async function check(browser, english, width) {
  const suffix = english ? '.html' : '.zh.html';
  const context = await browser.newContext({
    ...(width < 600 ? devices['Pixel 7'] : {}), deviceScaleFactor:1,
    viewport:{width,height:844}, reducedMotion:'reduce'
  });
  const page = await context.newPage();
  const errors = [];
  page.on('pageerror', error => errors.push(error.message));
  // old bookmarks: X.html was the Chinese address and X.en.html the English one. English owns X.html
  // now; an old English address stays English, and a reader who chose 中文 still lands on Chinese.
  async function bookmark(from, to, anchor) {
    const oldAddress = english ? from + '.en.html' : from + '.html';
    const bookmarkUrl = url(oldAddress + '#' + anchor);
    await page.goto('about:blank');
    await page.evaluate(href => {
      const link = document.createElement('a');
      link.href = href;
      link.textContent = 'Saved bookmark';
      document.body.append(link);
    }, bookmarkUrl);
    await page.getByRole('link', {name:'Saved bookmark'}).click();
    await page.waitForURL(url(to + (english ? '.html?lang=en' : '.zh.html') + '#' + anchor));
    const heading = page.locator('h2#' + anchor);
    assert.equal(await heading.count(), 1);
    const top = await heading.evaluate(node=>node.getBoundingClientRect().top);
    assert.ok(top >= 0 && top < 844, 'bookmark scrolls to the section');
  }
  try {
    if (!english) {   // this reader chose 中文 once, with the switch on the English home
      await page.goto(url('index.html'));
      await page.locator('.topbar [data-language-switch]').click();
      await page.waitForURL(address => address.pathname.endsWith('/index.zh.html'));
    }
    await bookmark('practice/model-labs/index','learn/ml-exercises/projects','projects');
    await bookmark('practice/model-labs/serving-bench','15-ai-infrastructure-and-distributed-systems/serving-bench','run');
    await bookmark('practice/model-labs/serving-bench','15-ai-infrastructure-and-distributed-systems/serving-bench','trace');
    const zip = await page.request.get(await page.locator('a[href$="model-labs.zip"]').first().evaluate(node=>node.href));
    assert.equal(zip.status(),200);
    assert.ok((await zip.body()).subarray(0,2).equals(Buffer.from('PK')));
    // an old English address keeps the view it named: its query comes along with ?lang=en, for either reader
    await page.goto(url('00-foundations/deep-dives/kv-cache-and-inference.en.html?view=lab&step=2&lang=zh'));
    await page.waitForURL(address => address.pathname.endsWith('/kv-cache-and-inference.html'));
    assert.equal(new URL(page.url()).search, '?lang=en&view=lab&step=2');
    assert.equal(await page.evaluate(()=>document.documentElement.lang),'en');
    await page.goto(url('learn/index' + suffix + '#subject-system-design'));
    assert.equal(await page.locator('#subject-system-design').count(),1);
    assert.equal(await page.locator('#subject-system-design').evaluate(node=>node.tagName),'SECTION');
    for(const name of ['00-foundations/core/multi-head-attention','00-foundations/transformer-lab','07-evaluation/text-metrics','00-foundations/pytorch/operations-and-shapes']){
      await page.goto(url(name+suffix));
      assert.ok(await page.evaluate(width=>document.documentElement.scrollWidth<=width+1,width),name+' fits '+width);
      if(name.endsWith('multi-head-attention')) assert.equal(await page.locator('#self-check').count(),1);
      if(name.endsWith('transformer-lab')){
        await page.locator('#tx-windows').scrollIntoViewIfNeeded();
        const control = page.locator('#tx-windows input[type="range"]').first();
        const before = await control.inputValue();
        await control.focus();
        await control.press(before===await control.getAttribute('max') ? 'ArrowLeft' : 'ArrowRight');
        assert.notEqual(await control.inputValue(),before);
        assert.ok(await page.evaluate(width=>document.documentElement.scrollWidth<=width+1,width));
      }
    }
    const header = page.locator('header.topbar');
    assert.notEqual(await header.evaluate(node=>getComputedStyle(node).backdropFilter),'none');
    assert.equal(await page.locator('.article-body').evaluate(node=>getComputedStyle(node).backdropFilter),'none');
    assert.deepEqual(await page.evaluate(()=>Array.from(document.querySelectorAll('body *')).filter(node=>
      !node.closest('.topbar') && getComputedStyle(node).backdropFilter !== 'none').map(node=>node.className)),[]);
    if(width<600){
      const controls = header.locator('.menu,.lang-btn,.search-toggle,.reader-hub-toggle');
      for (const node of await controls.all()) {
        const box = await node.boundingBox();
        assert.ok(box && box.width>=44 && box.height>=44,'44px hit target');
        assert.ok(box.x>=0 && box.x+box.width<=width+1);
      }
      await header.locator('.menu').tap();
      assert.equal(await header.locator('.menu').getAttribute('aria-expanded'),'true');
      await header.locator('.menu').tap();
      await header.locator('.reader-hub-toggle').tap();
      await page.locator('.reader-hub-close').click();
    }
    for (const [name,value] of [['prefers-reduced-transparency','reduce'],['prefers-contrast','more'],['forced-colors','active']]){
      const session = await context.newCDPSession(page);
      await session.send('Emulation.setEmulatedMedia',{features:[{name,value}]});
      assert.equal(await header.evaluate(node=>getComputedStyle(node).backdropFilter),'none');
      await session.detach();
    }
    assert.deepEqual(errors,[]);
    console.log(english?'en':'zh',width,'bookmarks, anchors, experiment, touch targets and glass fallback OK');
  } finally { await context.close(); }
}

(async()=>{
  const browser=await chromium.launch(process.env.CHROME_CHANNEL ? {channel:process.env.CHROME_CHANNEL} : {});
  try { for(const width of [320,390,1360]) await Promise.all([false,true].map(english=>check(browser,english,width))); }
  finally {await browser.close();}
})().catch(error=>{console.error(error);process.exitCode=1;});
