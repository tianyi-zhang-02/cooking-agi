const assert = require('node:assert/strict');
const {chromium, devices} = require('playwright');
const search = require('../../static/search.js');
const base = process.argv[2];

async function withoutGuides(lang) {
  const response = await fetch(new URL('search-index.' + lang + '.json', base));
  assert.ok(response.ok);
  const index = search.prepareIndex((await response.json()).map(note => ({...note, connections:[]})));
  let previous;
  function ask(query) {
    previous = search.explain(index, query, lang, search.searchNotes(index, query, lang, false), previous);
    assert.ok(previous?.parts.length, query);
    return previous.parts.map(part => part.text).join(' ');
  }
  const english = lang === 'en';
  ask(english ? 'GQA vs MHA?' : 'GQA 和 MHA 有什么区别？');
  assert.match(ask(english ? 'How much KV cache can I save?' : '那 KV cache 可以省多少？'), /3\/4/);
  assert.match(ask(english ? 'Can you give an example?' : '能举个例子吗？'), /4 GiB.*1 GiB/s);
  assert.doesNotMatch(ask(english ? 'How does RoPE encode relative position?' : 'RoPE 为什么能表示相对位置？'), /GQA|GiB/);
  previous = undefined;
  ask(english ? 'BM25 vs vector search?' : 'BM25 和向量检索有什么区别？');
  assert.match(ask(english ? 'What about rank fusion?' : '怎么融合呢？'), /RRF|融合|rank fusion/i);
  ask(english ? 'Can reranking recover D?' : '那重排能把漏掉的文档找回来吗？');
  assert.match(ask(english ? 'How can I debug this?' : '怎么排查？'), /重排|rerank/i);
  assert.equal(previous.parts[0].anchor, 'failure-location');
  previous = undefined;
  const training = ask(english ?
    'Why does LoRA save memory, and is QLoRA necessarily faster at inference?' :
    'LoRA 为什么能省显存？换成 QLoRA 后，推理一定更快吗？');
  assert.match(training, /梯度|gradients/i);
  assert.match(training, /不一定更快|does not guarantee faster inference/i);
  ask(english ? 'Can I merge the weights before serving?' : '那部署前能合并权重吗？');
  assert.match(ask(english ? 'What should I check after merging?' : '合并后怎么验证？'), /logits/i);
  previous = undefined;
  ask(english ? 'What does gradient accumulation save? Is it identical to training with a large batch?' :
    '梯度累积能省什么？它和直接用大 batch 训练完全一样吗？');
  assert.match(ask(english ? 'What about BatchNorm?' : '那 BatchNorm 呢？'), /BatchNorm/);
  assert.match(ask(english ? 'Can you show me the numbers?' : '能给个数字例子吗？'), /0,2,10,12.*6.*1.*11/s);
}

async function check(browser, lang, width) {
  const mobile = width < 600;
  const english = lang === 'en';
  const suffix = english ? '.en.html' : '.html';
  const context = await browser.newContext({
    ...(mobile ? devices['Pixel 7'] : {}), deviceScaleFactor: 1,
    viewport: {width, height: mobile ? 844 : 900}, reducedMotion: width === 320 ? 'reduce' : 'no-preference'
  });
  try {
    if (width === 320) await context.addInitScript(() => localStorage.setItem('theme', 'dark'));
    const page = await context.newPage();
    page.setDefaultTimeout(5500);
    const errors = [], requests = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => {
      const target = new URL(route.request().url());
      if (target.pathname.endsWith('/static/search-desk.js')) return route.abort();
      if (process.env.SCREENSHOT_DIR && target.href.startsWith('https://cdn.jsdelivr.net/npm/katex@0.16.9/dist/')) return route.continue();
      if (target.origin !== new URL(base).origin) return route.abort();
      if (target.pathname.includes('search-index')) requests.push(target);
      return route.continue();
    });
    const capture = async name => {
      if (!process.env.SCREENSHOT_DIR) return;
      await page.evaluate(() => document.fonts.ready);
      if (mobile && ['sources', 'example'].includes(name)) await page.waitForTimeout(200);
      await page.screenshot({path: process.env.SCREENSHOT_DIR + '/' + name + '-' + lang + '-' + width + '.png', animations:'disabled'});
    };
    await page.goto(new URL(english ? 'index.html?lang=en' : 'index.zh.html', base).href);
    const dialog = page.locator('dialog.note-search');
    const input = dialog.locator('input');
    const refine = dialog.locator('.note-search-refine');
    const lead = dialog.locator('.note-search-lead').first();
    const open = async () => {
      if (mobile) await page.locator('.topbar [data-search-open]').tap();
      else await page.keyboard.press('Control+k');
      await input.waitFor();
    };
    await open();
    const thread = dialog.locator('.note-search-thread');
    const follow = thread.locator('textarea');
    const cite = thread.locator('.search-thread-source');
    const ask = async question => {
      await follow.fill(question);
      if (mobile) await thread.locator('form button').tap();
      else await follow.press('Enter');
      await thread.locator('.search-thread-head button').waitFor();
      assert.equal(await input.inputValue(), question);
    };
    const comparison = english ? 'What is the difference between CLIP and SigLIP loss?' : 'CLIP 和 SigLIP 的损失函数有什么区别？';
    await input.fill(comparison);
    await follow.waitFor();
    assert.equal(await dialog.locator('.search-thread-model').count(), 0);
    const paths = await cite.evaluateAll(nodes => nodes.map(link => link.pathname + link.hash));
    assert.equal(paths.length, 2);
    assert.ok(paths[0].includes('/clip' + suffix + '#'));
    assert.ok(paths[1].includes('/siglip' + suffix + '#'));
    assert.match(await thread.innerText(), /交叉熵|cross-entropy/i);
    assert.ok(await dialog.evaluate(node => node.scrollWidth <= node.clientWidth));
    await capture('across');
    const pins = thread.locator('.search-thread-pin');
    const selected = thread.locator('.search-thread-selection');
    assert.equal(await pins.count(), 2);
    const reader = dialog.locator('.search-reader');
    const previews = thread.locator('.search-thread-preview');
    const draft = english ? 'What about negative samples?' : '那负样本呢？';
    const stored = () => page.evaluate(() => JSON.stringify([localStorage, sessionStorage]));
    await follow.fill(draft);
    const before = await stored();
    if (mobile) await previews.first().tap();
    else await input.press('Shift+Enter');
    await reader.waitFor();
    assert.equal(await input.isVisible(), !mobile);
    assert.equal(await reader.locator('a').evaluate(link => link.pathname + link.hash), paths[0]);
    assert.match(await reader.locator('.search-reader-match').first().innerText(), /交叉熵|cross-entropy/);
    if (mobile) await reader.locator('.search-reader-next').tap();
    else await page.keyboard.press('ArrowRight');
    assert.equal(await reader.locator('a').evaluate(link => link.pathname + link.hash), paths[1]);
    assert.match(await reader.locator('.search-reader-title').innerText(), /SigLIP/);
    await capture('sources');
    await reader.locator('.search-reader-example').click();
    assert.match(await reader.locator('a').getAttribute('href'), /siglip(\.en)?\.html#two-pairs$/);
    assert.match(await reader.locator('.search-reader-match').innerText(), /0\.982.*0\.495.*0\.881/s);
    assert.ok(await reader.evaluate(node => [node, ...node.children].every(child => child.scrollWidth <= child.clientWidth)));
    await capture('example');
    if (mobile) await reader.locator('.search-reader-back').tap();
    else await page.keyboard.press('Escape');
    assert.ok(await reader.isHidden() && await dialog.isVisible());
    assert.equal(await follow.inputValue(), draft);
    assert.equal(await input.inputValue(), comparison);
    assert.equal(await stored(), before);
    assert.ok(await (mobile ? previews.first() : input).evaluate(node => node === document.activeElement));
    await previews.last().click();
    await reader.locator('.search-reader-example').click();
    await reader.locator('.search-reader-ask').click();
    assert.equal(await follow.inputValue(), draft);
    assert.match(await selected.innerText(), /两张图片|two pictures/i);
    await ask(draft);
    assert.equal(await cite.count(), 1);
    assert.match(await cite.first().getAttribute('href'), /\/siglip(\.en)?\.html#/);
    assert.match(await thread.locator('.search-thread-text').innerText(), /负例|负样本|negative/i);
    await thread.locator('.search-thread-head button').click();
    await follow.fill(draft);
    await previews.last().click();
    await reader.locator('.search-reader-ask').click();
    assert.equal(await follow.inputValue(), draft);
    assert.equal(await pins.last().getAttribute('aria-pressed'), 'true');
    await selected.click();
    await follow.fill('');
    await pins.last().click();
    assert.ok(await follow.evaluate(node => node === document.activeElement));
    assert.equal(await pins.last().getAttribute('aria-pressed'), 'true');
    await capture('focus');
    await selected.click();
    assert.ok(await selected.isHidden());
    await pins.last().click();
    await ask(english ? 'What about negative samples?' : '那负样本呢？');
    assert.equal(await cite.count(), 1);
    assert.match(await cite.first().getAttribute('href'), /\/siglip(\.en)?\.html#/);
    await thread.locator('.search-thread-head button').click();
    await pins.first().waitFor();
    await ask(english ? 'What about negative samples?' : '那负样本呢？');
    assert.match(await thread.innerText(), /负例|negative/i);
    assert.ok(await cite.evaluateAll(nodes => nodes.length > 0 && nodes.every(node =>
      node.pathname.includes('/03-multimodal-learning/') && node.hash && node.target === '_blank')));
    await capture('negatives');
    const destination = await cite.first().getAttribute('href');
    const newTab = context.waitForEvent('page');
    await cite.first().click();
    const chapter = await newTab;
    await chapter.waitForURL(new URL(destination, page.url()).href);
    await chapter.waitForFunction(() => !!document.getElementById(decodeURIComponent(location.hash.slice(1))));
    await chapter.close();
    await ask(english ? 'Can you give a numerical example?' : '能举个例子吗？');
    const passages = thread.locator('.search-thread-text');
    assert.match(await passages.innerText(), /0\.982.*0\.495.*0\.881/s);
    assert.match(await cite.first().getAttribute('href'), /#two-pairs$/);
    await capture('same-example');
    for (let step = 0; step < 2; step++) await thread.locator('.search-thread-head button').click();
    assert.equal(await input.inputValue(), comparison);
    assert.deepEqual(await cite.evaluateAll(nodes => nodes.map(link => link.pathname + link.hash)), paths);
    if (width === 1360) {
      await page.evaluate(() => {
        window.sends = [];
        window.SITE.noteAnswer = {name:'Test adapter', generate: async payload => {
          window.sends.push(payload);
          return {paragraphs:[{text:'<strong>check</strong>', citations:[1, 2]}]};
        }};
      });
      await input.fill(comparison + ' ');
      const model = thread.locator('.search-thread-model');
      await model.locator('button').click();
      assert.match(await model.innerText(), /Test adapter/);
      await model.locator('button').last().click();
      assert.equal(await page.evaluate(() => window.sends.length), 0);
      await model.locator('button').click();
      await model.locator('button').first().click();
      await model.locator('a').first().waitFor();
      assert.equal(await model.locator('strong').count(), 0);
      assert.equal(await page.evaluate(() => window.sends.length), 1);
      assert.deepEqual(await model.locator('a').evaluateAll(nodes => nodes.map(link => link.pathname + link.hash)), paths);
      await page.evaluate(() => { delete window.SITE.noteAnswer; });
    }
    const review = english ? 'Why is the attention score divided by $\\sqrt{d_k}$?' :
      '为什么 attention score 要除以 $\\sqrt{d_k}$？';
    await input.fill(review);
    const questionLink = thread.locator('a[href*="/transformer."]').last();
    await questionLink.waitFor();
    assert.match(await passages.innerText(), /原题见|Original question/);
    assert.match(await passages.innerText(), /方差|softmax|variance/i);
    const reviewTab = context.waitForEvent('page');
    await questionLink.click();
    const reviewNote = await reviewTab;
    await reviewNote.waitForFunction(() => document.querySelector(':target')?.textContent.match(/自检|self-check/i));
    await reviewNote.close();
    await input.fill(english ? 'GQA vs MHA?' : 'GQA 和 MHA 有什么区别？');
    await thread.locator('a[href$="#compare-heads"]').waitFor();
    await ask(english ? 'How much KV cache can I save?' : '那 KV cache 可以省多少？');
    assert.match(await passages.innerText(), /3\/4/);
    await ask(english ? 'Can you give an example?' : '能举个例子吗？');
    assert.match(await passages.innerText(), /4 GiB.*1 GiB/s);
    assert.equal(await cite.count(), 1);
    await capture('cache-example');
    await ask(english ? 'How does RoPE encode relative position?' : 'RoPE 为什么能表示相对位置？');
    assert.match(await passages.innerText(), /角度|angles/);
    assert.doesNotMatch(await passages.innerText(), /GiB|GQA/);
    await input.fill(english ? 'Why can a RAG system give wrong answers despite high recall? How do I tell whether reranking or generation failed?' :
      'RAG 里召回率已经很高，为什么答案还是错的？怎么判断是重排还是生成出了问题？');
    await follow.waitFor();
    // both halves come from §4 (correct retrieval is not correct generation), not §3's metrics or the intro
    const cited = await cite.evaluateAll(nodes => nodes.map(link => link.getAttribute('href')));
    assert.equal(cited.length, 1, cited.join(' '));
    assert.match(cited[0], /rag-evidence(\.en)?\.html#4(-|$)/);
    assert.match(await passages.innerText(), /很高，答案[^。]*错|high recall[^.]*wrong/);
    assert.match(await passages.innerText(), /问题出在生成|problem is in generation/);
    assert.ok(await dialog.evaluate(node => node.scrollWidth <= node.clientWidth));
    await capture('two-questions');
    await ask(english ? 'Can a reranker rescue a document that never made the shortlist?' : '如果正确文档根本没进候选，重排有用吗？');
    assert.match(await cite.first().getAttribute('href'), /hybrid-and-reranking(\.en)?\.html#4(-|$)/);
    assert.match(await passages.innerText(), /收到的候选[^。]*找不回|candidates it receives[^.]*cannot recover/);
    await ask(english ? 'How would I debug that?' : '那怎么排查？');
    assert.match(await cite.first().getAttribute('href'), /#failure-location$/);
    await input.fill(english ? 'Why does a KV cache speed up generation? How many requests will my Zorplex9000 handle tomorrow?' :
      'KV cache 为什么能加速生成？我的 Zorplex9000 明天能跑多少请求？');
    await thread.locator('.search-thread-gap').waitFor();
    assert.match(await thread.locator('.search-thread-gap').innerText(), /Zorplex9000/);
    assert.ok(await cite.count());
    const retrieval = english ? 'BM25 vs vector search?' : 'BM25 和向量检索有什么区别？';
    await input.fill(retrieval);
    await follow.waitFor();
    assert.equal(await cite.count(), 2);
    assert.match(await cite.first().getAttribute('href'), /tfidf-and-bm25.*#mask-keywords$/);
    assert.match(await cite.last().getAttribute('href'), /dual-encoder.*#mask-vectors$/);
    await previews.first().click();
    assert.match(await reader.locator('.search-reader-body').innerText(), /3\.283/);
    assert.equal(await reader.locator('.search-reader-match').count(), 0);
    await reader.locator('.search-reader-next').click();
    assert.match(await reader.locator('.search-reader-body').innerText(), /0\.6/);
    await page.keyboard.press('Escape');
    assert.ok(await dialog.evaluate(node => node.scrollWidth <= node.clientWidth));
    await capture('retrieval');
    await thread.locator('.search-thread-next').click();
    await thread.locator('a[href$="#rank-fusion"]').waitFor();
    assert.equal(await cite.count(), 1);
    assert.match(await passages.innerText(), /0\.174/);
    await ask(english ? 'Can reranking recover D?' : '那重排能把 D 找回来吗？');
    await thread.locator('a[href$="#mask-shortlist"]').waitFor();
    assert.match(await dialog.locator('.note-search-result').first().getAttribute('href'), /hybrid-and-reranking/);
    await thread.locator('.search-thread-actions:has(a[href$="#mask-shortlist"]) .search-thread-preview').click();
    assert.match(await reader.locator('a').getAttribute('href'), /#mask-shortlist$/);
    assert.match(await reader.locator('.search-reader-body').innerText(), /A\s*→\s*B\s*→\s*C/);
    await reader.locator('.search-reader-back').click();
    await capture('rerank');
    const tab = context.waitForEvent('page');
    await cite.last().click();
    const original = await tab;
    await original.waitForURL(url => url.pathname.endsWith('hybrid-and-reranking' + suffix) && url.hash === '#mask-shortlist');
    await original.locator('#mask-shortlist').waitFor({state:'attached'});
    await original.close();
    assert.ok(await follow.isVisible());
    await ask(english ? 'How can I debug this?' : '怎么排查？');
    await thread.locator('a[href$="#failure-location"]').waitFor();
    assert.match(await thread.innerText(), /55/);
    assert.equal(await dialog.locator('.note-search-result').count(), 1);
    await capture('trace');
    await ask('xyzzy-unmatched-938411?');
    assert.equal(await cite.count(), 0);
    await thread.locator('.search-thread-head button').click();
    await thread.locator('a[href$="#failure-location"]').waitFor();
    await input.fill('BM25');
    await thread.waitFor({state:'hidden'});
    const query = english ? 'How do PPO and GRPO differ?' : 'PPO 和 GRPO 有什么区别？';
    await input.fill(query);
    await lead.waitFor();
    assert.ok((await lead.getAttribute('href')).endsWith('after-ppo' + suffix));
    assert.match(await lead.innerText(), /17×24/);
    const steps = dialog.locator('.note-search-step');
    assert.equal(await steps.count(), 3);
    const anchors = await steps.evaluateAll(nodes => nodes.map(node => node.hash));
    assert.match(anchors[0], /ppo/);
    assert.match(anchors[1], /grpo/);
    assert.match(anchors[2], /^#practice-note-/);
    assert.equal(await dialog.locator('.note-search-close kbd').isVisible(), !mobile);
    assert.ok(await dialog.evaluate(node => node.scrollWidth <= node.clientWidth));
    await capture('compare');
    await ask(english ? 'What if all rewards are the same?' : '那如果奖励都一样呢？');
    assert.match(await passages.innerText(), /优势值.*0|no group-relative reward gradient|advantage.*zero/i);
    assert.doesNotMatch(await passages.innerText(), /\[1,-1,1,-1\]/);
    await ask(english ? 'Can you give an example?' : '能举个例子吗？');
    assert.match(await passages.innerText(), /\[0,\s*0,\s*0,\s*0\]/);
    for (let step = 0; step < 2; step++) await thread.locator('.search-thread-head button').click();
    assert.equal(await input.inputValue(), query);
    await ask(english ? 'What if all four are correct?' : '那如果都答对了呢？');
    await thread.locator('a[href$="#group-signal"]').waitFor();
    await thread.locator('.search-thread-head button').click();
    await lead.waitFor();
    await refine.click();
    await input.fill(english ? 'baseline' : '基线');
    await dialog.locator('a[href*="#"]').first().waitFor();
    assert.ok(await dialog.locator('.note-search-result').evaluateAll(links =>
      links.length > 0 && links.every(link => link.hash && link.pathname.includes('after-ppo'))));
    await capture('within');
    await refine.click();
    await lead.waitFor();
    assert.equal(await input.inputValue(), query);
    assert.equal(requests.length, 1);
    assert.deepEqual([...requests[0].searchParams.keys()], ['v']);
    if (mobile) await steps.nth(1).tap();
    else {
      await input.press('ArrowDown');
      await input.press('ArrowDown');
      await input.press('Enter');
    }
    await page.waitForURL(url => url.hash === anchors[1]);
    const landed = async () => page.waitForFunction(() => {
      const bounds = document.querySelector(':is(h2, h3):target')?.getBoundingClientRect();
      const bar = document.querySelector('.topbar')?.getBoundingClientRect();
      return bounds && bar && bounds.top >= Math.max(0, bar.bottom - 5) && bounds.top < innerHeight / 2;
    });
    await landed();
    if (process.env.SCREENSHOT_DIR) await page.locator('.prose .katex-display').first().waitFor({state:'attached'});
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    if (!english) {
      assert.ok(await page.locator('.prose .term-en').count() > 0);
      assert.match(await page.locator('.prose').innerText(), /奖励模型（reward model）/);
    }
    await capture('reading');
    await open();
    await input.fill(query);
    await steps.last().click();
    await page.waitForURL(url => url.pathname.endsWith('self-check' + suffix) && url.hash === anchors[2]);
    await page.locator('.desk-scoped-page').waitFor();
    await open();
    await input.fill(english ? 'How much memory does KV cache use?' : 'KV 缓存怎么算显存？');
    await lead.waitFor();
    assert.match(await lead.getAttribute('href'), /kv-cache-and-inference(?:\.en)?\.html#(?:_3|calculate-the-memory-yourself)$/);
    await capture('memory');
    await lead.click();
    await page.waitForURL(url => url.pathname.endsWith('kv-cache-and-inference' + suffix));
    await landed();
    assert.deepEqual(errors, []);
    console.log(lang, width, 'source previews, examples, pinned follow-ups, section links, self-check and KV sizing OK');
  } finally { await context.close(); }
}

(async () => {
  for (const lang of ['zh', 'en']) await withoutGuides(lang);
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    for (const width of [390,1360,320]) {
      for (const lang of ['zh', 'en']) await check(browser, lang, width);
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
