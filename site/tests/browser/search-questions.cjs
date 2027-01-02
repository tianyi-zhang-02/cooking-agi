// A reader's question that matches one the notes answer outright gets that answer (search.js askedAnswer); one that
// only shares loose words with a listed question doesn't. The rewordings below are not among the listed ones.
// Then the search box itself: the shortcut sits in the middle of its key cap, and the answer reaches the page.
// Usage: node site/tests/browser/search-questions.cjs http://127.0.0.1:8000/
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const {prepareIndex, askedAnswer} = require('../../static/search.js');
const at = file => new URL(file, process.argv[2]).href;

const same = {
  zh: [['为什么 mask 要填负无穷', 'multi-head-attention'], ['残差连接为什么有效', 'residual-connections'], ['RoPE 是什么', 'position-and-context'],
    ['L1 L2 正则化区别', 'generalization'], ['reverse KL 和 forward KL 怎么选', 'distillation'], ['PPO 里的 clip 有什么用', 'ppo-clipping'],
    ['KV cache 存的是什么', 'kv-cache-and-inference'], ['AWQ 和 GPTQ 有什么区别', 'weight-only-and-ptq'], ['MoE 省不省显存', 'moe/'], ['什么是困惑度', 'text-metrics']],
  en: [['what is the time complexity of self-attention', 'multi-head-attention'], ['why are masked positions set to negative infinity', 'multi-head-attention'],
    ['derivative of softmax cross-entropy', 'ml-math-interview'], ['why is LoRA memory efficient', 'lora-and-qlora'], ['explain reward hacking', 'verifiable-rewards'],
    ['why use a KV cache', 'kv-cache-and-inference'], ['when to use top-p vs top-k', 'decoding'], ['agent vs workflow', '10-agents/'], ['what does perplexity mean', 'text-metrics']],
};
const other = {
  zh: ['KV cache 可以省多少显存？', '毛衣怎么织？', '分数涨了，能归功于新注意力吗？', 'LoRA 的秩选多大？', '那 4 个请求呢？', 'KV cache 缓存了什么？毛衣怎么织？'],
  en: ['How much memory can GQA save?', 'How do I knit a sweater?', 'What rank should LoRA use?', 'Why might a KV cache hit still require a replay?',
    'What does the KV cache store? How do I knit a sweater?'],
};
(async () => {
  for (const language of ['zh', 'en']) {
    const items = prepareIndex(await (await fetch(at(`search-index.${language}.json`))).json());
    const listed = items.flatMap(note => note.asked.map(row => ({note, row})));
    assert.ok(listed.length >= 150, `${listed.length} questions`);
    for (const {row} of listed) for (const text of row.slice(0, 6)) assert.doesNotMatch(text, /`|\^\*|\$\$|  |^.{0,20}\bet al\.$/, row[0]);      // plain text: no code marks, no leftover TeX
    for (const {row} of listed.filter(({row}) => row[4])) {
      const answer = askedAnswer(items, row[0], language, null);
      assert.equal(answer.direct, row[0]);
      assert.equal(answer.lines[0].emphasis, row[2]);
      assert.equal(answer.next, row[4]);
      assert.equal(askedAnswer(items, row[4], language, answer).lines[0].text, row[5]);      // the follow-up it offers is answered too
    }
    for (const [query, note] of same[language]) assert.ok(askedAnswer(items, query, language, null)?.parts[0].note.u.includes(note), query);
    for (const query of other[language]) assert.equal(askedAnswer(items, query, language, null), null, query);
  }
  const browser = await chromium.launch(process.env.CHROME_CHANNEL ? {channel: process.env.CHROME_CHANNEL} : {});
  try {
    const page = await browser.newPage({viewport: {width: 1390, height: 900}, reducedMotion: 'reduce'});
    await page.goto(at('index.zh.html'));
    await page.locator('.front-query').waitFor();
    const off = await page.evaluate(() => {
      const key = document.querySelector('.topbar .search-toggle kbd'), text = document.createRange();
      text.selectNodeContents(key);
      const middle = box => box.top + box.height / 2;
      return Math.abs(middle(key.getBoundingClientRect()) - middle(text.getBoundingClientRect()));
    });
    assert.ok(off <= 1, `the shortcut is ${off}px off the middle of its key cap`);
    await page.keyboard.press('Control+k');
    await page.locator('.lookup input').fill('KV cache');
    await page.locator('.scope-link').waitFor();
    const edges = await page.evaluate(() => ['.suggest .glyph', '.scope-link .glyph'].map(name => document.querySelector('.study ' + name).getBoundingClientRect().left));
    assert.ok(Math.abs(edges[0] - edges[1]) <= 1, `the rows start at ${edges}`);
    await page.locator('.lookup input').fill('KV cache 缓存了什么');
    await page.locator('.lookup input').press('Enter');
    await page.locator('.study .story strong').first().waitFor();
    assert.match(await page.locator('.study .story').innerText(), /K 和 V/);
    const lines = await page.evaluate(() => ['.evidence>summary', '.continue-line'].map(name => {
      const text = document.createRange();
      text.selectNodeContents(document.querySelector('.study ' + name));
      const box = text.getBoundingClientRect();
      return box.top + box.height / 2;
    }));
    assert.ok(Math.abs(lines[0] - lines[1]) <= 1, `the source and follow-up lines sit at ${lines}`);
    await page.locator('.study .continue-line').click();
    await page.waitForFunction(() => /固定/.test(document.querySelector('.study .question')?.textContent || ''));
    assert.match(await page.locator('.study .story').innerText(), /没有/);
  } finally { await browser.close(); }
  console.log('search questions OK');
})().catch(error => { console.error(error); process.exitCode = 1; });
