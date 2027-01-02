const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/search.js'), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
const notes = [
  {u: 'core/lora.html', t: 'LoRA and QLoRA', s: 'Post-training', l: 'en',
    h: [['', '', 'LoRA adapts weights; exploration is not a matching word. <script>alert(1)</script>', '']]},
  {u: 'core/lora.zh.html', t: 'LoRA 与 QLoRA', s: '后训练', l: 'zh',
    h: [['', '', 'LoRA 使用低秩适配。', '']]},
  {u: 'core/clip.html', t: '<CLIP> image models', s: 'Multimodal <img src=x>', l: 'en',
    h: [['', '', 'Image and text encoders.', ''], ['zero-shot', 'Zero-shot evaluation', 'Evaluate unseen classes with prompts.', '']]},
  {u: 'core/regex.html', t: 'a+b [literal] expressions', s: 'Engineering', l: 'en',
    h: [['', '', 'a+b [literal] is plain text, not executable markup.', '']]}
];

function mount(language = 'en') {
  let document;
  function element(tag = 'div', dataset = {}) {
    return {
      tag, dataset, children: [], listeners: {}, attributes: {}, hidden: false,
      textContent: '', value: '', isConnected: true, open: false,
      append(...children) { this.children.push(...children); },
      replaceChildren(...children) { this.children = children; this.textContent = ''; },
      addEventListener(name, callback) { this.listeners[name] = callback; },
      setAttribute(name, value) { this.attributes[name] = value; },
      getAttribute(name) { return this.attributes[name]; },
      removeAttribute(name) { delete this.attributes[name]; },
      classList: {toggle() {}, add() {}, remove() {}, contains() { return false; }},
      scrollIntoView() {},
      querySelector(selector) { return this.querySelectorAll(selector)[0] || null; },
      focus() { document.activeElement = this; },
      select() {},
      closest(selector) {
        if (selector === '[hidden]') return this.hidden ? this : null;
        return ['input', 'textarea', 'select'].includes(this.tag) ? this : null;
      },
      querySelectorAll(selector) {
        return this.children.flatMap(child => [child, ...child.querySelectorAll('*')])
          .filter(child => selector === '*' || child.tag === selector || child.className === selector.slice(1) ||
            (selector === '[role=option]' && child.attributes.role === 'option'));
      },
      click() { return this.listeners.click?.({target: this}); },
      showModal() { this.open = true; },
      close() { this.open = false; this.listeners.close?.(); },
      getBoundingClientRect() { return {left: 10, right: 500, top: 10, bottom: 500}; }
    };
  }
  const dialog = element('dialog'), input = element('input'), results = element('ol');
  const empty = element(), status = element(), close = element('button'), body = element(), more = element('button');
  const refine = element('button'), languages = element();
  const opener = element('button');
  const scopes = ['current', 'all'].map(searchScope => element('button', {searchScope}));
  dialog.querySelector = selector => ({input, ol: results, '.note-search-empty': empty, '.note-search-more': more,
    '[role=status]': status, '.note-search-close': close, '.note-search-body': body,
    '.note-search-refine': refine, '.note-search-scopes': languages}[selector]);
  dialog.querySelectorAll = selector => selector === '[data-search-scope]' ? scopes :
    [close, input, ...scopes, ...results.querySelectorAll('a'), ...empty.querySelectorAll('button')];
  document = element('document');
  document.dispatchEvent = event => document.listeners[event.type]?.(event);
  document.querySelector = selector => selector === '.note-search' ? dialog : null;
  document.querySelectorAll = selector => selector === '[data-search-open]' ? [opener] : [];
  document.createElement = element;
  document.createTextNode = text => Object.assign(element('text'), {textContent: text});
  document.documentElement = {classList: {add() {}, remove() {}}};
  const requests = [], timers = new Map();
  let timerId = 0;
  vm.runInNewContext(source, {document, Event, window: {SITE: {lang: language, prefix: '../', search: {zh: 'z1', en: 'e1'}}},
    fetch: url => new Promise((resolve, reject) => requests.push({url, resolve, reject})),
    setTimeout: callback => { timers.set(++timerId, callback); return timerId; },
    clearTimeout: identity => timers.delete(identity)});
  function flush() {
    for (const [identity, callback] of [...timers]) { timers.delete(identity); callback(); }
  }
  function type(value, immediate = true) {
    input.value = value;
    input.listeners.input();
    if (immediate) flush();
  }
  function answer(request, items = notes) {
    const targetLanguage = request.url.match(/search-index\.(zh|en)\.json/)[1];
    request.resolve({ok: true, json: async () => items.filter(item => item.l === targetLanguage)});
  }
  return {dialog, input, results, empty, status, close, more, opener, scopes, requests, document, type, answer, flush, refine, languages};
}

function textOf(node) {
  return node.textContent + node.children.map(textOf).join('');
}

function childWithClass(node, name) {
  return node.querySelectorAll('.' + name)[0];
}

async function search(query, language = 'en', items = notes) {
  const page = mount(language);
  page.opener.click();
  page.type(query);
  page.answer(page.requests[0], items);
  await tick();
  return page;
}

test('results show where the note sits on the map, no file path, and escaped snippets', async () => {
  const page = await search('lora');
  const result = page.results.querySelectorAll('a')[0];
  assert.equal(page.status.textContent, '1 note');
  assert.equal(result.href, '../core/lora.html');
  assert.equal(result.lang, 'en');
  assert.equal(textOf(childWithClass(result, 'note-search-category')), 'Post-training');
  assert.equal(textOf(childWithClass(result, 'note-search-title')), 'LoRA and QLoRA');
  assert.equal(childWithClass(result, 'note-search-path'), undefined);
  assert.equal(childWithClass(result, 'note-search-language'), undefined);   // same language as the page: no tag
  assert.match(textOf(childWithClass(result, 'note-search-excerpt')), /<script>alert\(1\)<\/script>/);
  assert.equal(result.querySelectorAll('script').length, 0);
  assert.deepEqual(result.querySelectorAll('mark').map(textOf), ['LoRA', 'LoRA']);
});

test('a note found as a whole shows its own one line; a section match shows its text', async () => {
  const withLine = [{...notes[0], d: 'Train a small low-rank update instead of every weight'}, notes[2]];
  const whole = await search('LoRA', 'en', withLine);
  assert.equal(textOf(childWithClass(whole.results.querySelectorAll('a')[0], 'note-search-excerpt')),
    'Train a small low-rank update instead of every weight');
  const section = await search('zero-shot', 'en', [{...notes[2], d: 'A line about the whole note'}]);
  assert.match(textOf(childWithClass(section.results.querySelectorAll('a')[0], 'note-search-excerpt')), /unseen classes/);
});

test('section matches keep their anchor and language when opened with Enter', async () => {
  const page = await search('zero-shot');
  const result = page.results.querySelectorAll('a')[0];
  assert.equal(result.href, '../core/clip.html#zero-shot');
  assert.equal(textOf(childWithClass(result, 'note-search-section')), 'Zero-shot evaluation');
  assert.equal(textOf(childWithClass(result, 'note-search-category')), 'Multimodal <img src=x>');
  assert.equal(result.querySelectorAll('img').length, 0);
  page.dialog.listeners.keydown({key: 'Enter', preventDefault() {}});
  assert.equal(page.dialog.open, false);
  assert.equal(page.document.activeElement, page.opener);
});

test('query highlighting treats regex syntax and HTML as literal text', async () => {
  for (const query of ['a+b', '[literal]', '<CLIP>']) {
    const page = await search(query);
    const result = page.results.querySelectorAll('a')[0];
    assert.ok(result, query);
    assert.ok(result.querySelectorAll('mark').some(mark => textOf(mark) === query), query);
    assert.equal(result.querySelectorAll('img').length, 0);
  }
});

test('language scopes load on demand, preserve query and update pressed state', async () => {
  const page = await search('LoRA');
  page.scopes[1].focus();
  page.scopes[1].click();
  assert.equal(page.requests.length, 2);
  assert.equal(page.requests[1].url, '../search-index.zh.json?v=z1');
  page.answer(page.requests[1]);
  await tick();
  assert.equal(page.status.textContent, '2 notes');
  assert.equal(page.input.value, 'LoRA');
  assert.equal(page.scopes[1].attributes['aria-pressed'], 'true');
  assert.equal(page.document.activeElement, page.scopes[1]);
  assert.deepEqual(page.results.querySelectorAll('a').map(result => result.lang), ['en', 'zh']);
  assert.deepEqual(page.results.querySelectorAll('.note-search-language').map(textOf), ['ZH']);   // only the other language is tagged
  page.scopes[0].click();
  await tick();
  assert.equal(page.status.textContent, '1 note');
  assert.equal(page.scopes[1].attributes['aria-pressed'], 'false');
  assert.equal(page.requests.length, 2);
});

test('Chinese results keep localized copy and the existing note URL', async () => {
  const page = await search('LoRA', 'zh');
  const result = page.results.querySelectorAll('a')[0];
  assert.equal(page.status.textContent, '1 篇笔记');
  assert.equal(result.href, '../core/lora.zh.html');
  assert.equal(textOf(childWithClass(result, 'note-search-category')), '后训练');
  assert.equal(childWithClass(result, 'note-search-language'), undefined);   // the 中文笔记 scope already says it
});

test('editing a query clears stale counts and stale keyboard targets immediately', async () => {
  const page = await search('LoRA');
  page.type('unmatched', false);
  assert.equal(page.status.textContent, '');
  assert.equal(page.results.hidden, true);
  assert.equal(page.results.querySelectorAll('a').length, 0);
  page.flush();
  await tick();
  assert.equal(page.status.textContent, '0 notes');
  assert.match(textOf(page.empty), /No matching notes/);
  page.type('');
  await tick();
  assert.match(textOf(page.empty), /Start with a word/);      // nothing read yet in this browser
});

test('IME composition blocks navigation and shortcuts, and closing resets composition', async () => {
  const page = await search('LoRA');
  page.input.listeners.compositionstart();
  const block = () => assert.fail('A composing key should not be intercepted');
  page.dialog.listeners.keydown({key: 'Enter', preventDefault: block});
  page.document.listeners.keydown({key: 'k', ctrlKey: true, target: page.input, preventDefault: block});
  assert.equal(page.dialog.open, true);
  page.close.click();
  page.opener.click();
  page.type('zero-shot');
  await tick();
  assert.equal(page.results.querySelectorAll('a')[0].href, '../core/clip.html#zero-shot');
});

test('the arrows move the highlighted result and wrap, while the cursor stays in the field', async () => {
  const two = [notes[0], {...notes[0], u: 'core/lora-2.html', t: 'LoRA ranks'}];
  const page = await search('LoRA', 'en', two);
  const id = () => page.input.attributes['aria-activedescendant'];
  const [first, second] = page.results.querySelectorAll('[role=option]').map(row => row.id);
  assert.equal(id(), first);                                  // the first result is ready for Enter
  page.dialog.listeners.keydown({key: 'ArrowDown', preventDefault() {}});
  assert.equal(id(), second);
  page.dialog.listeners.keydown({key: 'ArrowDown', preventDefault() {}});
  assert.equal(id(), first);
  page.dialog.listeners.keydown({key: 'ArrowUp', preventDefault() {}});
  assert.equal(id(), second);
  assert.equal(page.document.activeElement, page.input);
  assert.equal(page.input.attributes['aria-expanded'], 'true');
});

test('Tab and Shift+Tab stay inside the modal at either boundary', async () => {
  const page = await search('LoRA');
  let prevented = 0;
  const last = page.scopes[1];                                // result rows are reached with the arrows, not Tab
  last.focus();
  page.dialog.listeners.keydown({key: 'Tab', preventDefault() { prevented++; }});
  assert.equal(page.document.activeElement, page.close);
  page.dialog.listeners.keydown({key: 'Tab', shiftKey: true, preventDefault() { prevented++; }});
  assert.equal(page.document.activeElement, last);
  assert.equal(prevented, 2);
});

test('Escape closes the search field without first clearing the query', async () => {
  const page = await search('LoRA');
  let prevented = false;
  page.dialog.listeners.keydown({key: 'Escape', preventDefault() { prevented = true; }});
  assert.equal(prevented, true);
  assert.equal(page.dialog.open, false);
  assert.equal(page.input.value, 'LoRA');
  assert.equal(page.document.activeElement, page.opener);
});

test('broad searches start with six results and can reach the last match without duplicates', async () => {
  const many = Array.from({length: 25}, (_, position) => ({...notes[0], u: `core/lora-${position}.html`}));
  const page = await search('LoRA', 'en', many);
  assert.equal(page.status.textContent, '25 notes · Showing 6');
  assert.equal(page.results.querySelectorAll('a').length, 6);
  page.more.onclick();
  assert.equal(page.input.getAttribute('aria-activedescendant'), 'note-search-option-6');
  assert.equal(page.status.textContent, '25 notes · Showing 12');
  for (let batch = 0; batch < 3; batch++) page.more.onclick();
  assert.equal(page.more.hidden, true);
  assert.equal(page.status.textContent, '25 notes');
  assert.equal(new Set(page.results.querySelectorAll('a').map(result => result.href)).size, 25);
  page.type('zzunknown');
  await tick();
  assert.equal(page.more.hidden, true);
});

// ranking: the title decides, spacing does not matter, a deep dive follows the core notes, ties keep reading order
const {prepareIndex, rankNotes, searchNotes, explain, excerpt, typedAnswer, sourceExcerpt, exampleExcerpt, modelRequest, checkedParagraphs} = require('../static/search.js');
const ranked = (items, query) => rankNotes(prepareIndex(items), query, 'en', false).map(hit => hit.u);
const note = (u, t, body, extra = {}) => ({u, t, s: 'Topic', l: 'en', h: [['', '', body, '']], ...extra});

const feedback = {
  u: 'core/feedback.zh.html', t: 'PPO、GRPO 与 DPO', s: '后训练', l: 'zh', p: 'note-abc123',
  d: '同一道题，四份回答。',
  h: [['intro', '引言', 'PPO 和 GRPO 都能用这组分数。', ''],
      ['ppo', 'PPO 跟谁比？', '先估计回报。', ''],
      ['grpo', 'GRPO 怎样比较？', '同题采样，算出组内均值。', '']]
};

test('a question matching a heading opens it before related single-word topics', () => {
  const question = 'Does a score of zero hide the next token?';
  const index = prepareIndex([
    note('scores.html', 'Score', 'A token can get a score of zero.'),
    note('learn/self-check.html', 'Self-check', '', {h: [['practice-note-abc123', question, '', '']]})
  ]);
  for (const query of [question, question.slice(0, -1)]) {
    const result = searchNotes(index, query, 'en', false);
    assert.equal(result.hits[0].anchor, 'practice-note-abc123');
    assert.equal(result.partial, false);
  }
  assert.deepEqual(searchNotes(index, 'score', 'en', false).hits.map(hit => hit.u), ['scores.html']);
});

test('a comparison links to the two real sections and the exact self-check scope', async () => {
  const page = await search('PPO 和 GRPO 有什么区别？', 'zh', [feedback]);
  assert.deepEqual(page.results.querySelectorAll('a').map(link => link.href), [
    '../core/feedback.zh.html', '../core/feedback.zh.html#ppo', '../core/feedback.zh.html#grpo',
    '../learn/self-check.zh.html#practice-note-abc123'
  ]);
  assert.match(textOf(page.results), /同一道题，四份回答/);
  assert.equal(page.requests.length, 1);
  assert.equal(page.requests[0].url, '../search-index.zh.json?v=z1');
});

test('narrowing a question to one note keeps the original query only in the dialog', async () => {
  const query = 'PPO vs. GRPO';
  const page = await search(query, 'zh', [feedback]);
  page.refine.onclick();
  await tick();
  assert.equal(page.languages.hidden, true);
  assert.equal(page.input.value, '');
  assert.equal(page.results.querySelectorAll('a').length, 3);
  page.type('均值怎么算？');
  await tick();
  assert.deepEqual(page.results.querySelectorAll('a').map(link => link.href), ['../core/feedback.zh.html#grpo']);
  page.type('missing');
  await tick();
  assert.match(textOf(page.empty), /这篇里没找到/);
  page.refine.onclick();
  await tick();
  assert.equal(page.input.value, query);
  assert.equal(page.languages.hidden, false);
  assert.equal(page.requests.length, 1);
  assert.equal(page.results.querySelectorAll('a').length, 4);
});

test('questions target the subject, a requested calculation, or a worked example', () => {
  const index = prepareIndex([
    note('ocr.html', 'OCR', 'How does this work? KV cache is one example.'),
    note('cache.html', 'KV cache', '', {p: 'inference', h: [
      ['trace', 'Start with three input tokens', 'A, B and C', ''],
      ['sizes', 'Calculate the memory yourself', 'The cache grows with length.', '']
    ]})
  ]);
  const result = searchNotes(index, 'How does KV cache work?', 'en', false);
  assert.equal(result.hits[0].u, 'cache.html');
  assert.equal(result.hits[0].anchor, '');
  assert.equal(result.steps[0].anchor, 'trace');
  assert.equal(result.steps[1].anchor, 'practice-inference');
  assert.equal(searchNotes(index, 'How much memory does KV cache use?', 'en', false).hits[0].anchor, 'sizes');
  assert.equal(searchNotes(index, 'KV cache example', 'en', false).hits[0].anchor, 'trace');
  assert.equal(searchNotes(index, 'kv cache', 'en', false).guide, '');
});

test('an explicit practice request selects the real quiz, not the article', async () => {
  const page = await search('考考我 PPO', 'zh', [feedback]);
  assert.equal(page.input.getAttribute('aria-activedescendant'), 'note-search-option-1');
  assert.equal(page.results.querySelectorAll('a')[1].href, '../learn/self-check.zh.html#practice-note-abc123');
});

test('missing evidence never produces a comparison or a fabricated quiz link', () => {
  const index = prepareIndex([note('a.html', 'Attention', 'One', {p: '../../x'}), note('b.html', 'PPO', 'Two')]);
  const separate = searchNotes(index, 'Compare PPO and Attention', 'en', false);
  assert.equal(separate.guide, 'separate');
  assert.equal(separate.hits.length, 2);
  assert.equal(searchNotes(index, 'PPO vs missing', 'en', false).partial, true);
  assert.equal(searchNotes(index, 'Quiz me on attention', 'en', false).steps.length, 0);
  assert.equal(searchNotes(index, 'What is zzzzz?', 'en', false).hits.length, 0);
});

test('a query written with a space finds the title written without one', () => {
  const items = [note('a.html', 'DeepSeek-V4: compressed history', 'flash attention and paged attention compared, attention again'),
                 note('b.html', 'FlashAttention and PagedAttention', 'tiles the softmax')];
  assert.deepEqual(ranked(items, 'flash attention'), ['b.html', 'a.html']);
  assert.deepEqual(ranked([note('c.html', 'KV cache: what it saves', 'keys and values')], 'kvcache'), ['c.html']);
});

test('a Latin query does not match inside a longer word of a title', () => {
  const items = [note('x.html', 'Exploration and uncertainty', 'bandits'), note('l.html', 'LoRA and QLoRA', 'adapters')];
  assert.deepEqual(ranked(items, 'lora'), ['l.html']);
  const infra = note('systems.html', 'ML and LLM systems', 'data collection');
  const latent = note('latent.html', 'MLA and sparse attention', 'cache layout', {x: 1});
  assert.deepEqual(ranked([infra, latent], 'MLA'), ['latent.html']);
});

test('a deep dive comes after core notes that match as well, but before notes that only mention it', () => {
  const items = [note('deep.html', 'Attention residuals', 'attention across depth', {x: 1, o: 5}),
                 note('core.html', 'Multi-head attention', 'attention weights', {o: 3}),
                 note('muon.html', 'Muon: updating a matrix', 'orthogonal updates', {x: 1, o: 9}),
                 note('adam.html', 'From SGD to AdamW', 'compare with Muon later', {o: 8})];
  assert.deepEqual(ranked(items, 'attention'), ['core.html', 'deep.html']);
  assert.deepEqual(ranked(items, 'muon'), ['muon.html', 'adam.html']);
});

test('notes that tie keep their reading order', () => {
  const items = [note('review.html', 'Quantization: review', 'quantization in review', {o: 9}),
                 note('overview.html', 'Quantization: what fewer bits buy', 'quantization', {o: 4})];
  assert.deepEqual(ranked(items, 'quantization'), ['overview.html', 'review.html']);
});

test('a follow-up uses the previous sources, not the first global keyword hit', () => {
  const fact = (id, terms, context, next) => ({id, terms, context, next, anchor: id, text: id, label: id, prompt: id});
  const items = prepareIndex([
    note('other.html', 'Memory', 'Generic memory'),
    note('cache.html', 'KV cache', 'Cached values', {connections: [
      fact('cache_keys', ['kv cache'], [], ['cache_steps', 'cache_size']),
      fact('cache_size', [], ['memory'], ['cache_steps'])
    ]}),
    note('decode.html', 'Decode', 'One step', {connections: [
      fact('cache_steps', ['decode'], [], ['cache_keys', 'cache_size'])
    ]})
  ]);
  const ask = (query, previous) => explain(items, query, 'en', searchNotes(items, query, 'en', false), previous);
  const initial = ask('How does KV cache work?');
  assert.deepEqual(initial.parts.map(part => part.note.u), ['cache.html', 'decode.html']);
  assert.equal(initial.suggestion.id, 'cache_size');
  assert.equal(ask('How much memory?', initial).parts[0].anchor, 'cache_size');
  // the study desk can follow a fact with a plain passage, which has no links in the graph
  const woven = {...initial, parts: [initial.parts[0], {note: items[1], anchor: 'content', label: 'KV cache', text: 'Cached values'}]};
  assert.equal(ask('How much memory?', woven).parts[0].anchor, 'cache_size');
  assert.equal(ask('unmatched-12345?', initial), null);
  assert.equal(ask('KV cache'), null);
  assert.equal(ask('KV cache vs unknown?'), null);
  assert.equal(ask('Quiz on KV cache'), null);
});

test('ordinary notes contribute original sentences via links in either direction', () => {
  const items = prepareIndex([
    note('trees.html', 'Trees', '', {h: [['depth', 'Depth', 'Trees can have different depths.', '']]}),
    note('forests.html', 'Ensembles', '', {links: ['trees.html', '../other.zh.html'],
      h: [['forest', 'Forests', 'Forests combine multiple trees.', ''], ['sampling', 'Sampling', 'Sampling changes the training set.', '']]}),
    note('random.html', 'Other', '', {h: [['misc', 'Trees', 'Trees are unrelated to this example.', '']]})
  ]);
  const ask = (query, previous) => explain(items, query, 'en', searchNotes(items, query, 'en', false), previous);
  const response = ask('What are trees?');
  assert.ok(response.excerpts);
  assert.deepEqual(response.parts.map(part => part.anchor), ['depth', 'forest']);
  assert.equal(response.parts[1].text, 'Forests combine multiple trees.');
  assert.deepEqual(items[1].links, ['trees.html']);
  assert.equal(ask('What about sampling?', response).parts[0].anchor, 'sampling');
});

test('new chapters without aliases, links or a curated answer can be compared and revisited', () => {
  const items = prepareIndex([
    note('a.html', 'Mica', '', {h: [
      ['one', 'Mica', 'Mica keeps all readings in one queue.', ''],
      ['size', 'Capacity', 'Capacity limits the number of readings Mica can retain.', '']]}),
    note('b.html', 'Amber', '', {h: [['two', 'Amber', 'Amber splits readings across several queues.', '']]}),
    note('c.html', 'Capacity', '', {h: [['other', 'Capacity', 'Capacity can refer to completely unrelated concepts.', '']]}),
    note('d.html', 'Review', '', {h: [['none', 'Mica and Amber', '', 'Mica and Amber are not prose.']]})
  ]);
  const ask = (query, previous) => explain(items, query, 'en', searchNotes(items, query, 'en', false), previous);
  const first = ask('How do Mica and Amber differ?');
  assert.ok(first.excerpts && first.separate);
  assert.deepEqual(first.parts.map(part => part.anchor), ['one', 'two']);
  assert.equal(ask('What about capacity?', first).parts[0].anchor, 'size');
  assert.equal(ask('What about xyzzy-unmatched-938411?', first), null);
  assert.equal(ask('Mica vs missingterm?'), null);
  assert.equal(ask('Mica'), null);
});

test('compound questions retain source order, distinguish gaps from deferred clauses, and respect a selected note', () => {
  const items = prepareIndex([
    note('a.html', 'Mica', '', {h: [
      ['one', 'Mica', 'Mica keeps readings in one queue.', ''],
      ['limit', 'Capacity', 'Capacity limits the number of readings Mica can retain.', '']]}),
    note('b.html', 'Amber', '', {h: [['two', 'Amber', 'Amber splits readings across queues.', '']]})
  ]);
  const ask = (query, previous) => explain(items, query, 'en', searchNotes(items, query, 'en', false), previous);
  const first = ask('How does Mica work? What about Amber? Is Axiom9000 available?');
  assert.deepEqual(first.parts.map(part => part.anchor), ['one', 'two']);
  assert.deepEqual(first.missing, ['Is Axiom9000 available']);
  assert.deepEqual(ask('What is Mica? What is Amber? What is Z99? What is Y99? What is X99?').remaining, ['What is X99']);
  const selected = {...first, pinned:true, subject:['mica'], parts:[first.parts[0]]};
  assert.equal(ask('What about capacity?', selected).parts[0].anchor, 'limit');
  assert.equal(ask('How does Amber work?', selected), null);
  assert.equal(ask('Does X9000 work? How do I debug that?'), null);
});

test('a term discovered in the first passage leads to an explanation in another chapter', () => {
  const items = prepareIndex([
    note('a.html', 'Mica', '', {links: ['b.html'], h: [['one', 'Mica', 'Mica uses Amber for its second pass.', '']]}),
    note('b.html', 'Amber', '', {h: [['two', 'Amber', 'Amber splits readings across multiple queues.', '']]})
  ]);
  const query = 'What is Mica?';
  const answer = explain(items, query, 'en', searchNotes(items, query, 'en', false));
  assert.deepEqual(answer.parts.map(part => part.anchor), ['one', 'two']);
  assert.equal(answer.parts[1].bridge, 'Amber');
});

test('a question in a review points back to prose, never to the question itself', () => {
  const query = 'Why does changing the queue order affect latency?';
  const items = prepareIndex([
    note('a.html', 'Queue order', '', {h: [['start', 'Queue order', 'Queue order can be recorded in a log.', '']]}),
    note('b.html', 'Scheduling', '', {h: [
      ['delay', 'Latency', 'Changing the queue order changes how long short jobs wait behind long jobs.', ''],
      ['test', 'Self-check', query, '']]})
  ]);
  const answer = explain(items, query, 'en', searchNotes(items, query, 'en', false));
  assert.equal(answer.parts[0].anchor, 'delay');
  assert.ok(answer.parts.every(part => !part.text.includes(query)));
});

test('unsegmented Chinese, aliases and a new topic override a weak preset', () => {
  const items = prepareIndex([
    {u: 'memory.zh.html', l: 'zh', s: '基础', t: '缓存', connections: [
      {id:'cache_intro', anchor:'intro', terms:['缓存'], label:'缓存', text:'预写的缓存简介。', prompt:'下一问', context:[], next:[]}],
      h: [['intro', '缓存', '通常可以把之前算过的结果存进缓存。', '']]},
    {u: 'indexing.zh.html', l: 'zh', s: '系统', t: '倒排索引', glossary: [['倒排索引', 'inverted index']],
      h: [['indexing', '倒排索引', '倒排索引按词项记录文档，缓存能减少重复读取。', '']]},
  ]);
  const ask = query => explain(items, query, 'zh', searchNotes(items, query, 'zh', false));
  for (const query of ['倒排索引为什么需要缓存？', '什么是 inverted index？']) {
    const answer = ask(query);
    assert.ok(answer.excerpts);
    assert.ok(answer.parts.some(part => part.anchor === 'indexing' && part.text.includes('按词项')));
  }
  assert.equal(ask('为什么天空是蓝色的？'), null);
});

test('decimal points and a second question stay with the right answer, not the next FAQ', () => {
  const question = 'Can the hit rate be 0.75? What is the denominator?';
  const items = prepareIndex([note('queue.html', 'Queue', '', {h: [
    ['faq', 'Common questions', [question, 'Three hits in four attempts give a rate of 0.75.',
      'Can the cache speed up the queue?', 'A cache changes queue capacity, not the denominator.'].join('\n'), '']
  ]})]);
  const answer = explain(items, question, 'en', searchNotes(items, question, 'en', false));
  assert.equal(answer.parts[0].text, 'Three hits in four attempts give a rate of 0.75.');
  assert.equal(answer.parts[0].anchor, 'faq');
});

test('a rendered question and its explanation keep separate links, even with TeX in the query', () => {
  const query = '为什么按 $\\sqrt{d_k}$ 缩放？不缩放会怎样？';
  const items = prepareIndex([
    {u:'review.zh.html', t:'复习', s:'基础', l:'zh', links:['scores.zh.html'],
      h:[['check', '自检', '试着回答： 为什么按 √d_k 缩放？不缩放会怎样？', '']]},
    {u:'scores.zh.html', t:'缩放', s:'基础', l:'zh',
      h:[['variance', '缩放', '缩放可以防止分数仅仅因为维度变大就过于分散。', '']]}
  ]);
  const answer = explain(items, query, 'zh', searchNotes(items, query, 'zh', false));
  assert.equal(answer.origin.note.u, 'review.zh.html');
  assert.equal(answer.origin.anchor, 'check');
  assert.deepEqual(answer.parts.map(part => part.anchor), ['variance']);
  assert.equal(modelRequest(query, 'zh', [], answer.parts).sources.length, 1);
});

test('a review prompt alone is not an answer and cannot be offered as evidence', () => {
  const query = 'How does Zircon scheduling allocate tokens?';
  const items = prepareIndex([note('quiz.html', 'Review', '', {h: [['test', 'Self-check', query, '']]})]);
  const answer = explain(items, query, 'en', searchNotes(items, query, 'en', false));
  assert.equal(answer.origin.anchor, 'test');
  assert.deepEqual(answer.parts, []);
  assert.equal(explain(items, 'Any examples?', 'en', {}, answer), null);
});

test('a fresh question with one shared word does not inherit the last comparison', () => {
  const items = prepareIndex([
    note('red.html', 'Redwood', '', {h: [['one', 'Redwood', 'Redwood chooses position by timestamp.', '']]}),
    note('ash.html', 'Ash', '', {h: [['two', 'Ash', 'Ash chooses position by name.', '']]}),
    note('birch.html', 'Birch', '', {h: [['three', 'Birch', 'Birch stores position in a sorted tree.', '']]})
  ]);
  const ask = (query, prev) => explain(items, query, 'en', searchNotes(items, query, 'en', false), prev);
  const start = ask('Compare Redwood and Ash');
  const change = ask('How does Birch store position?', start);
  assert.deepEqual(change.parts.map(part => part.anchor), ['three']);
  assert.ok(!change.subject.includes('redwood'));
});

test('source context stays within the linked section and never highlights paraphrases', () => {
  const [entry] = prepareIndex([note('read.html', 'Reading a trace', '', {h: [
    ['', '', 'This is the introduction.', ''],
    ['trace', 'Trace', 'Checked 2026-12-01.\nSet the clock.\nCount the ticks.\nStop here.\nUnrelated detail.', '']
  ]})]);
  const part = {note: entry, anchor: 'trace', text: 'Count the ticks.'};
  const excerpt = sourceExcerpt(part);
  assert.deepEqual(excerpt.context.map(block => block.text), ['Set the clock.', 'Count the ticks.', 'Stop here.']);
  assert.deepEqual(excerpt.context.map(block => block.cited), [false, true, false]);
  assert.equal(sourceExcerpt({...part, text: 'A summary of the trace.'}).matched, false);
  assert.equal(sourceExcerpt({...part, anchor: 'unknown'}), null);
  assert.equal(sourceExcerpt({...part, anchor: 'inline', anchorText: 'This is the bookmark.'}).context[0].text, 'This is the bookmark.');
  assert.equal(sourceExcerpt({...part, anchor: 'content'}).context[0].text, 'This is the introduction.');
  assert.equal(exampleExcerpt({parts: [part]}, part), null);
});

test('model input excludes URLs, full notes and long history; only cited local sources can be linked', () => {
  const parts = [{note: {u:'safe.zh.html', t:'Title', sections:['other content']}, text:'Excerpt.', label:'Heading'}];
  const turns = ['old','one','two','three'].map(query => ({query, answer: 'unused'}));
  assert.deepEqual(modelRequest('How?', 'en', turns, parts), {language:'en', question:'How?',
    history:['one','two','three'], sources:[{id:1, title:'Title', section:'Heading', text:'Excerpt.'}]});
  for (const citations of [[], [0], [-1], [2], ['1'], ['https://example.com'], null]) {
    assert.equal(checkedParagraphs({paragraphs:[{text:'No citation', citations}]}, parts), null);
  }
  const answer = checkedParagraphs({paragraphs:[{text:'Summary.', citations:[1], url:'https://example.com'}]}, parts);
  assert.deepEqual(answer, [{text:'Summary.', sources:parts}]);
});

test('a question is not about its "by" or a single letter, and a bare word is not a question', () => {
  const asked = [['Why divide by √dₖ?', 'scale', 'To keep the softmax from getting too sharp.', '', 'Why not d?', '', 'why divide by sqrt dk']];
  const items = prepareIndex([note('modules.html', 'Modules to implement by hand', 'divide the loss by d and take the sqrt'),
                              {...note('attention.html', 'Multi-head attention', 'divide the scores by the sqrt of d'), asked}]);
  const hits = searchNotes(items, 'why divide by sqrt d', 'en', false);
  assert.equal(hits.partial, false);
  assert.equal(hits.terms, 'divide by sqrt d');
  assert.equal(excerpt('It is done by adding d, and then we divide by sqrt d.', 'divide by sqrt d').startsWith('…'), true);
  assert.equal(typedAnswer(items, 'why do we divide by sqrt dk', 'en').direct, 'Why divide by √dₖ?');
  assert.equal(typedAnswer(items, 'divide by sqrt dk', 'en'), null);
});

test('an exact title beats a broader core note with the same opening words', () => {
  const items = [note('guide.html', 'Sparse attention in practice', 'sparse attention'),
                 note('deep.html', 'Sparse attention', 'scores', {x: 1})];
  assert.equal(ranked(items, 'Sparse attention')[0], 'deep.html');
});
