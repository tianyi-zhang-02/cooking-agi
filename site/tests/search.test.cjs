const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/search.js'), 'utf8');
const tick = () => new Promise(resolve => setImmediate(resolve));
const notes = [
  {u: 'core/lora.en.html', t: 'LoRA and QLoRA', s: 'Post-training', l: 'en',
    h: [['', '', 'LoRA adapts weights; exploration is not a matching word. <script>alert(1)</script>', '']]},
  {u: 'core/lora.html', t: 'LoRA 与 QLoRA', s: '后训练', l: 'zh',
    h: [['', '', 'LoRA 使用低秩适配。', '']]},
  {u: 'core/clip.en.html', t: '<CLIP> image models', s: 'Multimodal <img src=x>', l: 'en',
    h: [['', '', 'Image and text encoders.', ''], ['zero-shot', 'Zero-shot evaluation', 'Evaluate unseen classes with prompts.', '']]},
  {u: 'core/regex.en.html', t: 'a+b [literal] expressions', s: 'Engineering', l: 'en',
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
  const opener = element('button');
  const scopes = ['current', 'all'].map(searchScope => element('button', {searchScope}));
  dialog.querySelector = selector => ({input, ol: results, '.note-search-empty': empty, '.note-search-more': more,
    '[role=status]': status, '.note-search-close': close, '.note-search-body': body}[selector]);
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
  return {dialog, input, results, empty, status, close, more, opener, scopes, requests, document, type, answer, flush};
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
  assert.equal(result.href, '../core/lora.en.html');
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
  assert.equal(result.href, '../core/clip.en.html#zero-shot');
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
  assert.equal(result.href, '../core/lora.html');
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
  assert.equal(page.results.querySelectorAll('a')[0].href, '../core/clip.en.html#zero-shot');
});

test('the arrows move the highlighted result and wrap, while the cursor stays in the field', async () => {
  const two = [notes[0], {...notes[0], u: 'core/lora-2.en.html', t: 'LoRA ranks'}];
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
  const many = Array.from({length: 25}, (_, position) => ({...notes[0], u: `core/lora-${position}.en.html`}));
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
const {prepareIndex, rankNotes} = require('../static/search.js');
const ranked = (items, query) => rankNotes(prepareIndex(items), query, 'en', false).map(hit => hit.u);
const note = (u, t, body, extra = {}) => ({u, t, s: 'Topic', l: 'en', h: [['', '', body, '']], ...extra});

test('a query written with a space finds the title written without one', () => {
  const items = [note('a.en.html', 'DeepSeek-V4: compressed history', 'flash attention and paged attention compared, attention again'),
                 note('b.en.html', 'FlashAttention and PagedAttention', 'tiles the softmax')];
  assert.deepEqual(ranked(items, 'flash attention'), ['b.en.html', 'a.en.html']);
  assert.deepEqual(ranked([note('c.en.html', 'KV cache: what it saves', 'keys and values')], 'kvcache'), ['c.en.html']);
});

test('a Latin query does not match inside a longer word of a title', () => {
  const items = [note('x.en.html', 'Exploration and uncertainty', 'bandits'), note('l.en.html', 'LoRA and QLoRA', 'adapters')];
  assert.deepEqual(ranked(items, 'lora'), ['l.en.html']);
  const infra = note('systems.en.html', 'ML and LLM systems', 'data collection');
  const latent = note('latent.en.html', 'MLA and sparse attention', 'cache layout', {x: 1});
  assert.deepEqual(ranked([infra, latent], 'MLA'), ['latent.en.html']);
});

test('a deep dive comes after core notes that match as well, but before notes that only mention it', () => {
  const items = [note('deep.en.html', 'Attention residuals', 'attention across depth', {x: 1, o: 5}),
                 note('core.en.html', 'Multi-head attention', 'attention weights', {o: 3}),
                 note('muon.en.html', 'Muon: updating a matrix', 'orthogonal updates', {x: 1, o: 9}),
                 note('adam.en.html', 'From SGD to AdamW', 'compare with Muon later', {o: 8})];
  assert.deepEqual(ranked(items, 'attention'), ['core.en.html', 'deep.en.html']);
  assert.deepEqual(ranked(items, 'muon'), ['muon.en.html', 'adam.en.html']);
});

test('notes that tie keep their reading order', () => {
  const items = [note('review.en.html', 'Quantization: review', 'quantization in review', {o: 9}),
                 note('overview.en.html', 'Quantization: what fewer bits buy', 'quantization', {o: 4})];
  assert.deepEqual(ranked(items, 'quantization'), ['overview.en.html', 'review.en.html']);
});

test('an exact title beats a broader core note with the same opening words', () => {
  const items = [note('guide.en.html', 'Sparse attention in practice', 'sparse attention'),
                 note('deep.en.html', 'Sparse attention', 'scores', {x: 1})];
  assert.equal(ranked(items, 'Sparse attention')[0], 'deep.en.html');
});
