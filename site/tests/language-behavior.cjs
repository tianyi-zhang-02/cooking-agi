const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../static/language.js'), 'utf8');
const {entryDecision, storageKeys, linkLanguage, carryQuery} = require('../static/language.js');
const base = 'https://example.org/cooking-agi/';
const keys = storageKeys(base);
const {prepareIndex, rankNotes, safePath} = require('../static/search.js');
const homes = prepareIndex([
  {u: 'index.html', t: 'WarmStart', s: 'Home', l: 'en', a: 'Cooking AGI AGI 大锅烩', h: [['', '', 'Start here', '']]},
  {u: 'index.zh.html', t: 'WarmStart', s: '首页', l: 'zh', a: 'Cooking AGI AGI 大锅烩', h: [['', '', '从这里开始', '']]}
]);
assert.equal(homes.length, 2);
assert.equal(rankNotes(homes, 'WarmStart', 'zh', false)[0].u, 'index.zh.html');
assert.equal(rankNotes(homes, 'Cooking AGI', 'zh', false)[0].u, 'index.zh.html');   // an earlier name still finds it
assert.equal(rankNotes(homes, '大锅烩', 'en', false)[0].u, 'index.html');
for (const safe of ['index.zh.html', 'index.html', '04-search/rag-evidence.html', '04-search/rag-evidence.zh.html']) {
  assert.equal(safePath(safe), true, safe);
}
for (const unsafe of ['../index.zh.html', '/index.zh.html', '//index.zh.html', 'index.zh.html?url=elsewhere', 'a/b.en.zh.html']) {
  assert.equal(safePath(unsafe), false, unsafe);
}

// A plain address shows English. It follows the reader's own saved choice: with 中文 saved, or with
// ?lang=zh, a page that has a Chinese edition opens that edition (query and section kept).
const note = base + '04-search/rag-evidence.html';
const edition = {url: 'rag-evidence.zh.html', anchors: '1 2 3-5 从哪开始'};
const chinese = base + '04-search/rag-evidence.zh.html';
assert.equal(entryDecision(note, base, null, edition).redirect, null);                 // a fresh visitor reads English
assert.equal(entryDecision(note, base, 'en', edition).redirect, null);
assert.equal(entryDecision(note, base, 'not-a-language', edition).redirect, null);
assert.equal(entryDecision(note, base, 'zh', edition).redirect, chinese);
assert.equal(entryDecision(note + '?from=share&view=lab#step-retrieval-metrics', base, 'zh', edition).redirect,
  chinese + '?from=share&view=lab#step-retrieval-metrics');
assert.equal(entryDecision(note + '?lang=zh#step-retrieval-metrics', base, null, edition).redirect,
  chinese + '#step-retrieval-metrics');
assert.equal(entryDecision(note + '?lang=zh&from=share', base, 'en', edition).redirect, chinese + '?from=share');
assert.equal(entryDecision(note + '?lang=en', base, 'zh', edition).redirect, null);    // explicit English, this visit
assert.equal(entryDecision(note + '?lang=en#3-5', base, 'zh', edition).redirect, null);
assert.equal(entryDecision(note + '?lang=bad', base, 'zh', edition).redirect, chinese);
// the home and folder addresses follow the same rule
for (const home of [base, base + 'index.html']) {
  assert.equal(entryDecision(home, base, null, {url: 'index.zh.html'}).redirect, null);
  assert.equal(entryDecision(home, base, 'zh', {url: 'index.zh.html'}).redirect, base + 'index.zh.html');
  assert.equal(entryDecision(home + '?lang=zh&from=share#start', base, 'en', {url: 'index.zh.html'}).redirect,
    base + 'index.zh.html?from=share#start');
}
assert.equal(entryDecision(base + 'learn/', base, 'zh', {url: '../learn/index.zh.html'}).redirect, base + 'learn/index.zh.html');
assert.equal(entryDecision(base + 'learn/index.html#tracks', base, 'zh', {url: '../learn/index.zh.html'}).redirect,
  base + 'learn/index.zh.html#tracks');
// a page that names no Chinese edition (every .zh.html page, an English page without one) never moves
for (const page of [chinese, base + 'index.zh.html', base + 'learn/index.zh.html', note]) {
  for (const saved of [null, 'en', 'zh']) {
    assert.equal(entryDecision(page, base, saved, null).redirect, null);
    assert.equal(entryDecision(page + '?lang=zh', base, saved, null).redirect, null);
    assert.equal(entryDecision(page + '?lang=zh', base, saved, {url: ''}).redirect, null);
  }
}
// an old link to a section only the Chinese edition has opens that edition there, saving nothing
assert.equal(entryDecision(note + '#3-5', base, null, edition).redirect, chinese + '#3-5');
assert.equal(entryDecision(note + '#3-5', base, 'en', edition).redirect, chinese + '#3-5');
assert.equal(entryDecision(note + '#' + encodeURIComponent('从哪开始'), base, null, edition).redirect,
  chinese + '#' + encodeURIComponent('从哪开始'));
assert.equal(entryDecision(note + '#step-retrieval-metrics', base, null, edition).redirect, null);   // on the English page
assert.equal(entryDecision(note + '#practice-core', base, null, edition).redirect, null);   // a page's own state, not a Chinese heading
assert.equal(entryDecision(note + '#3', base, null, edition).redirect, null);
assert.equal(entryDecision(note + '#%E0%A4%A', base, null, edition).redirect, null);   // a broken escape is just text
// loops and other sites
assert.equal(entryDecision(note, base, 'zh', {url: 'rag-evidence.html'}).redirect, null);
assert.equal(entryDecision(note, base, 'zh', edition, chinese + '#top').redirect, null);   // just came from there
assert.equal(entryDecision(note, base, 'zh', edition, 'https://example.org/cooking-agi/learn/').redirect, chinese);
assert.equal(entryDecision(note, base, 'zh', edition, 'not a url').redirect, chinese);
assert.equal(entryDecision(note, base, 'zh', {url: 'https://elsewhere.org/cooking-agi/x.zh.html'}).redirect, null);
assert.equal(entryDecision(note, base, 'zh', {url: '../../another/x.zh.html'}).redirect, null);
assert.equal(entryDecision('https://elsewhere.org/cooking-agi/04-search/rag-evidence.html', base, 'zh', edition).redirect, null);
// going back or forward, or reloading, shows the page as the reader left it; a new visit follows the rule
assert.equal(entryDecision(note + '#3-5', base, 'zh', edition, '', 'back_forward').redirect, null);
assert.equal(entryDecision(note, base, 'zh', edition, '', 'reload').redirect, null);
assert.equal(entryDecision(note, base, 'zh', edition, '', 'navigate').redirect, chinese);
assert.notEqual(keys.choice, storageKeys('https://example.org/another/').choice);

assert.equal(linkLanguage(base + 'learn/index.zh.html', 'zh', base), 'zh');
assert.equal(linkLanguage(base + 'index.zh.html', undefined, base), 'zh');
assert.equal(linkLanguage(base + 'index.en.html', undefined, base), 'en');
assert.equal(linkLanguage(base + 'index.html?lang=en', undefined, base), 'en');
assert.equal(linkLanguage(base + 'learn/index.zh.html', undefined, base), null);   // an ordinary link saves nothing
assert.equal(linkLanguage(base + 'learn/index.html', undefined, base), null);
assert.equal(linkLanguage('https://elsewhere.org/', 'zh', base), null);
assert.equal(linkLanguage('https://example.org/elsewhere/', 'en', base), null);
assert.equal(linkLanguage('javascript:alert(1)', 'zh', base), null);
assert.equal(linkLanguage(base + 'learn/index.zh.html', 'bad', base), null);

// the switch keeps this page's query, but its own ?lang=en and never this page's ?lang
assert.equal(carryQuery(base + 'note.zh.html', base + 'note.html?view=lab&step=2&lang=en#x'), base + 'note.zh.html?view=lab&step=2');
assert.equal(carryQuery(base + 'note.html?lang=en', base + 'note.zh.html?plan=core&lang=zh'), base + 'note.html?lang=en&plan=core');
assert.equal(carryQuery(base + 'note.html?lang=en&view=full', base + 'note.zh.html?view=lab'), base + 'note.html?lang=en&view=full');
assert.equal(carryQuery(base + 'note.zh.html#weather-pack', base + 'note.html'), base + 'note.zh.html#weather-pack');

function simulate(options = {}) {
  const local = options.local || new Map();
  const session = options.session || new Map();
  const handlers = {};
  let redirected = null;
  const dataset = {siteRoot: options.prefix || ''};
  if (options.edition) dataset.zhEdition = options.edition;
  if (options.anchors) dataset.zhAnchors = options.anchors;
  const document = {
    currentScript: {dataset},
    documentElement: {style: {scrollBehavior: ''}},
    readyState: 'complete',
    referrer: options.referrer || '',
    getElementById: () => null,
    querySelector: () => options.switcher || null,
    querySelectorAll: () => options.markers || [],
    addEventListener: (type, handler) => { handlers[type] = handler; }
  };
  const storage = (values, blocked) => ({
    getItem: key => { if (blocked) throw Error('blocked'); return values.get(key) ?? null; },
    setItem: (key, value) => { if (blocked) throw Error('blocked'); values.set(key, value); }
  });
  const href = options.href || base;
  const window = {
    location: {href, hash: new URL(href).hash, replace: value => { redirected = value; }},
    performance: {getEntriesByType: () => options.navigation ? [{type: options.navigation}] : []},
    history: options.history,
    addEventListener: (type, handler) => {
      const previous = handlers[type];
      handlers[type] = event => { previous?.(event); handler(event); };
    },
    innerHeight: 640,
    localStorage: storage(local, options.blockLocal),
    sessionStorage: storage(session, options.blockSession)
  };
  vm.runInNewContext(source, {URL, Set, Array, String, document, window, requestAnimationFrame: run => run()});
  return {local, session, handlers, redirected, style: document.documentElement.style};
}
const saved = language => new Map([[keys.choice, language]]);
const plain = {href: note, prefix: '../', edition: '../04-search/rag-evidence.zh.html', anchors: '1 2 3-5'};

// No first-visit tip: the home cover names the language in place, and nothing pops up.
const first = simulate();
assert.equal(first.local.size, 0);
assert.equal(first.redirected, null);
assert.equal(source.includes('language-guide'), false);

// a fresh visitor on a plain note address reads English, and nothing is saved
const fresh = simulate(plain);
assert.equal(fresh.redirected, null);
assert.equal(fresh.local.size + fresh.session.size, 0);
// a saved 中文 choice opens the Chinese edition before paint, with the query and section
const returning = simulate({...plain, href: note + '?from=share#step-retrieval-metrics', local: saved('zh')});
assert.equal(returning.redirected, chinese + '?from=share#step-retrieval-metrics');
assert.equal(returning.local.get(keys.choice), 'zh');
assert.equal(simulate({...plain, href: base + 'index.html', prefix: '', edition: 'index.zh.html', local: saved('zh')}).redirected,
  base + 'index.zh.html');
// ?lang=zh opens Chinese for this visit only; ?lang=en shows English without touching a saved 中文
const asked = simulate({...plain, href: note + '?lang=zh'});
assert.equal(asked.redirected, chinese);
assert.equal(asked.local.size + asked.session.size, 0);
const explicit = simulate({...plain, href: note + '?lang=en', local: saved('zh')});
assert.equal(explicit.redirected, null);
assert.equal(explicit.local.get(keys.choice), 'zh');
assert.equal(simulate({...plain, href: base + '?lang=en', prefix: '', edition: 'index.zh.html', local: saved('zh')}).redirected, null);
// a .zh.html page never moves (the build gives it no data-zh-edition)
for (const choice of ['en', 'zh']) {
  for (const href of [chinese, chinese + '?lang=en', chinese + '?lang=zh#3-5']) {
    const stays = simulate({href, prefix: '../', local: saved(choice)});
    assert.equal(stays.redirected, null);
    assert.equal(stays.local.get(keys.choice), choice);
  }
}
// an old English address is a stub to X.html?lang=en: English, even with 中文 saved
assert.equal(simulate({...plain, href: note + '?lang=en#step-retrieval-metrics', local: saved('zh')}).redirected, null);
// an old link to a Chinese section goes to the Chinese edition, without saving a choice
const oldLink = simulate({...plain, href: note + '#3-5'});
assert.equal(oldLink.redirected, chinese + '#3-5');
assert.equal(oldLink.local.size + oldLink.session.size, 0);
assert.equal(simulate({...plain, href: note + '#step-retrieval-metrics'}).redirected, null);
// a page without a Chinese edition never redirects
assert.equal(simulate({href: note + '#3-5', prefix: '../', local: saved('zh')}).redirected, null);
assert.equal(simulate({href: note + '?lang=zh', prefix: '../'}).redirected, null);
// and the reader is never sent straight back to the page that sent them, nor moved on Back or a reload
assert.equal(simulate({...plain, local: saved('zh'), referrer: chinese}).redirected, null);
assert.equal(simulate({...plain, local: saved('zh'), navigation: 'back_forward'}).redirected, null);
assert.equal(simulate({...plain, local: saved('zh'), navigation: 'reload'}).redirected, null);
assert.equal(simulate({...plain, local: saved('zh'), navigation: 'navigate'}).redirected, chinese);

const taps = {};
const switcher = {href: base + 'note.zh.html', dataset: {sharedAnchors: 'weather-pack'},
  closest: () => ({getBoundingClientRect: () => ({bottom: 60})}),
  addEventListener: (type, listener) => { taps[type] = listener; }};
for (const [navigation, persisted] of [['navigate', true], ['reload', false], ['back_forward', false]]) {
  const history = {
    state: {exercise: 4, languageReturn: {id: 'weather-pack', hash: '', top: 100}},
    replaceState(state) { this.state = state; }
  };
  const visit = simulate({href: note, switcher, history, navigation});
  assert.equal(visit.style.scrollBehavior, navigation === 'back_forward' ? 'auto' : '');
  visit.handlers.pageshow({persisted});
  assert.equal(visit.style.scrollBehavior, '');
  assert.deepEqual({...history.state}, {exercise: 4});
}
assert.equal(simulate({href: note, switcher, history: {state: {exercise: 4}},
  navigation: 'back_forward'}).style.scrollBehavior, '');
const section = {id: 'weather-pack', tagName: 'SPAN', getClientRects: () => [{}], hasAttribute: () => false,
  getBoundingClientRect: () => ({top: 96})};
const following = {...section, tagName: 'H2', id: 'translated-heading',
  getBoundingClientRect: () => ({top: 320})};
simulate({href: base + 'note.html', switcher, markers: [section, following]});
taps.pointerdown();
assert.equal(switcher.href, base + 'note.zh.html#weather-pack');
following.getBoundingClientRect = () => ({top: 82});
taps.focus();
assert.equal(switcher.href, base + 'note.zh.html');
following.getClientRects = () => [];
taps.click();
assert.equal(switcher.href, base + 'note.zh.html#weather-pack');
switcher.href = base + 'note.zh.html?view=lab';
taps.click();
assert.equal(switcher.href, base + 'note.zh.html?view=lab');

// the switch carries the page's query (a view, a step) into the other edition, and keeps its own ?lang=en
const viewSwitch = {...switcher, href: base + 'note.html?lang=en', dataset: {sharedAnchors: 'weather-pack'}};
simulate({href: base + 'note.zh.html?view=lab&step=2', switcher: viewSwitch, markers: [section]});
assert.equal(viewSwitch.href, base + 'note.html?lang=en&view=lab&step=2');
taps.click();
assert.equal(viewSwitch.href, base + 'note.html?lang=en&view=lab&step=2#weather-pack');
const englishSwitch = {...switcher, href: base + 'note.zh.html', dataset: {sharedAnchors: 'weather-pack'}};
simulate({href: base + 'note.html?lang=en&view=lab', switcher: englishSwitch, markers: [section]});
assert.equal(englishSwitch.href, base + 'note.zh.html?view=lab');

const plotSwitch = {...switcher, href: base + 'note.zh.html', dataset: {sharedAnchors: 'weather-pack sketch-heads'}};
const plot = {...section, tagName: 'FIGURE', id: 'sketch-heads', getBoundingClientRect: () => ({top: 180, bottom: 480})};
simulate({href: base + 'note.html', switcher: plotSwitch, markers: [section, plot]});
taps.click();
assert.equal(plotSwitch.href, base + 'note.zh.html#sketch-heads');
plot.getBoundingClientRect = () => ({top: -300, bottom: 0});
taps.click();
assert.equal(plotSwitch.href, base + 'note.zh.html#weather-pack');

const catalogSwitch = {...switcher, href: base + 'topics/agents.html?lang=en', dataset: {sharedAnchors: 'all-topic-notes'}};
const catalog = {...section, tagName: 'H2', id: 'all-topic-notes', hasAttribute: key => key === 'data-language-landmark',
  getBoundingClientRect: () => ({top: 416})};
simulate({href: base + 'topics/agents.zh.html#all-topic-notes', switcher: catalogSwitch, markers: [catalog]});
taps.focus();
assert.equal(catalogSwitch.href, base + 'topics/agents.html?lang=en#all-topic-notes');
catalog.getBoundingClientRect = () => ({top: 800});
taps.focus();
assert.equal(catalogSwitch.href, base + 'topics/agents.html?lang=en');

// only a click on the switch (or the logo, or the home cover's language line) saves a language
const linked = simulate();
const chineseLink = {
  href: base + 'learn/index.zh.html', dataset: {languageSwitch: 'zh'},
  hasAttribute: name => name === 'data-language-switch'
};
linked.handlers.click({target: {closest: () => chineseLink}, button: 0});
assert.equal(linked.local.get(keys.choice), 'zh');
assert.equal(simulate({href: base, edition: 'index.zh.html', local: linked.local}).redirected, base + 'index.zh.html');
assert.equal(simulate({...plain, local: linked.local}).redirected, chinese);
assert.equal(simulate({href: base + '?lang=en', edition: 'index.zh.html', local: linked.local}).redirected, null);
assert.equal(linked.local.get(keys.choice), 'zh');   // ?lang=en did not overwrite it
const englishSwitchLink = {
  href: base + 'learn/index.html?lang=en', dataset: {languageSwitch: 'en'},
  hasAttribute: name => name === 'data-language-switch'
};
linked.handlers.click({target: {closest: () => englishSwitchLink}, button: 0});
assert.equal(linked.local.get(keys.choice), 'en');
assert.equal(simulate({...plain, local: linked.local}).redirected, null);

// the line on the home cover is a plain link into the other home page
const coverLink = {href: base + 'index.zh.html', dataset: {languageSwitch: 'zh'}, hasAttribute: () => true};
const cover = simulate();
cover.handlers.click({target: {closest: () => coverLink}, button: 0});
assert.equal(cover.local.get(keys.choice), 'zh');
// the logo on a Chinese page links the Chinese home, and a plain click on it saves 中文
const logo = simulate({href: chinese, prefix: '../'});
logo.handlers.click({target: {closest: () => ({href: base + 'index.zh.html', dataset: {}, hasAttribute: () => false})}, button: 0});
assert.equal(logo.local.get(keys.choice), 'zh');

const modifiedClick = simulate();
modifiedClick.handlers.click({target: {closest: () => chineseLink}, button: 0, ctrlKey: true});
assert.equal(modifiedClick.local.get(keys.choice), undefined);
const englishHomeLink = {
  href: base + 'index.html?lang=en', dataset: {languageSwitch: 'en'},
  hasAttribute: name => name === 'data-language-switch'
};
for (const gesture of [{button: 0, ctrlKey: true}, {button: 0, metaKey: true},
                       {button: 0, shiftKey: true}, {button: 1}, null]) {
  const sourceTab = simulate({href: base + 'index.zh.html', local: saved('zh')});
  if (gesture) sourceTab.handlers.click({target: {closest: () => englishHomeLink}, ...gesture});
  assert.equal(sourceTab.local.get(keys.choice), 'zh');
  const newTab = simulate({href: englishHomeLink.href, edition: 'index.zh.html', local: sourceTab.local});
  assert.equal(newTab.redirected, null);   // the explicit English link opens English in the new tab
  assert.equal(newTab.local.get(keys.choice), 'zh');   // and the saved 中文 stays
}
const questionBank = simulate({href: base + 'learn/self-check.zh.html', prefix: '../', local: saved('zh')});
questionBank.handlers.click({target: {closest: () => ({href: base + 'learn/index.zh.html',
  dataset: {}, hasAttribute: () => false})}, button: 0});
assert.equal(questionBank.local.get(keys.choice), 'zh');
const fallback = simulate({blockLocal: true});
fallback.handlers.click({target: {closest: () => chineseLink}, button: 0});
assert.equal(fallback.session.get(keys.choice), 'zh');
assert.equal(simulate({blockLocal: true, edition: 'index.zh.html', session: fallback.session}).redirected, base + 'index.zh.html');
assert.doesNotThrow(() => simulate({blockLocal: true, blockSession: true}));
const unavailableStorage = simulate({blockLocal: true, blockSession: true, edition: 'index.zh.html'});
unavailableStorage.handlers.click({target: {closest: () => chineseLink}, button: 0});
assert.equal(unavailableStorage.redirected, null);
// an old address is a stub page without this script; its target applies the rule
const deepLink = simulate({href: base + 'learn/index.html?lang=en', prefix: '../', edition: 'index.zh.html', local: saved('zh')});
assert.equal(deepLink.redirected, null);
assert.equal(deepLink.local.get(keys.choice), 'zh');
console.log('Language entry and preferences passed.');
