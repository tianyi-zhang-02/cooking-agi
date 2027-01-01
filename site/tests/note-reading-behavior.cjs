const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const script = path.join(__dirname, '../static/note-reading.js');
const source = fs.readFileSync(script, 'utf8');
const {cleanPositions, rememberPosition, furthestOf} = require(script);
const entry = {note: 'core/attention.md', lang: 'zh', anchor: 'attention-matrix'};
assert.deepEqual(cleanPositions(null), []);
assert.deepEqual(cleanPositions([null, {...entry, anchor: 'javascript:alert(1)'}, entry, entry]), [entry]);
assert.equal(cleanPositions(Array.from({length:120}, (_, index) => ({...entry, note:`core/note-${index}.md`}))).length, 100);
assert.deepEqual(rememberPosition([entry], {...entry, anchor:'next'}), [{...entry, anchor:'next'}]);
assert.equal(rememberPosition([entry], {...entry, lang:'en'}).length, 2);
// the furthest section is kept beside the last one, and checked like it
assert.deepEqual(cleanPositions([{...entry, furthest: 'summary'}]), [{...entry, furthest: 'summary'}]);
assert.deepEqual(cleanPositions([{...entry, furthest: 'javascript:alert(1)'}]), [entry]);
const order = ['intro', 'middle', 'summary'];
assert.equal(furthestOf(order, 'intro', 'summary'), 'summary');
assert.equal(furthestOf(order, 'summary', 'intro'), 'summary');
assert.equal(furthestOf(order, 'middle', undefined), 'middle');
assert.equal(furthestOf(order, 'middle', 'removed-section'), 'middle');

function mount(saved, blocked = false, library = null, left = null) {
  const events = {}, documentEvents = {}, timers = new Map(), writes = [];
  let value = JSON.stringify(saved), nextTimer = 0;
  const resume = {hidden: true, listeners: {}, removeAttribute(name) { delete this[name]; },
    addEventListener(name, callback) { this.listeners[name] = callback; }};
  const headings = [
    {id: 'intro', textContent: '开始', top: 700},
    {id: 'attention-matrix', textContent: 'Attention Matrix <test>', top: 1400}
  ].map(heading => Object.assign(heading, {getClientRects: () => [1], getBoundingClientRect: () => ({top: heading.top})}));
  const tools = {dataset:{readingNote:entry.note, ...(library ? {progressId: 'note-0123456789abcdef'} : {})}, querySelector: () => resume};
  const document = {documentElement:{lang:'zh-Hans'}, hidden:false,
    querySelector: selector => selector === '[data-reading-note]' ? tools : {querySelectorAll: () => headings},
    querySelectorAll: () => [],
    addEventListener: (name, callback) => { documentEvents[name] = callback; }};
  const storage = {getItem: () => { if (blocked) throw Error('blocked'); return value; },
    setItem: (key, data) => { if (blocked) throw Error('blocked'); value = data; writes.push(JSON.parse(data)); }};
  vm.runInNewContext(source, {document, window:{addEventListener:(name, callback) => { events[name] = callback; },
    ...(library ? {PreparationProgress: {library}} : {}),
    ...(left ? {performance: {getEntriesByType: () => [{type: left.navigation}]}} : {})},
    sessionStorage: {getItem: () => left && left.anchor, setItem: (key, data) => { if (left) left.anchor = data; }},
    localStorage:storage, setTimeout: callback => { const id = ++nextTimer; timers.set(id, callback); return id; },
    clearTimeout: id => timers.delete(id)});
  function scroll() { events.scroll(); Array.from(timers.values()).forEach(callback => callback()); timers.clear(); }
  return {resume, headings, writes, events, scroll, document, documentEvents, setStorage(data) { value = JSON.stringify(data); }};
}
const fresh = mount([]);
assert.equal(fresh.resume.hidden, true);
assert.equal(fresh.writes.length, 0);
fresh.headings[0].top = -500;
fresh.headings[1].top = 110;
fresh.scroll();
assert.equal(fresh.writes[0][0].anchor, 'attention-matrix');
fresh.scroll();
assert.equal(fresh.writes.length, 1);
const reopened = mount(fresh.writes[0]);
assert.equal(reopened.resume.hidden, false);
assert.equal(reopened.resume.href, '#attention-matrix');
assert.equal(reopened.resume.textContent, '继续上次位置：Attention Matrix <test>');
assert.equal(reopened.writes.length, 0);
assert.equal(reopened.headings[0].top, 700);
reopened.resume.listeners.click();
assert.equal(reopened.resume.hidden, true);
assert.equal(mount([{...entry, lang:'en'}]).resume.hidden, true);
assert.equal(mount([{...entry, anchor:'removed-section'}]).resume.hidden, true);
const cleared = mount([entry]);
cleared.setStorage([]);
cleared.events['notes:reading-cleared']();
assert.equal(cleared.resume.hidden, true);
cleared.events.pagehide();
assert.equal(cleared.writes.length, 0);
const crossTab = mount([entry]);
crossTab.setStorage([]);
crossTab.events.storage({key:'cooking-agi:positions:v1'});
assert.equal(crossTab.resume.hidden, true);
const blocked = mount([], true);
blocked.headings[0].top = 0;
assert.doesNotThrow(() => blocked.scroll());
assert.equal(blocked.writes.length, 0);
const closing = mount([]);
const reflow = mount([]);
reflow.headings[0].top = -300;
reflow.headings[1].top = 90;
reflow.scroll();
reflow.headings[1].top = 530;
reflow.events.pagehide();
assert.deepEqual(reflow.writes.map(entries => entries[0].anchor), ['attention-matrix']);
closing.headings[0].top = 20;
closing.events.scroll();
closing.events.pagehide();
assert.equal(closing.writes[0][0].anchor, 'intro');
// scrolling back to the top moves the place to pick up from, not how far the note was read
const reread = mount(fresh.writes[0]);
reread.headings[0].top = 120;
reread.scroll();
assert.deepEqual(reread.writes[0][0], {...entry, anchor: 'intro', furthest: 'attention-matrix'});
// a record from before furthest was kept: its last section is the furthest known
const older = mount([entry]);
older.headings[0].top = 120;
older.scroll();
assert.deepEqual(older.writes[0][0], {...entry, anchor: 'intro', furthest: 'attention-matrix'});
// a saved furthest section that no longer exists does not hide the saved last section
const renamed = mount([{...entry, furthest: 'removed-section'}]);
renamed.headings[0].top = 120;
renamed.scroll();
assert.deepEqual(renamed.writes[0][0], {...entry, anchor: 'intro', furthest: 'attention-matrix'});
// the shared progress store gets the same two sections (static/prep-library-state.js)
const remembered = [];
let stored = [{...entry, furthest: 'attention-matrix'}];
const shared = mount([], false, {positions: () => stored,
  remember: (...args) => { remembered.push(args); stored = [{...entry, anchor: args[2], furthest: args[3]}]; return true; }});
shared.headings[0].top = 120;
shared.scroll();
assert.deepEqual(remembered, [['note-0123456789abcdef', 'zh', 'intro', 'attention-matrix']]);
assert.equal(shared.writes.length, 0);
// Back keeps the line as the reader left it, also when the page they come from reports its own place (storage)
const back = mount([entry], false, null, {navigation: 'back_forward', anchor: ''});
assert.equal(back.resume.hidden, true);
back.events.storage({key: 'cooking-agi:positions:v1'});
assert.equal(back.resume.hidden, true);
const elsewhere = {navigation: 'back_forward', anchor: 'intro'};
const backWithLine = mount([entry], false, null, elsewhere);
assert.equal(backWithLine.resume.href, '#intro');
backWithLine.events.pagehide();
assert.equal(elsewhere.anchor, 'intro');
backWithLine.events['notes:reading-cleared']();   // the reader's own change still counts
assert.equal(backWithLine.resume.href, '#attention-matrix');
// with nothing known about the last visit, and on any other way in, the saved place shows
assert.equal(mount([entry], false, null, {navigation: 'back_forward', anchor: null}).resume.hidden, false);
assert.equal(mount([entry], false, null, {navigation: 'reload', anchor: ''}).resume.hidden, false);
console.log('Reading positions: persistence, explicit resume, language isolation, clearing, safe fallback, furthest section OK');
