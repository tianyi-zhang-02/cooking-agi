const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const source = fs.readFileSync(path.join(__dirname, '../static/sidebar.js'), 'utf8');

function mount(blocked = false, saved = null, place = null) {
  function element() {
    return {hidden:true, textContent:'', dataset:{}, listeners:{}, attributes:{}, children:[],
      addEventListener(name, callback) { this.listeners[name] = callback; },
      setAttribute(name, value) { this.attributes[name] = value; },
      replaceChildren() { this.children = []; }, append(child) { this.children.push(child); },
      click() { return this.listeners.click && this.listeners.click(); }, remove() {}, focus() {}};
  }
  const selectors = Object.fromEntries(['.side-scroll','[data-side-save]'].map(selector => [selector, element()]));
  const active = Object.assign(element(), {dataset:{note:'learn/one.md'}, title:'First note',
    getAttribute:() => '../learn/one.html', getBoundingClientRect: () => ({top:0,bottom:100}),
    closest: selector => selector === '[data-grp]' ? {querySelector:() => ({textContent:'Basics'})} : {dataset:{category:'learn'}}});
  // the current note's group renders closed here: the tree opens on the current note by itself
  const currentGroup = Object.assign(element(), {tagName:'DETAILS', dataset:{grp:'basics'}, open:false, querySelector:() => active});
  const otherGroup = Object.assign(element(), {tagName:'DETAILS', dataset:{grp:'other'}, open:true, querySelector:() => null});
  // another topic, closed as the page renders it: a topic opens only where the page puts the reader
  const otherTopic = Object.assign(element(), {tagName:'DETAILS', dataset:{grp:'topic-other'}, open:false, querySelector:() => null,
    classList:{contains: name => name === 'lib-topic-d'}});
  const asked = [];
  const directory = {
    querySelectorAll: selector => selector === 'a[data-note]' ? [active] : selector === 'details' ? [currentGroup, otherGroup, otherTopic] : [],
    querySelector: selector => { asked.push(selector); return selector === 'a.active[data-note]' ? active : null; }
  };
  active.parentElement = currentGroup;
  currentGroup.parentElement = directory;
  const inlineSave = element(), inlineStatus = element(), noteTools = element();
  const side = {querySelector: selector => { asked.push(selector); return selector === '#side-directory' ? directory : selectors[selector]; },
    querySelectorAll:() => []};
  const storage = new Map(), windowEvents = {}, dispatched = [];
  if (saved) storage.set('cooking-agi:navigation:v2', JSON.stringify(saved));
  selectors['.side-scroll'].getBoundingClientRect = () => ({top:0,bottom:200,height:200});
  selectors['.side-scroll'].scrollTop = 0;
  // the item the reader clicked on the last page: here the active note sits 300px down the list
  const session = new Map();
  if (place) {
    session.set('cooking-agi:side-place', JSON.stringify(place));
    active.getBoundingClientRect = () => ({top:300 - selectors['.side-scroll'].scrollTop, bottom:330 - selectors['.side-scroll'].scrollTop});
  }
  const document = {documentElement:{lang:'en'},
    querySelector: selector => selector === '#side' ? side : selector === '.note-tool-status' ? inlineStatus : noteTools,
    querySelectorAll: () => [selectors['[data-side-save]'], inlineSave], createElement:element};
  vm.runInNewContext(source, {document, localStorage:{
    getItem: key => { if (blocked) throw Error('blocked'); return storage.get(key) || null; },
    setItem: (key, value) => { if (blocked) throw Error('blocked'); storage.set(key,value); }},
    window:{addEventListener:(name, callback) => { windowEvents[name] = callback; }, dispatchEvent:event => { dispatched.push(event.type); }},
    requestAnimationFrame:callback => callback(), Event:class {constructor(type) {this.type=type;}},
    sessionStorage:{getItem: key => session.has(key) ? session.get(key) : null, setItem: (key, value) => session.set(key, value),
      removeItem: key => session.delete(key)},
    matchMedia:() => ({matches:true}), location:{pathname:'/learn/one.html'}, URL,
    CustomEvent:class {constructor(type, init) {this.type=type; this.detail=init && init.detail;}}});
  return {selectors, inlineSave, inlineStatus, noteTools, storage, windowEvents, dispatched,
    currentGroup, otherGroup, otherTopic, asked, session};
}

(async function () {
  const page = mount();
  // the current note's group opens without a button; nothing looks for the retired width slider or directory buttons
  assert.equal(page.currentGroup.open, true);
  assert.equal(page.otherGroup.open, true);
  assert.deepEqual(page.asked.filter(selector => /measure|width|directory-actions|side-current|side-collapse/.test(selector)), []);
  assert.equal(page.inlineSave.textContent, 'Save');
  page.inlineSave.click();
  assert.equal(page.inlineSave.attributes['aria-pressed'], 'true');
  assert.equal(page.selectors['[data-side-save]'].attributes['aria-pressed'], 'true');
  assert.match(page.inlineStatus.textContent, /Saved\. Find it under Saved in the sidebar/);
  assert.deepEqual(JSON.parse(page.storage.get('cooking-agi:reading:v1')).saved, ['learn/one.md']);
  assert.ok(page.dispatched.includes('notes:prep-storage'));
  assert.equal(page.noteTools.hidden, false);
  page.selectors['[data-side-save]'].click();
  assert.equal(page.inlineSave.attributes['aria-pressed'], 'false');
  assert.match(page.inlineStatus.textContent, /Note unsaved/);
  // another tab saved it: the button follows without a reload
  page.storage.set('cooking-agi:reading:v1', JSON.stringify({saved:['learn/one.md'], recent:[]}));
  page.windowEvents.storage({key:'cooking-agi:reading:v1'});
  assert.equal(page.inlineSave.attributes['aria-pressed'], 'true');
  // a topic opened on an earlier page stays closed here; a group keeps the state the reader left it in
  const remembered = mount(false, {'group:topic-other': true, 'group:other': false});
  assert.equal(remembered.otherTopic.open, false);
  assert.equal(remembered.otherGroup.open, false);
  assert.equal(remembered.currentGroup.open, true);
  // a note opened from the sidebar keeps its item at the height it was clicked at; a place kept for another page
  // is dropped, and the list then only scrolls the note into view
  const kept = mount(false, null, {path:'/learn/one.html', top:60});
  assert.equal(kept.selectors['.side-scroll'].scrollTop, 240);
  assert.equal(kept.session.has('cooking-agi:side-place'), false);
  const elsewhere = mount(false, null, {path:'/learn/two.html', top:60});
  assert.equal(Math.round(elsewhere.selectors['.side-scroll'].scrollTop), Math.round(300 - 200 / 3));
  const link = {href:'https://example.test/learn/two.html', getBoundingClientRect:() => ({top:123})};
  kept.selectors['.side-scroll'].listeners.click({target:{closest:() => link}, button:0});
  assert.deepEqual(JSON.parse(kept.session.get('cooking-agi:side-place')), {path:'/learn/two.html', top:123});
  kept.session.clear();
  kept.selectors['.side-scroll'].listeners.click({target:{closest:() => link}, button:0, metaKey:true});
  assert.equal(kept.session.has('cooking-agi:side-place'), false);
  const blocked = mount(true);
  blocked.inlineSave.click();
  assert.match(blocked.inlineStatus.textContent, /storage is unavailable/);
  console.log('Sidebar: opens on the current note, topics open only where you are, both save buttons, cross-tab refresh, kept sidebar place, storage failure OK');
})().catch(error => { console.error(error); process.exitCode = 1; });
