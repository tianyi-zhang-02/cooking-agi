// The reader's library (static/library.js): what each note's mark is, from this browser's records.
const assert = require('node:assert/strict');
const {readState, fraction, markOf, topicReturn, resumeTarget} = require('../static/library.js');

const A = 'note-0123456789abcdef', B = 'note-fedcba9876543210', C = 'note-00000000000000aa';
const records = {
  [`position-zh-${A}`]: {anchor: 'two', updatedAt: '2026-12-01T10:00:00Z'},
  [`position-en-${A}`]: {anchor: 'one', updatedAt: '2026-11-01T10:00:00Z'},
  'reads-20261128': {notes: {[B]: 2}},
  [`bookmark-${C}`]: {saved: true, updatedAt: '2026-11-30T09:00:00Z'},
  [`bookmark-${B}`]: {saved: false, updatedAt: '2026-11-30T09:00:00Z'},
  'not-a-record': {anything: 1},
};
const state = readState(records, 'zh');
const notes = new Map([[A, 'first note'], [B, 'second note']]);
assert.deepEqual(resumeTarget(records, state, notes), {note: 'first note', anchor: 'two'});
assert.deepEqual(resumeTarget(records, readState(records, 'en'), notes), {note: 'second note', anchor: ''});
assert.equal(resumeTarget({}, {}, notes), null);
assert.equal(resumeTarget({...records, 'reads-20261203': {notes: {[A]: 1, [B]: 1}}}, state, notes), null);

// the page's own language decides the section; any language counts as opened
assert.equal(state[A].anchor, 'two');
assert.equal(state[A].when, Date.parse('2026-12-01T10:00:00Z'));
assert.ok(state[B].when > 0);
assert.equal(state[B].saved, false);
assert.equal(state[C].saved, true);
assert.equal(state[C].when, 0);

const headings = {one: 'One', two: 'Two', three: 'Three', four: 'Four'};
assert.equal(fraction(state[A], headings), 0.5);
assert.equal(markOf(fraction(state[A], headings)), 'half');
assert.equal(fraction({when: 1, anchor: 'four'}, headings), 1);
assert.equal(markOf(1), 'done');
// opened but no section on record: a sliver, still "half"
assert.ok(fraction(state[B], headings) > 0 && fraction(state[B], headings) < 0.2);
// saved but never opened: no reading mark
assert.equal(fraction(state[C], headings), null);
assert.equal(markOf(null), '');

// "Read" stays read: the furthest section counts, not the last one, so scrolling back up keeps it
const at = '2026-12-02T10:00:00Z';
const back = readState({[`position-zh-${A}`]: {anchor: 'one', furthest: 'four', updatedAt: at}}, 'zh');
assert.equal(back[A].anchor, 'one');          // where "pick up" goes is still the last section
assert.equal(markOf(fraction(back[A], headings)), 'done');
// a record from before furthest was kept: its last section is all there is
assert.equal(fraction(readState({[`position-zh-${A}`]: {anchor: 'three', updatedAt: at}}, 'zh')[A], headings), 0.75);
// the furthest section was renamed since: the last section still counts
assert.equal(fraction(readState({[`position-zh-${A}`]: {anchor: 'three', furthest: 'renamed', updatedAt: at}}, 'zh')[A], headings), 0.75);
// a cleared position: opened, nothing reached
assert.equal(fraction(readState({[`position-zh-${A}`]: {anchor: '', furthest: '', updatedAt: at}}, 'zh')[A], headings), 0.08);

// across languages: the anchors differ, so each record is placed among its own language's sections
const zhHeadings = {'一': 1, '二': 2, '三': 3, '四': 4};
const readInChinese = {[`position-zh-${A}`]: {anchor: '一', furthest: '四', updatedAt: at}};
const onEnglish = readState(readInChinese, 'en');
assert.equal(onEnglish[A].anchor, '');         // no English place to pick up from
assert.equal(onEnglish[A].furthestOther, '四');
assert.equal(markOf(fraction(onEnglish[A], headings, zhHeadings)), 'done');
// before the other language's sections arrive, the note is opened, not read
assert.equal(fraction(onEnglish[A], headings), 0.08);
// both languages on record: whichever got further
const both = readState({[`position-en-${A}`]: {anchor: 'three', furthest: 'three', updatedAt: at},
  [`position-zh-${A}`]: {anchor: '二', furthest: '二', updatedAt: at}}, 'en');
assert.equal(fraction(both[A], headings, zhHeadings), 0.75);
assert.equal(fraction(readState({[`position-en-${A}`]: {anchor: 'one', updatedAt: at},
  [`position-zh-${A}`]: {anchor: '三', updatedAt: at}}, 'en')[A], headings, zhHeadings), 0.75);
// a Chinese anchor never matches an English section by accident
assert.equal(fraction({when: 1, anchor: '', furthestOther: 'four'}, headings, zhHeadings), 0.08);
// a search return remembered before English took the plain address (X.en.html) still matches X.html
const remembered = {path: '/topics/pretraining.html', to: '/notes/mtp.en.html', viaSearch: true, id: C};
assert.equal(topicReturn(remembered, '/topics/pretraining.html', '/topics/pretraining.zh.html', '/notes/mtp.html', null, 800), remembered);
for (const [first, second] of [['', '.zh'], ['.zh', '']]) {
  const directory = '/topics/pretraining' + first + '.html';
  const sibling = '/topics/pretraining' + second + '.html';
  const from = '/notes/mtp' + second + '.html';
  const last = {path: directory, to: '/notes/mtp' + first + '.html', id: B, top: 94,
    filter: 'all', sort: 'route', open: [A, C]};
  const row = {progressId: B, deepOf: A};
  const search = {...last, viaSearch: true, id: C};
  assert.equal(topicReturn(search, sibling, directory, from, null, 800), search);
  assert.equal(topicReturn(search, sibling, directory, '/unrelated.html', null, 800), null);
  assert.deepEqual(topicReturn(last, sibling, directory, from, row, 800), last);
  assert.equal(topicReturn(last, directory, sibling, last.to, row, 800), last);
  assert.deepEqual(topicReturn(null, sibling, directory, from, row, 800),
    {open: [A], id: B, top: 320});
  assert.deepEqual(topicReturn({...last, path: '/other.html'}, sibling, directory, from, row, 800),
    {open: [A], id: B, top: 320});
  assert.equal(topicReturn(last, sibling, directory, from, null, 800), null);
  assert.equal(topicReturn(last, sibling, directory, from, {progressId: C}, 800), null);
}
console.log('library ok');
