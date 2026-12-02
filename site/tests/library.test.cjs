// The reader's library (static/library.js): what each note's mark is, from this browser's records.
const assert = require('node:assert/strict');
const {readState, fraction, markOf} = require('../static/library.js');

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
console.log('library ok');
