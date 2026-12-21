const assert = require('node:assert/strict');
const test = require('node:test');
const {describe} = require('../static/timetable-case.js');

for (const chinese of [true, false]) {
  const lang = chinese ? 'zh' : 'en';
  const choices = kind => [0, 1, 2].map(step => describe(kind, step, chinese));

  test(lang + ': only crossing the grid line changes the patch', () => {
    assert.deepEqual(choices('pixel').map(item => [item.column, item.patch]), [[160, 108], [175, 108], [176, 109]]);
  });

  test(lang + ': weekend share changes even with a fixed weekend logit', () => {
    const cases = choices('album');
    assert.deepEqual(cases.map(item => item.shares[0].toFixed(3)), ['0.881', '0.731', '0.468']);
    assert.equal(cases[2].shares[0], cases[2].shares[2]);
    for (const {shares} of cases) assert.ok(Math.abs(shares.reduce((sum, part) => sum + part, 0) - 1) < 1e-12);
  });

  test(lang + ': swapping rows preserves both times but breaks the bottom-row rule', () => {
    const [initial, change, swap] = choices('rows');
    assert.deepEqual([initial.answer, change.answer, swap.answer], ['22:40', '23:10', '23:10']);
    assert.deepEqual(swap.board, change.board.slice().reverse());
    assert.equal(swap.bottom, '06:10');
  });

  test(lang + ': the second photo pushes opposite ways under opposite labels', () => {
    const [negative, omitted, positive] = choices('label');
    assert.deepEqual([omitted.loss, omitted.gradient], [0, 0]);
    for (const [pair, sign] of [[negative, 1], [positive, -1]]) {
      const loss = score => Math.log1p(Math.exp(sign * score));
      const delta = 1e-5;
      const estimate = (loss(2 + delta) - loss(2 - delta)) / (2 * delta);
      assert.ok(Math.abs(pair.gradient - estimate) < 1e-9);
      assert.ok(Math.abs(pair.loss - loss(2)) < 1e-12);
    }
  });

  test(lang + ': 20 text tokens survive every visual compression setting', () => {
    const cases = choices('prefix');
    assert.deepEqual(cases.map(item => item.length - item.visual), [20, 20, 20]);
    assert.deepEqual(cases.map(item => item.square), [46656, 7056, 2704]);
  });

  test(lang + ': the same score hides different failures on the same photos', () => {
    const answers = choices('check');
    assert.deepEqual(answers.map(item => item.score), [3, 3, 4]);
    for (const {cases} of answers) {
      assert.deepEqual(cases.slice(0, 3).map(item => item.expected), choices('rows').map(item => item.answer));
      assert.equal(cases[3].expected, chinese ? '看不清' : 'Unclear');
    }
    assert.deepEqual(answers.map(item => item.cases.findIndex(row => !row.correct)), [2, 3, -1]);
    assert.equal(answers[0].cases[2].guess, '06:10');
    assert.equal(answers[1].cases[3].guess, '22:40');
  });
}
