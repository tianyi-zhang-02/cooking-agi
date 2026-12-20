const test = require('node:test');
const assert = require('node:assert/strict');
const {receipt} = require('../static/coffee.js');

for (const chinese of [true, false]) {
  const language = chinese ? 'zh' : 'en';
  test(language + ': the extra-cup update changes only the third estimate', () => {
    const initial = receipt('from-linear-to-neural', 0, chinese);
    const updated = receipt('from-linear-to-neural', 1, chinese);
    assert.deepEqual(initial.cells.slice(0, 2), updated.cells.slice(0, 2));
    assert.deepEqual(initial.cells.map(cell => parseFloat(cell[1])), [2, 4, 6]);
    assert.deepEqual(updated.cells.map(cell => parseFloat(cell[1])), [2, 4, 5.5]);
  });

  test(language + ': the same tokens go from lookup to attention to scoring to caching', () => {
    const iced = receipt('tokenization', 0, chinese);
    const hot = receipt('tokenization', 1, chinese);
    assert.equal(iced.math, '[12, 7, 31]');
    assert.equal(hot.math, '[12, 8, 31]');
    assert.deepEqual(hot.cells[0], iced.cells[0]);
    assert.deepEqual(hot.cells[2], iced.cells[2]);
    assert.equal(hot.cells[1][3], '[0, −1]');
    const words = iced.cells.map(cell => cell[0]);
    for (const step of [0, 1]) {
      const head = receipt('multi-head-attention', step, chinese);
      assert.deepEqual(head.cells.slice(0, 2).map(cell => cell[0]), words.slice(0, 2));
      assert.equal(head.cells[2][1], '0%');
      assert.equal(head.share, step ? 0.25 : 0.75);
      assert.ok(head.math.endsWith(String(head.share * 2 + (1 - head.share) * 4)));
      const training = receipt('training-step', step, chinese);
      const cache = receipt('kv-cache-and-inference', step, chinese);
      assert.deepEqual(cache.cells.slice(0, 3).map(cell => cell[0]), words);
      assert.equal(training.cells[step + 2][0], cache.cells[step + 2][0]);
      assert.equal(training.cells[step + 2][1], step ? '0.25' : '0.50');
      assert.equal(cache.cells.filter(cell => cell[1] === 'K/V').length, step + 3);
    }
    const average = receipt('training-step', 2, chinese);
    assert.deepEqual(average.cells.slice(2).map(cell => cell[1]), ['0.693', '1.386']);
    assert.ok(average.math.endsWith('1.040'));
  });
}
