const assert = require('node:assert/strict');
const test = require('node:test');
const {feedCase} = require('../static/feed-case.js');

for (const chinese of [true, false]) {
  const language = chinese ? 'zh' : 'en';
  const example = (kind, step) => feedCase(kind, step, chinese);
  const values = (kind, step) => example(kind, step).cells.map(cell => cell[1]);

  test(language + ': only the first click remains positive under the conditional target', () => {
    assert.deepEqual(values('labels', 0), [0, 1, 1, 1]);
    assert.deepEqual(values('labels', 1), [0, 1, 0, 0]);
  });

  test(language + ': the click loss stays finite after the probability underflows', () => {
    for (const [step, gap] of [5, 20, 1000].entries()) {
      const [, indirect, direct] = values('loss', step);
      assert.ok(Math.abs(direct - (gap + Math.log1p(Math.exp(-gap)))) < 0.00051);
      if (step < 2) assert.equal(Number(indirect), direct);
      else assert.equal(indirect, '∞');
    }
  });

  test(language + ': an extra post helps with a cutoff, not a shortage of authors', () => {
    const ranks = step => values('slots', step).map(rank => Number(rank.replace(/\D/g, '')) || null);
    assert.deepEqual(ranks(0), [17, 19, 20, null]);
    assert.deepEqual(ranks(1), [17, 19, 20, 21]);
    assert.deepEqual(ranks(2), [null, null, null, null]);
    assert.ok(example('slots', 2).result.startsWith('16 / 20'));
  });

  test(language + ': a late snapshot does not displace a newer event', () => {
    const chosen = step => example('time', step).cells.find(cell => cell[2] === 'on')[1];
    assert.deepEqual([0, 1, 2].map(chosen), [3, 9, 9]);
    assert.deepEqual(values('time', 2), [3, 7, 9]);
  });

  test(language + ': both paths through the ablation recover the observed change', () => {
    const [baseline, rankerOnly, combined] = values('ablation', 0);
    const [start, extraOnly, end] = values('ablation', 1);
    assert.deepEqual([baseline, combined], [start, end]);
    assert.equal(end - start, 3);
    assert.equal((end - rankerOnly) - (extraOnly - start), 5);
    assert.ok(rankerOnly < baseline && combined < extraOnly);
  });
}
