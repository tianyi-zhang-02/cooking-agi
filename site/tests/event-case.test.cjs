const assert = require('node:assert/strict');
const test = require('node:test');
const {eventCase} = require('../static/event-case.js');

for (const chinese of [true, false]) {
  const lang = chinese ? 'zh' : 'en';
  const steps = kind => [0, 1, 2].map(index => eventCase(kind, index, chinese));
  const values = kind => steps(kind).map(state => state.rows.map(row => row[1]));

  test(lang + ': visibility, relevance and effective time are distinct', () => {
    assert.deepEqual(steps('notice').map(state => state.rows.findIndex(row => row[3])), [0, 2, 1]);
    assert.deepEqual(values('values'), [['+3'], ['+0'], ['+8']]);
    for (const {tiles} of steps('values')) {
      assert.equal(tiles.filter(tile => tile[3]).length, 3);
      assert.equal(tiles.reduce((sum, tile) => sum + parseInt(tile[1], 10), 0), 8);
    }
  });

  test(lang + ': the first prediction, EOS and top-p boundary', () => {
    const scoring = steps('targets');
    assert.deepEqual(scoring.map(state => state.rows.map(row => parseInt(row[0], 10))), [[6,7,8], [7,8], [6,7,8,9]]);
    for (const [index, probability] of [1/16, 1/8, 1/32].entries()) {
      const {rows, result} = scoring[index];
      assert.ok(result.includes((-Math.log(probability) / rows.length).toFixed(3)));
    }
    assert.deepEqual(values('cutoff'), [['100%', '0%', '0%'], ['80%', '20%', '0%'], ['78.3%', '19.6%', '2.2%']]);
  });

  test(lang + ': fixed preference odds, independent changes to end-to-end success', () => {
    for (const state of steps('preference')) {
      const [winner, loser, other] = state.rows.map(row => parseInt(row[1], 10));
      assert.equal(winner + loser + other, 100);
      assert.ok(state.result.includes((-Math.log(winner / (winner + loser))).toFixed(3)));
    }
    assert.deepEqual(values('replay').map(row => row[2]), [67, 55, 54]);
  });

  test(lang + ': count visible pairs, not GPU operations; allocate entire blocks', () => {
    assert.deepEqual(values('pairs'), [[21,7,8], [21,28,36], [21,7,8,9]]);
    assert.deepEqual(values('blocks'), [[5120,256,20], [5120,257,19], [1280,256,5]]);
    for (const state of steps('blocks')) assert.equal(state.tiles.filter(tile=>tile[2]).length, state.rows[2][1]);
  });

  test(lang + ': streams leave the batch and only intact prefix blocks can be reused', () => {
    assert.deepEqual(steps('queue').map(state => state.rounds.map(round => round.join(''))),
      [['ABBB','ABBB'], ['ACBB','ACBB','BB··'], ['ACBB','ACBB','BBBB']]);
    assert.deepEqual(values('reuse'), [[4,2],[2,4],[0,6]]);
    for (const {tiles, rows} of steps('reuse')) {
      const firstChange = tiles.findIndex(tile => tile[0] !== tile[1]);
      assert.equal(rows[0][1], firstChange - firstChange % 2);
    }
  });

  test(lang + ': delivery boundaries and the goodput break-even point', () => {
    assert.deepEqual(values('clock'), [[140,160,200],[156,176,216],[216,216,216]]);
    assert.deepEqual(values('goodput'), [[88,80,18],[88,88,10],[88,89,9]]);
  });
}
