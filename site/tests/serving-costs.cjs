const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../static/tx-lab.js'), 'utf8');
const helper = source.match(/  function servingCosts\(params\) \{[\s\S]*?\n  \}/);
assert.ok(helper, 'missing cost calculator in tx-lab.js');
const servingCosts = vm.runInNewContext('(' + helper[0] + ')');
const defaults = {ktok: 60, pin: 3, pout: 15, gpuHr: 2.5, gpus: 8, tps: 6000, util: 0.5, ops: 12000};

test('the first break-even interval can be just seven integer volumes', () => {
  const model = servingCosts({...defaults, pout: 5});
  assert.equal(model.firstCompetitive(4313), null);
  assert.equal(model.firstCompetitive(1000000), 4314);
  assert.equal(model.lastTask(1), 4320);
  assert.equal(model.api(4314), 26401.68);
  assert.equal(model.self(4314), 26400);
  assert.ok(model.api(4313) < model.self(4313));
  assert.ok(model.api(4320) > model.self(4320));
  assert.ok(model.api(4321) < model.self(4321));
});

test('count equality, not only strict savings, and allow no crossing', () => {
  const equal = servingCosts({...defaults, pin: 5, pout: 5, ops: 0});
  assert.equal(equal.api(1600), equal.self(1600));
  assert.equal(equal.firstCompetitive(1600), 1600);
  assert.equal(servingCosts({...defaults, pin: 0.1, pout: 0.5}).firstCompetitive(1000000), null);
});

test('interval search agrees with enumerating whole tasks at fractional capacities', () => {
  for (const changes of [{}, {ktok: 175, util: 0.35}, {ktok: 35, pin: 0.7, pout: 12, gpus: 2}]) {
    const params = {...defaults, ...changes};
    const model = servingCosts(params);
    let expected = null;
    for (let count = 1; count <= 30000; count++) {
      const dailyTokens = count * params.ktok * 1000;
      const monthly = dailyTokens * 30 * (4 * params.pin + params.pout) / 5e6;
      const replicas = Math.ceil(dailyTokens / Math.round(86400 * params.tps * params.util));
      const fixed = params.ops + replicas * 720 * params.gpus * params.gpuHr;
      if (monthly >= fixed) {
        expected = count;
        break;
      }
    }
    assert.equal(model.firstCompetitive(30000), expected);
  }
});
