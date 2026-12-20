(() => {
  'use strict';

  const zh = document.documentElement.lang.startsWith('zh');
  const say = (chinese, english) => zh ? chinese : english;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function labels(panel, step) {
    const hours = [9, 20, 24][step];
    const positives = hours < 20 ? 2 : 3;
    const negatives = hours < 24 ? 0 : 20 - positives;
    const counts = [positives, negatives, 20 - positives - negatives];
    const headings = [say('正例', 'Positive'), say('负例', 'Negative'), say('待定', 'Pending')];
    panel.frames.replaceChildren(...counts.map((count, index) => {
      const cell = element('div', 'feed-total');
      cell.append(element('span', '', headings[index]), element('b', '', String(count)));
      return cell;
    }));
    panel.result.textContent = [
      say('离截止还有 15 小时。现在只能确定两个正例。', 'With 15 hours left, only the two clicks are certain.'),
      say('第 20 小时，4 号帖被点开了。早上标 0 就会错一条。', 'Post 4 got a click at hour 20. A zero at hour 9 would have been wrong.'),
      say('满 24 小时，日志到齐。剩下的 17 条现在才能标 0。', 'The window has closed and all logs are in. The other 17 can now be labeled zero.')
    ][step];
  }

  function comparison(root, panel) {
    const rows = root.nextElementSibling?.querySelectorAll('tbody tr');
    if (rows?.length !== 2) return;
    const groups = Array.from(rows, row => Array.from(row.cells).slice(1).map(cell =>
      cell.textContent.replaceAll(',', '').split('/').map(Number)));
    if (!groups.every(group => group.length === 2 && group.every(pair =>
      pair.length === 2 && pair[0] >= 0 && pair[0] <= pair[1] && pair[1] > 0))) return;
    const [total, first] = groups;
    const returning = total.map((pair, arm) => pair.map((value, index) => value - first[arm][index]));
    if (returning.some(([clicks, views]) => clicks < 0 || views <= 0 || clicks > views)) return;
    groups.push(returning);
    const arms = [say('旧版', 'Control'), say('新版', 'Treatment')].map(label => {
      const row = element('div', 'feed-metric');
      const numbers = element('div', 'feed-values');
      const fraction = element('small', '');
      const rate = element('b', '');
      numbers.append(element('span', '', label), fraction, rate);
      const track = element('span', 'feed-gauge');
      const bar = element('span', '');
      track.append(bar);
      row.append(numbers, track);
      panel.frames.append(row);
      return {row, fraction, rate, bar};
    });
    const percent = ([clicks, views]) => 100 * clicks / views;
    const scale = Math.max(...groups.flat().map(percent)) || 1;
    return (panel, step) => {
      const group = groups[step];
      const difference = percent(group[1]) - percent(group[0]);
      group.forEach((pair, index) => {
        const {row, fraction, rate, bar} = arms[index];
        fraction.textContent = pair.map(value => value.toLocaleString('en-US')).join(' / ');
        rate.textContent = Number(percent(pair).toFixed(2)) + '%';
        bar.style.transform = 'scaleX(' + percent(pair) / scale + ')';
        row.toggleAttribute('data-drop', index === 1 && difference < 0);
      });
      panel.result.textContent = [
        say('整体多了 60 次点击。换到「新用户」看看。', '60 extra clicks overall. Now check new users.'),
        say('少了 30 次点击，跌了 3 个百分点，超过了 1 个百分点的上限。',
          '30 fewer clicks. The 3 percentage point drop exceeds the 1-point limit.'),
        say('老用户多点了 90 次，抵消了新用户少点的 30 次。', '90 extra clicks here more than offset the 30 lost among new users.')
      ][step];
    };
  }

  const days = [say('周五', 'Fri'), say('周四', 'Thu'), say('周三', 'Wed')];
  const answer = zh ? ['周四', '18', '点'] : ['Thu', '6', 'pm'];
  const tokens = [say('通知', 'Doc'), ...answer, say('问', 'Q'), say('答', 'A'), ...answer];

  function tokenStrip(panel, valueFor, stateFor) {
    panel.frames.replaceChildren(
      element('span', 'route-prompt', say('输入', 'Prompt') + ' · 1–6'),
      element('span', 'route-answer', say('答案', 'Answer') + ' · 7–9'),
      ...tokens.map((token, index) => {
        const cell = element('span', 'route-token ' + stateFor(index));
        cell.append(element('small', '', token), element('span', 'route-value', valueFor(index)));
        return cell;
      })
    );
  }

  function mask(panel, step) {
    const weights = [1, 3, 1, 1, 1, 1, step, step, step];
    const total = weights.reduce((sum, weight) => sum + weight);
    tokenStrip(panel, index => weights[index], index => {
      if (index === 1) return 'is-key';
      if (index >= 6) return step ? 'is-leak' : 'is-off';
      return '';
    });
    panel.result.textContent = say(
      '格内是取指数后的值。第 2 格占 3/' + total + '。' + (step ? '后三格各分走 1/11，模型能偷看答案。' : '后三格的权重都是 0。'),
      'After exponentiation, position 2 gets 3/' + total + '. ' + (step ? 'Each future token gets 1/11. The answer leaks.' : 'All three future weights are zero.')
    );
  }

  function decode(panel, step) {
    const count = 6 + step;
    tokenStrip(panel, index => index + 1, index => index < count ? 'is-key' : index === count ? 'is-new' : 'is-off');
    const emitted = answer[step] || 'EOS';
    const prefix = step === 0 ? say('读完输入', 'Prefill') : say('读入「' + answer[step - 1] + '」', 'Read “' + answer[step - 1] + '”');
    panel.result.textContent = say(
      prefix + '，缓存里有 ' + count + ' 格。刚输出的「' + emitted + '」还没写入缓存。',
      prefix + ' → ' + count + ' positions cached. The new output “' + emitted + '” isn’t cached yet.'
    );
  }

  function compareRows(panel, rows, highlight) {
    panel.frames.replaceChildren(...rows.map((values, index) => {
      const row = element('div', 'route-row');
      row.append(...values.map(value => element('span', '', value)));
      if (index === highlight) row.classList.add('is-key');
      return row;
    }));
  }

  const temperatures = [1, 0.5, 0.25];
  function sampling(panel, step) {
    const weights = [6, 3, 1].map(weight => weight ** (1 / temperatures[step]));
    const total = weights.reduce((sum, weight) => sum + weight);
    let kept = 0;
    const selected = weights.map(weight => {
      if (kept >= 0.8 * total) return 0;
      kept += weight;
      return weight;
    });
    const percent = ratio => Number((ratio * 100).toFixed(1)) + '%';
    compareRows(panel, [
      [say('候选', 'Token'), say('调温后', 'Before top-p'), say('截断后', 'After top-p')],
      ...days.map((day, index) => [day, percent(weights[index] / total), percent(selected[index] / kept)])
    ], 2);
    panel.result.textContent = [
      say('周五没到 80%，还要留下周四。周四占 3/9。', 'Friday alone falls short of 80%. Thursday stays in with 3/9.'),
      say('周五差一点到 80%。周四还在，但只占 9/45。', 'Friday is just under 80%. Thursday stays in, but gets only 9/45.'),
      say('周五已经超过 80%，周四被截掉了。', 'Friday clears 80% on its own. Thursday drops out.')
    ][step];
  }

  const unread = [6, 4, 2];
  function schedule(panel, step) {
    const remaining = unread[step];
    const round = number => say('第 ' + number + ' 轮', 'Round ' + number);
    compareRows(panel, [
      [say('排法', 'Policy'), say('A 看到「18」', 'A gets “6”'), say('B 出首词', 'B starts')],
      [say('给 A 留一格', 'Save 1 for A'), round(1), round(Math.ceil(remaining / 3))],
      [say('先读 B', 'B first'), round(Math.floor(remaining / 4) + 1), round(Math.ceil(remaining / 4))]
    ]);
    panel.result.textContent = [
      say('3 + 3 或 4 + 2，B 都要两轮。让 A 等，B 也没快。', 'Both 3 + 3 and 4 + 2 take two rounds. Stalling A buys B nothing.'),
      say('四格都给 B，B 早一轮，A 就晚一轮。', 'Give B all four slots and it starts one round earlier. A waits an extra round.'),
      say('A 读一格，B 读两格。第一轮还空一格。', 'A reads one token and B reads two. One slot is still free in round 1.')
    ][step];
  }

  const labs = {
    labels: {title: say('展示后', 'Elapsed'), options: ['9 h', '20 h', '24 h'], layout: 'feed-totals', draw: labels},
    ctr: {title: say('点击率', 'CTR'), options: [say('全部', 'All'), say('新用户', 'New'), say('老用户', 'Returning')], layout: 'feed-rates'},
    mask: {title: say('后三格填什么？', 'Fill future scores with'), options: ['−∞', '0'], layout: 'route-strip', draw: mask},
    sampling: {title: say('温度', 'Temperature'), options: temperatures.map(String), layout: 'route-rows', draw: sampling},
    decode: {title: say('刚输出', 'Just emitted'), options: [...answer, 'EOS'], layout: 'route-strip', draw: decode},
    schedule: {title: say('B 还要读几格？', 'Unread tokens in B'), options: unread.map(String), layout: 'route-rows', draw: schedule}
  };

  for (const root of document.querySelectorAll('[data-feed-lab], [data-route-lab]')) {
    const kind = root.dataset.feedLab || root.dataset.routeLab;
    const {title, layout, options, draw} = labs[kind];
    const bar = element('div', 'feed-bar');
    const panel = {
      title: element('span', 'feed-name', title),
      frames: element('div', layout),
      result: element('div', 'feed-result')
    };
    const update = kind === 'ctr' ? comparison(root, panel) : draw;
    if (!update) continue;
    const live = element('div', 'feed-live');
    live.setAttribute('aria-live', 'polite');
    live.setAttribute('aria-atomic', 'true');
    live.append(panel.frames, panel.result);
    bar.append(panel.title);
    const controls = element('div', 'feed-options');
    const key = (root.dataset.feedLab ? 'feed-' : 'route-') + kind;
    let step = 0;
    function show(next) {
      step = next;
      Array.from(controls.children).forEach((button, index) => button.setAttribute('aria-pressed', String(step === index)));
      update(panel, step);
    }
    function choose(next) {
      show(next);
      history.replaceState({...history.state, [key]: next}, '');
    }
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', kind === 'ctr' ? say('用户分组', 'Audience') : title);
    options.forEach((label, index) => {
      const button = element('button', '', label);
      button.type = 'button';
      button.addEventListener('click', () => choose(index));
      controls.append(button);
    });
    bar.append(controls);
    const saved = history.state?.[key];
    show(Number.isInteger(saved) && saved >= 0 && saved < options.length ? saved : 0);
    root.append(bar, live);
    root.hidden = false;
  }
})();
