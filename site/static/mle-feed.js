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

  for (const root of document.querySelectorAll('[data-feed-lab]')) {
    const kind = root.dataset.feedLab;
    const bar = element('div', 'feed-bar');
    const panel = {
      title: element('span', 'feed-name', kind === 'labels' ? say('展示后', 'Elapsed') : say('点击率', 'CTR')),
      frames: element('div', kind === 'ctr' ? 'feed-rates' : 'feed-totals'),
      result: element('div', 'feed-result')
    };
    const update = kind === 'ctr' ? comparison(root, panel) : labels;
    if (!update) continue;
    const live = element('div', 'feed-live');
    live.setAttribute('aria-live', 'polite');
    live.setAttribute('aria-atomic', 'true');
    live.append(panel.frames, panel.result);
    bar.append(panel.title);
    const options = kind === 'labels' ? ['9 h', '20 h', '24 h']
      : [say('全部', 'All'), say('新用户', 'New'), say('老用户', 'Returning')];
    const controls = element('div', 'feed-options');
    const key = 'feed-' + kind;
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
    controls.setAttribute('aria-label', kind === 'labels' ? say('查看时间', 'Time of observation') : say('用户分组', 'Audience'));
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
