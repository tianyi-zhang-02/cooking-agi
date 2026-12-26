(() => {
  'use strict';

  function feedCase(kind, step, chinese) {
    const say = (zh, en) => chinese ? zh : en;
    if (kind === 'labels') {
      const first = step === 1;
      const clicks = [2, 7, 4];
      const targets = first ? clicks.slice(0, 1) : clicks;
      return {
        title: say('一屏 20 篇，读者依次点开了 2、7、4 号。哪些记作 1？', 'A reader clicked posts 2, 7, then 4. Which of the 20 posts get a 1?'),
        options: [say('24 小时内点过', 'Any click in 24 h'), say('只看第一次点击', 'First click only')],
        cells: [1, 2, 4, 7].map(post => [
          say(post + ' 号', 'Post ' + post), Number(targets.includes(post)), targets.includes(post) ? 'on' : ''
        ]),
        result: first ? say('已知读者点了，最先点的是 2 号。用一次 Softmax 比较这 20 篇。', 'Given a click, which post came first? Only post 2 gets a 1. One softmax covers all 20 posts.')
          : say('三篇点过，另外 17 篇没点。每篇用 Sigmoid 单独估计点击概率。', 'Three clicks, 17 skips. Use a sigmoid to predict each post’s click probability separately.')
      };
    }

    if (kind === 'loss') {
      const gaps = [5, 20, 1000];
      const gap = gaps[step];
      const weight = Math.exp(-gap);
      const probability = weight / (1 + weight);
      const stable = gap + Math.log1p(weight);
      return {
        title: say('2 号明明被点开了。如果模型给「没点」打的分更高呢？', 'Post 2 got a click. What if the model scores “no click” higher?'),
        options: gaps.map(String),
        cells: [
          [say('点击概率', 'P(click)'), probability ? probability.toPrecision(3).replace('e-', 'e−') : '0', probability ? '' : 'warn'],
          [say('−ln 点击概率', '−ln P(click)'), probability ? (-Math.log(probability)).toFixed(3) : '∞', probability ? '' : 'warn'],
          [say('直接算损失', 'Direct loss'), Number(stable.toFixed(3)), 'on']
        ],
        result: probability
          ? say('分数是 [' + gap + ', 0]。两种算法算出的损失一样。', 'Scores: [' + gap + ', 0]. Both paths give the same loss.')
          : say('概率太小，存成了 0，取负对数就得到无穷大。直接用分数算，损失仍是 1000。', 'The probability rounds down to zero, so its negative log is infinite. Computing the loss from the scores still gives 1000.')
      };
    }

    if (kind === 'slots') {
      const pool = step === 2 ? 'ABCDEFGHABCDEFGHABCDE' : 'ABCDEFGHI' + 'ABCDEFGH' + 'AIJJ';
      const limit = step === 0 ? 20 : 21;
      const counts = new Map();
      const kept = [];
      for (const [index, author] of Array.from(pool.slice(0, limit)).entries()) {
        const used = counts.get(author) || 0;
        if (used >= 2) continue;
        counts.set(author, used + 1);
        kept.push(index + 1);
      }
      return {
        title: say('每位作者最多两篇，最后四个位置怎么排？', 'Two posts per author. Which ranks fill the last four slots?'),
        filled: kept.length,
        options: [say('留 20 篇', 'Keep 20'), say('留 21 篇', 'Keep 21'), say('只剩 8 位作者', '8 authors')],
        cells: [17, 18, 19, 20].map(slot => {
          const rank = kept[slot - 1];
          return [say('位置 ' + slot, 'Slot ' + slot), rank ? say('第' + rank + '名', '#' + rank) : '—', rank ? (rank === slot ? '' : 'on') : 'warn'];
        }),
        result: kept.length + ' / 20 · ' + [
          say('第 18 名是同一作者的第三篇。往前挪完，最后一格空了。', 'Rank 18 is a third post by one author. Moving the others up leaves one gap.'),
          say('跳过第 18 名，第 21 名刚好补上最后一格。', 'Skip rank 18. Rank 21 fills the last slot.'),
          say('还是留了 21 篇，但 8 位作者最多只能填 16 格。', 'Still 21 candidates, but eight authors can fill at most 16 slots.')
        ][step]
      };
    }

    if (kind === 'time') {
      const snapshots = [
        {name: 'A', event: '09:50', ready: '09:51', count: 3},
        {name: 'B', event: '09:58', ready: '10:04', count: 7},
        {name: 'C', event: '10:02', ready: '10:02', count: 9}
      ];
      const times = ['10:00', '10:02', '10:04'];
      const time = times[step];
      const eligible = snapshots.filter(item => item.event <= time && item.ready <= time);
      const latest = eligible.reduce((left, right) => left.event > right.event ? left : right);
      return {
        title: say('换个时间刷新首页，系统能用哪一次的计数？', 'Refresh the feed at a different time. Which count can it use?'),
        options: times,
        cells: snapshots.map(item => [
          item.name + ' · ' + item.event, eligible.includes(item) ? item.count : say('未到', 'Pending'), item === latest ? 'on' : '',
          say(item.ready + ' 到达', 'Ready ' + item.ready)
        ]),
        result: latest.name + ' = ' + latest.count + ' · ' + [
          say('B 记录了 09:58 的行为，但 10:04 才到。', 'B records a 09:58 event but won’t arrive until 10:04.'),
          say('C 刚到，B 还在路上。', 'C has just arrived. B is still in transit.'),
          say('B 终于到了，可它记录的事件比 C 早。', 'B finally arrived, but its event predates C.')
        ][step]
      };
    }

    if (kind === 'ablation') {
      const modelFirst = step === 0;
      const middle = modelFirst ? 88 : 98;
      const delta = number => (number > 0 ? '+' : '−') + Math.abs(number);
      return {
        title: say('同样 100 次请求，多填满了 3 屏。是换模型的功劳吗？', 'Three more full feeds in 100 requests. Does the new ranker deserve the credit?'),
        options: [say('先换模型', 'Ranker first'), say('先多留一篇', 'Extra post first')],
        cells: [
          [say('旧模型', 'Old') + ' · 20', 94, ''],
          [modelFirst ? say('新模型', 'New') + ' · 20' : say('旧模型', 'Old') + ' · 21', middle, 'on'],
          [say('新模型', 'New') + ' · 21', 97, '']
        ],
        result: delta(middle - 94) + ' → ' + delta(97 - middle) + ' · ' + (modelFirst
          ? say('先少了 6 屏，多留一篇又补回 9 屏。', 'The new ranker loses six. Keeping one more post gains nine.')
          : say('先多了 4 屏，换模型又少了 1 屏。', 'The extra post gains four. The new ranker loses one.'))
      };
    }
    throw new RangeError('Unknown feed example');
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {feedCase};
  if (typeof document === 'undefined') return;
  const root = document.querySelector('[data-feed-case]');
  if (!root) return;
  const kind = root.dataset.feedCase;
  const chinese = document.documentElement.lang.startsWith('zh');
  const work = root.querySelector('.feed-case-work');
  const first = feedCase(kind, 0, chinese);
  const make = (tag, className, value) => {
    const node = document.createElement(tag);
    node.className = className;
    if (value !== undefined) node.textContent = value;
    return node;
  };
  const controls = make('div', 'feed-case-options');
  controls.setAttribute('role', 'group');
  controls.setAttribute('aria-label', first.title);
  const live = make('div', 'feed-case-live');
  live.setAttribute('aria-live', 'polite');
  live.setAttribute('aria-atomic', 'true');
  const row = make('div', 'feed-case-row');
  const result = make('div', 'feed-case-result');
  const slots = [];
  if (kind === 'slots') {
    const strip = make('div', 'feed-case-strip');
    strip.setAttribute('aria-hidden', 'true');
    for (let slot = 1; slot <= 20; slot++) {
      const block = make('span', '');
      strip.append(block);
      slots.push(block);
    }
    live.append(strip);
  }
  live.append(row, result);
  work.append(make('div', 'feed-case-title', first.title), controls, live);
  const cells = first.cells.map(([, , , detail]) => {
    const cell = make('div', 'feed-case-cell');
    cell.append(make('span', 'feed-case-label'), make('span', 'feed-case-value'));
    if (detail) cell.append(make('span', 'feed-case-label', detail));
    row.append(cell);
    return cell;
  });
  function render(step) {
    const state = feedCase(kind, step, chinese);
    slots.forEach((block, index) => block.classList.toggle('filled', index < state.filled));
    Array.from(controls.children).forEach((button, index) => button.setAttribute('aria-pressed', String(step === index)));
    state.cells.forEach(([label, value, tone], index) => {
      const cell = cells[index];
      cell.dataset.tone = tone;
      cell.firstElementChild.textContent = label;
      cell.children[1].textContent = value;
    });
    result.textContent = state.result;
  }
  first.options.forEach((option, index) => {
    const button = make('button', '', option);
    button.type = 'button';
    button.addEventListener('click', () => {
      render(index);
      history.replaceState({...history.state, feedCaseStep: index}, '');
    });
    controls.append(button);
  });
  const saved = history.state?.feedCaseStep;
  render(Number.isInteger(saved) && saved >= 0 && saved < first.options.length ? saved : 0);
  work.hidden = false;
  const anchor = root.querySelector('#feed-case');
  document.querySelector('.topbar .lang-btn')?.addEventListener('click', () => {
    if (location.hash !== '#feed-case') return;
    const top = anchor.getBoundingClientRect().top;
    history.replaceState({...history.state, feedCaseTop: top}, '');
  });
  window.addEventListener('pageshow', async event => {
    const top = history.state?.feedCaseTop;
    if (!Number.isFinite(top) || top < 0 || top >= innerHeight || location.hash !== '#feed-case') return;
    if (!event.persisted && performance.getEntriesByType('navigation')[0]?.type !== 'back_forward') return;
    // Only once: on a later return, after the reader has scrolled on, the browser's position stands.
    history.replaceState({...history.state, feedCaseTop: null}, '');
    const align = () => {
      if (location.hash !== '#feed-case') return;
      const shift = anchor.getBoundingClientRect().top - top;
      if (Math.abs(shift) > 1) window.scrollBy({top: shift, behavior: 'instant'});
    };
    // The page above can still change height after the browser restores the scroll position: on phones,
    // mobile-reading.js widens tables, so a browser that restored the plain offset can show the case
    // hundreds of pixels away. Keep it in place while that settles, until the reader scrolls or taps.
    if (typeof ResizeObserver !== 'undefined') {
      const changes = new ResizeObserver(align);
      const listeners = new AbortController();
      const stop = () => {
        changes.disconnect();
        listeners.abort();
      };
      changes.observe(root.closest('article') || root.closest('.article-body') || document.body);
      for (const type of ['pointerdown', 'wheel', 'keydown', 'touchstart', 'pagehide']) {
        window.addEventListener(type, stop, {signal: listeners.signal, passive: true});
      }
      setTimeout(stop, 1800);
      return;
    }
    await document.fonts.ready;
    requestAnimationFrame(align);
  });
})();
