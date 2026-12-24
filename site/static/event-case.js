(() => {
  'use strict';

  function eventCase(kind, step, chinese) {
    const say = (zh, en) => chinese ? zh : en;
    const days = say(['周五', '周四', '周三'], ['Fri', 'Thu', 'Wed']);
    const answer = say(['周四', '18', '点'], ['Thu', '6', 'pm']);
    const from = (labels, values, total) => values.map((value, index) => [labels[index], value, value / total]);
    const percent = fraction => Number((100 * fraction).toFixed(1)) + '%';

    if (kind === 'notice') {
      const selected = [0, 2, 1][step];
      return {
        title: say('中午 12 点，只能给助手看一条通知。选哪条？', 'At noon, which one notice should reach the assistant?'),
        options: say(['按搜索排名', '按版本号', '按生效时间'], ['Top hit', 'Highest version', 'In force']),
        rows: say(['已失效', '正生效', '14:00 生效'], ['Expired', 'Current', 'From 2 pm']).map((status, index) =>
          ['v' + (index + 1) + ' · ' + (index === 1 ? answer.join(' ') : days[index]), status, null, selected === index]),
        result: [
          say('助手读到周五。第二版虽然搜到了，却没挤进提示词。', 'The assistant sees Friday. Search found v2, but the prompt left it out.'),
          say('助手读到周三。第三版已经发布，离生效还有两小时。', 'The assistant sees Wednesday. Version 3 won’t take effect for two more hours.'),
          say('该引用第二版：周四 18 点。把这段原文和版本号一起记进日志。', 'Cite v2: Thursday at 6 pm. Log both the passage and its version.')
        ][step]
      };
    }

    if (kind === 'values') {
      const weights = [1, 3, 1, 1, 1, 1, 0, 0, 0];
      const changed = [[2], [7], [1, 2, 3, 4, 5, 6]][step];
      const change = changed.reduce((sum, position) => sum + weights[position - 1], 0);
      return {
        title: say('第 6 格要猜「周四」。改哪个位置的 V，会影响这一行？', 'Row 6 predicts “Thu”. Which values can change its output?'),
        options: say(['② 通知里', '⑦ 答案里', '前六格都加'], ['2 · Notice', '7 · Answer', 'All six']),
        caption: say('给选中位置的同一分量加 8。下方是第 6 行的权重，斜线表示已遮住。', 'Add 8 to one coordinate at each selected position. Stripes mark positions masked in row 6.'),
        tiles: weights.map((weight, index) => [String(index + 1), weight + '/8', changed.includes(index + 1), !weight]),
        rows: [[say('输出变化', 'Output change'), '+' + change, change / 8]],
        result: [
          say('第 2 格拿到 3/8 的权重，所以输出多了 3。', 'The prompt’s “Thu” has weight 3/8, so the output increases by 3.'),
          say('第 7 格写的也是「周四」，但权重是 0。怎么改它都不影响第 6 行。', 'The second “Thu” has zero weight. No change to that value can affect row 6.'),
          say('可见权重加起来是 1。每个值都加 8，加权平均也多 8。', 'Visible weights sum to 1. Add 8 to every visible value and the weighted average rises by 8.')
        ][step]
      };
    }

    if (kind === 'targets') {
      const targets = [...answer, 'EOS'];
      const probabilities = [0.5, 0.25, 0.5, 0.5];
      const indices = [[0, 1, 2], [1, 2], [0, 1, 2, 3]][step];
      const losses = indices.map(index => -Math.log(probabilities[index]));
      const mean = losses.reduce((sum, loss) => sum + loss, 0) / losses.length;
      return {
        title: say('只给「周四 18 点」打分，该保留哪些输出？', 'To score “Thu 6 pm”, which outputs do we keep?'),
        options: say(['只算回答', '删掉第 6 行', '再算 EOS'], ['Reply only', 'Drop row 6', 'Add EOS']),
        caption: say('输出位置 → 目标词 · 每项交叉熵', 'Output position → target · loss per token'),
        rows: indices.map((index, order) => [(6 + index) + ' → ' + targets[index], losses[order].toFixed(3), losses[order] / Math.log(4)]),
        result: say('平均 ', 'Mean ') + mean.toFixed(3) + ' · ' + [
          say('第 6 行读到「答：」，用它猜第 7 格的「周四」。', 'Row 6 reads “answer:” and predicts “Thu” at position 7.'),
          say('漏掉了「周四」。只剩两项，连平均时的分母也变了。', '“Thu” has lost its training signal. Only two terms remain in the mean.'),
          say('假设结束符的概率是 0.5。第 9 行读完「点」，再预测何时停。', 'Assume P(EOS) = 0.5. After reading “pm”, row 9 learns to stop.')
        ][step]
      };
    }

    if (kind === 'cutoff') {
      const thresholds = [0.78, 0.80, 0.99];
      const weights = [36, 9, 1];
      const cutoff = thresholds[step] * 46;
      let sum = 0;
      const retained = weights.map(weight => {
        if (sum >= cutoff) return 0;
        sum += weight;
        return weight;
      });
      return {
        title: say('正确答案是周四。调 top-p，它还有机会被选中吗？', 'Thursday is right. Can it survive the top-p cutoff?'),
        options: thresholds.map(value => value.toFixed(2)),
        caption: say('T = 0.5，权重 36 : 9 : 1。下图是截断后的概率。', 'T = 0.5, weights 36 : 9 : 1. Probabilities after filtering:'),
        rows: days.map((day, index) => [day, percent(retained[index] / sum), retained[index] / sum]),
        result: [
          say('周五独占 36/46，已经超过 0.78。周四被截掉了。', 'Friday alone has 36/46, enough to clear 0.78. Thursday is out.'),
          say('周五单独不够。加上周四，周四分到 9/45。', 'Friday falls short. Include Thursday and its share becomes 9/45.'),
          say('周三也进来了，分母从 45 变成 46。周四的机会反而小了一点。', 'Wednesday joins too. With 46 instead of 45 in the denominator, Thursday loses a little probability.')
        ][step]
      };
    }

    if (kind === 'preference') {
      const shares = [[20, 20, 60], [15, 5, 80], [45, 15, 40]][step];
      const ratio = shares[0] / shares[1];
      return {
        title: say('DPO 损失更小，助手就更常答对吗？', 'Does a lower DPO loss mean more correct answers?'),
        options: say(['参考模型', '模型 A', '模型 B'], ['Reference', 'Policy A', 'Policy B']),
        caption: say('审核员选了「周四 18 点」，没选「周五」。参考模型给两者的概率相同，β = 1。', 'The reviewer prefers Thu 6 pm to Fri. The reference gives them equal probability. β = 1.'),
        rows: from([answer.join(' '), days[0], say('其他回答', 'Other')], shares, 100).map(([label, value, fraction]) => [label, value + '%', fraction]),
        result: 'DPO ' + Math.log1p(1 / ratio).toFixed(3) + ' · ' + [
          say('两条回答各占 20%，概率比是 1。', 'Both replies get 20%, so their probability ratio is 1.'),
          say('正确答案从 20% 降到 15%，但周五只剩 5%。两者之比升到了 3。', 'The correct answer falls to 15%, but Friday drops to 5%. The ratio rises to 3.'),
          say('同样是 3 : 1，损失和 A 相同，完整答对的概率却是 A 的三倍。', 'Same 3 : 1 ratio and loss as A, yet the complete answer is three times as likely.')
        ][step]
      };
    }

    if (kind === 'replay') {
      const lost = [0, 12, 13][step];
      const total = 55 - lost + 12;
      return {
        title: say('原先答对 55 道。补回 12 道，就一定能过 67 道？', '55 of 100 passed. Does fixing 12 guarantee 67 passes?'),
        options: say(['没退步', '丢 12 道', '丢 13 道'], ['No losses', 'Lose 12', 'Lose 13']),
        rows: from(say(['原来答对', '仍然答对', '加上救回的'], ['Before', 'Still right', 'With fixes']), [55, 55 - lost, total], 100),
        result: '55 − ' + lost + ' + 12 = ' + total + ' · ' + [
          say('只给原先漏检的题补证据，其余不动。', 'Supply evidence only for retrieval misses. Leave the rest untouched.'),
          say('总分没变，但有 24 道题的结果变了。', 'Same total, but 24 questions changed sides.'),
          say('多丢了一道。按题号找出这 13 道，查清原来的证据去了哪里。', 'One fewer pass overall. Find the 13 regressions by ID and trace their evidence.')
        ][step]
      };
    }

    if (kind === 'pairs') {
      const lengths = step === 2 ? [6, 7, 8, 9] : [6, 7, 8];
      const counts = lengths.map((length, index) => index === 0 || step === 1 ? length * (length + 1) / 2 : length);
      return {
        title: say('六格输入，三个词的回答。一个注意力头要算多少对 Q 和 K？', 'Six prompt tokens, three output tokens. How many visible pairs per head?'),
        options: say(['用缓存', '每轮重算', '缓存 + EOS'], ['Use KV', 'Recompute', 'KV + EOS']),
        caption: say('每行是一次前向计算。左边是选出的词，右边只数没被遮住的配对。', 'Each pass: token sampled and number of visible query–key pairs.'),
        rows: from([...answer, 'EOS'], counts, 36),
        result: counts.join(' + ') + ' = ' + counts.reduce((sum, value) => sum + value, 0) + ' · ' + [
          say('读回「18」选出「点」就停，缓存到第 8 格。', 'Read “6”, emit “pm” and stop. Eight positions are cached.'),
          say('每轮把整个前缀重新读一遍，最后一轮光自己就有 36 对。', 'Reread the entire prefix on each pass. The last pass alone has 36 pairs.'),
          say('得再读回「点」才能预测结束符。此时缓存有 9 格。', 'Read “pm” back to predict EOS. Now nine positions are cached.')
        ][step]
      };
    }

    if (kind === 'blocks') {
      const heads = step === 2 ? 32 : 8;
      const blockBytes = 16 * 2 * 32 * heads * 128 * 2;
      const pool = 10 * 1024 ** 3 / blockBytes;
      const perRequest = Math.ceil((4096 + Number(step === 1)) / 16);
      const limit = Math.floor(pool / perRequest);
      return {
        title: say('10 GiB 的 KV 空间，能同时放几份活动手册？', 'How many handbooks fit in 10 GiB of KV space?'),
        options: say(['GQA', '多留一格', '换成 MHA'], ['GQA', 'GQA + 1', 'MHA']),
        caption: say('每份已缓存 4096 格，每块 16 格。', '4,096 positions per handbook, 16 per block.'),
        tiles: Array.from({length: 20}, (_, index) => ['', '', index < limit, index >= limit]),
        rows: [[say('总块数', 'Blocks'), pool], [say('每份用块', 'Per request'), perRequest], [say('可放请求', 'Requests'), limit]],
        result: [
          say('每块 2 MiB。20 份刚好用完，下一格却没地方写。', 'Each block takes 2 MiB. Twenty fit, but no space remains for another position.'),
          say('每份只多留一格，也得多算一整块。第 20 份放不下了。', 'One extra position per request costs a whole extra block. The twentieth no longer fits.'),
          say('KV 头从 8 个变成 32 个。每块 8 MiB，不留余量也只能放 5 份。', 'Going from 8 to 32 KV heads means 8 MiB per block. Only five fit even without headroom.')
        ][step]
      };
    }

    if (kind === 'queue') {
      const active = [1, 2, 2][step];
      let remaining = step === 2 ? 8 : 6;
      const rounds = [];
      while (remaining > 0) {
        const busy = rounds.length < 2 ? active : 0;
        const used = Math.min(4 - busy, remaining);
        const slots = ['A', 'C'].slice(0, busy).concat(Array(used).fill('B'));
        rounds.push(Array.from({length: 4}, (_, index) => slots[index] || '·'));
        remaining -= used;
      }
      return {
        title: say('每轮四格，B 第几轮能看到首词？', 'Four slots per round. When does B get its first token?'),
        options: say(['只有 A、B', '再来一位 C', 'B 加两格'], ['A and B', 'Add C', 'Extend B']),
        caption: say('B 的输入原有六格。A 和 C 一旦在场，各占两轮，每轮一格。', 'B starts with six input tokens. A and C each use one slot per round for two rounds when present.'),
        rounds,
        result: say('第 ' + rounds.length + ' 轮 · ', 'Round ' + rounds.length + ' · ') + [
          say('A 每轮用一格。B 分两轮读完 3 + 3。', 'A uses one slot per round. B reads 3 + 3.'),
          say('前两轮 B 只读了四格，第三轮还得读两格。', 'B reads only four positions in two rounds and needs two more in round three.'),
          say('A 和 C 都结束了。B 能独占最后四格，2 + 2 + 4 正好。', 'A and C are done by round three. B gets all four slots: 2 + 2 + 4.')
        ][step]
      };
    }

    if (kind === 'reuse') {
      const original = say(['通知', '周四', '18', '点', '问甲', '答'], ['Note', 'Thu', '6', 'pm', 'Q1', 'A:']);
      const incoming = original.slice();
      incoming[4] = say('问乙', 'Q2');
      if (step === 1) incoming[2] = say('17', '5');
      if (step === 2) incoming[1] = days[2];
      const match = incoming.findIndex((value, index) => value !== original[index]);
      const reused = 2 * Math.floor(match / 2);
      return {
        title: say('B 换了问题。A 读过的通知，还能复用几格？', 'B asks a different question. How much of A’s notice can we reuse?'),
        options: say(['原通知', '改成 17 点', '改成周三'], ['Same notice', '5 pm', 'Wednesday']),
        caption: say('上排是 A，下排是 B。每两格一块，着色的部分可以复用。', 'A above, B below. Each block holds two tokens. Shading marks reusable blocks.'),
        tiles: incoming.map((token, index) => [original[index], token, index < reused, false]),
        rows: [[say('复用', 'Reused'), reused, reused / 6], [say('还要读', 'Unread'), 6 - reused, (6 - reused) / 6]],
        result: [
          say('前四格都一样。B 只要读两格，第一轮还能让 A 接着说。', 'Four positions match. B only needs two slots, leaving room for A in round one.'),
          say('第二块从时刻起就不同了。B 要读四格，和 A 一轮排不下。', 'The hour breaks block two. B needs four slots and can’t share one round with A.'),
          say('只有第一格连续相同，凑不成一块。后面的「18 点」也得重算。', 'Only the first token matches before the change. Even the unchanged “6 pm” must be recomputed.')
        ][step]
      };
    }

    if (kind === 'clock') {
      const emitted = [140, 160, 200];
      const times = emitted.map(time => step === 0 ? time : 6 + (step === 1 ? time : emitted[2]) + 10);
      return {
        title: say('用户什么时候才看见「周四」？', 'When does the reader actually see “Thu”?'),
        options: say(['引擎发出', '收到就显示', '整句显示'], ['Server', 'Stream', 'Buffer all']),
        caption: say('引擎从入队起算，手机从发起请求起算。单位：ms。', 'Milliseconds from queue entry on the server or request start on the phone.'),
        rows: from(answer, times, 216),
        result: [
          say('排队 80 ms，预填充和采样 60 ms。首词共等 140 ms。', '80 ms in the queue plus 60 ms to prefill and sample. First token: 140 ms.'),
          say('入队前 6 ms，传输 10 ms。首词晚了 16 ms，两段间隔还是 20 和 40 ms。', 'Add 6 ms before queueing and 10 ms in transit. First token: 156 ms. The gaps stay at 20 and 40 ms.'),
          say('手机等最后一个词到了才显示整句。引擎没变，用户却又多等了 60 ms。', 'All three appear together. Same engine, 60 ms longer before the first visible word.')
        ][step]
      };
    }

    if (kind === 'goodput') {
      const rescued = [0, 8, 9][step];
      const passed = 80 + rescued;
      return {
        title: say('新版做完 98 条，旧版 94 条。用户拿到的合格答案更多吗？', '98 completions instead of 94. Did more users get a correct answer on time?'),
        options: say(['原结果', '救回 8 条', '救回 9 条'], ['As measured', 'Fix 8', 'Fix 9']),
        caption: say('10 秒内回放 100 条。只改已答完、但因错误或太慢没达标的回答。', '100 requests in 10 seconds. Fix only completed replies that were wrong or late.'),
        rows: from(say(['旧版达标', '新版达标', '答完未达标'], ['Old passes', 'New passes', 'Late / wrong']), [88, passed, 98 - passed], 100),
        result: say('新版每秒有 ', 'New goodput: ') + (passed / 10).toFixed(1) + say(' 条达标，', ' req/s. ') +
          say(['比旧版少 0.8。', '正好追平旧版。', '比旧版多 0.1。'], ['Down 0.8.', 'A tie.', 'Up 0.1.'])[step] +
          say('另有 2 条没做完。', ' Two more requests didn’t finish.')
      };
    }
    throw new RangeError('Unknown event case');
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {eventCase};
  if (typeof document === 'undefined') return;
  const root = document.querySelector('[data-event-case], [data-timetable-case]');
  if (!root) return;
  const timetable = root.dataset.timetableCase && window.TimetableCase;
  const kind = root.dataset.timetableCase || root.dataset.eventCase;
  const chinese = document.documentElement.lang.startsWith('zh');
  const describe = index => (timetable ? timetable.describe : eventCase)(kind, index, chinese);
  const make = (tag, className, value) => {
    const node = document.createElement(tag);
    node.className = className;
    if (value !== undefined) node.textContent = value;
    return node;
  };
  const work = root.querySelector('.feed-case-work');
  const anchor = root.querySelector('[data-language-landmark]');
  const fragment = '#' + anchor.id;
  const initial = describe(0);
  const controls = make('div', 'feed-case-options');
  controls.setAttribute('role', 'group');
  controls.setAttribute('aria-label', initial.title);
  const live = make('div', 'event-live');
  live.setAttribute('aria-live', 'polite');
  live.setAttribute('aria-atomic', 'true');
  work.append(make('div', 'feed-case-title', initial.title), controls);

  function paint(index) {
    const state = describe(index);
    Array.from(controls.children).forEach((button, position) => button.setAttribute('aria-pressed', String(position === index)));
    const chart = make('div', 'event-chart');
    if (timetable) timetable.draw(chart, state, make);
    if (state.tiles) {
      const strip = make('div', 'event-tiles');
      if (kind === 'blocks') strip.setAttribute('aria-hidden', 'true');
      state.tiles.forEach(([label, text, selected, hidden]) => {
        const tile = make('span', 'event-tile');
        tile.classList.toggle('selected', selected);
        tile.classList.toggle('masked', hidden);
        tile.append(make('span', '', label), make('span', '', text));
        strip.append(tile);
      });
      chart.append(strip);
    }
    state.rounds?.forEach((slots, round) => {
      const line = make('div', 'event-round');
      line.append(make('span', '', chinese ? '第 ' + (round + 1) + ' 轮' : 'Round ' + (round + 1)));
      for (const token of slots) line.append(make('span', token === 'B' ? 'selected' : '', token));
      chart.append(line);
    });
    state.rows?.forEach(([label, value, fraction, selected]) => {
      const row = make('div', 'event-row');
      row.append(make('span', '', label));
      if (Number.isFinite(fraction)) {
        const bar = make('span', 'event-bar');
        bar.style.setProperty('--fill', (fraction * 100) + '%');
        row.append(bar);
      }
      if (selected) row.classList.add('selected');
      row.append(make('span', 'event-value', value));
      chart.append(row);
    });
    live.replaceChildren(chart, make('div', 'feed-case-result', state.result));
  }

  initial.options.forEach((label, index) => {
    const button = make('button', '', label);
    button.type = 'button';
    button.addEventListener('click', () => {
      paint(index);
      history.replaceState({...history.state, eventStep: index}, '');
    });
    controls.append(button);
  });
  if (initial.caption) work.append(make('div', 'event-caption', initial.caption));
  work.append(live);
  const url = new URL(location.href);
  const saved = url.hash === fragment && url.searchParams.has('eventStep')
    ? Number(url.searchParams.get('eventStep')) : history.state?.eventStep;
  const step = Number.isInteger(saved) && saved >= 0 && saved < initial.options.length ? saved : 0;
  if (url.hash === fragment && url.searchParams.has('eventStep')) {
    url.searchParams.delete('eventStep');
    history.replaceState({...history.state, eventStep: step}, '', url);
  }
  paint(step);
  work.hidden = false;

  document.addEventListener('click', event => {
    if (timetable && event.target.closest('.feed-case-foot a') && location.hash === fragment && !event.defaultPrevented) {
      history.replaceState({...history.state, eventTop: anchor.getBoundingClientRect().top}, '');
    }
    const switcher = event.target.closest('.topbar .lang-btn');
    if (!switcher || switcher.hash !== fragment || event.defaultPrevented) return;
    const top = anchor.getBoundingClientRect().top;
    history.replaceState({...history.state, eventTop: top}, '');
    const target = new URL(switcher.href);
    const original = switcher.href;
    target.searchParams.set('eventStep', history.state.eventStep || 0);
    switcher.href = target.href;
    setTimeout(() => { if (switcher.href === target.href) switcher.href = original; }, 0);
  });
  window.addEventListener('pageshow', async event => {
    const top = history.state?.eventTop;
    if (!Number.isFinite(top) || top < 0 || top >= innerHeight || location.hash !== fragment) return;
    if (!event.persisted && performance.getEntriesByType('navigation')[0]?.type !== 'back_forward') return;
    // Only once: on a later return, after the reader has scrolled on, the browser's position stands.
    history.replaceState({...history.state, eventTop: null}, '');
    const align = () => {
      if (location.hash !== fragment) return;
      const shift = anchor.getBoundingClientRect().top - top;
      if (Math.abs(shift) > 1) window.scrollBy({top: shift, behavior: 'instant'});
    };
    // The page above can still change height after the browser restores the scroll position: on phones,
    // mobile-reading.js widens tables, so a browser that restored the plain offset can show the exercise
    // hundreds of pixels away. Keep it in place while that settles, until the reader scrolls or taps.
    if (typeof ResizeObserver !== 'undefined') {
      const changes = new ResizeObserver(align);
      const listeners = new AbortController();
      const stop = () => {
        changes.disconnect();
        listeners.abort();
      };
      changes.observe(root.closest('article') || root.closest('.article-body'));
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
