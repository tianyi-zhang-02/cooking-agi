(() => {
  'use strict';

  const first = '06:10';
  const original = '22:40';
  const revised = '23:10';

  function timetable(version) {
    const last = version === 0 ? original : version === 3 ? null : revised;
    const rows = [{last: false, time: first}, {last: true, time: last}];
    return version === 2 ? rows.reverse() : rows;
  }

  function describe(kind, step, chinese) {
    const say = (zh, en) => chinese ? zh : en;
    if (kind === 'pixel') {
      const column = [160, 175, 176][step];
      const patchColumn = Math.floor(column / 16);
      const patch = 7 * 14 + patchColumn;
      return {
        title: say('把 22:40 里的一笔往右挪，什么时候会碰到下一块？', 'How far can a stroke in 22:40 move before it crosses into the next patch?'),
        options: say(['第 160 列', '第 175 列', '第 176 列'], ['Col 160', 'Col 175', 'Col 176']),
        caption: say('整张图分成 14 × 14 块。固定在第 112 行，下面放大了相邻两块，每小格是一个像素。编号从 0 开始。', 'The photo has 14 × 14 patches. The strip below zooms in on pixel row 112 across two patches. Count from zero.'),
        location: say('图块坐标', 'Patch coordinates') + ' (7, ' + patchColumn + ')',
        column, patch, formula: '7 × 14 + ' + patchColumn + ' = ' + patch,
        result: [
          say('160 ÷ 16 = 10，刚好是第 108 块的左边缘。试试往右挪 15 格。', '160 ÷ 16 = 10. We’re at the left edge of patch 108. Move 15 pixels right.'),
          say('175 ÷ 16 取整还是 10。笔画到了最右边，块编号没变。', '175 ÷ 16 still rounds down to 10. We’re at the right edge of the same patch.'),
          say('再往右一个像素，176 ÷ 16 = 11。这一笔进了 109，数字的左半边可能还在 108。', 'One more pixel: 176 ÷ 16 = 11. The stroke enters 109, even if part of the digit stays in 108.')
        ][step]
      };
    }
    if (kind === 'album') {
      const logits = [[2, 0], [2, 1], [2, 0, 2]][step];
      const weights = logits.map(score => Math.exp(score));
      const total = weights.reduce((sum, value) => sum + value, 0);
      const names = say(['周末表', '线路图', '工作日表'], ['Weekend', 'Map', 'Weekday']);
      const shares = weights.map(value => value / total);
      return {
        title: say('搜「周末列车时刻表」，周末那张一直得 2 分。它的占比呢？', 'Search for “weekend timetable.” The right photo still scores 2. Does its share change?'),
        options: say(['两张图', '地图加 1 分', '加工作日表'], ['Two photos', 'Map +1', 'Add weekday']),
        caption: say('每次从原来的两张图出发。左边是打分，右边是 softmax 分给它的份额。', 'Start from the original pair each time. Logits on the left, softmax shares on the right.'),
        shares,
        rows: shares.map((share, index) => [names[index] + ' · ' + logits[index], (share * 100).toFixed(1) + '%', share, index === 0]),
        result: [
          say('周末表排第一。线路图是 0 分，也会分走一部分，因为 exp(0) = 1。', 'The weekend photo wins. Even a logit of zero gives the map some weight: exp(0) = 1.'),
          say('第一名没换，差距却小了。只看排第几，会漏掉这次变化。', 'Same winner, smaller margin. Checking only the rank would miss the change.'),
          say('两张表并列。周末表的占比掉到一半以下，照片本身一点没变。', 'The two timetables tie. The weekend photo gets less than half the total without changing at all.')
        ][step]
      };
    }
    if (kind === 'rows') {
      const board = timetable(step);
      const answer = board.find(row => row.last).time;
      const bottom = board[1].time;
      return {
        title: say('问「末班车几点开？」只读最下面一行，能蒙对几次？', 'When’s the last train? How far can we get just reading the bottom row?'),
        options: say(['原图', '末班改点', '上下对调'], ['Original', 'New time', 'Swap rows']),
        caption: say('首班始终是 06:10。第三张只把第二张的两行对调，时间跟着行名走。', 'The first train always leaves at 06:10. In the third photo, move each label with its time.'),
        board, answer, bottom,
        names: say(['首班', '末班'], ['First', 'Last']),
        heading: say('周末发车时间', 'Weekend departures'),
        shortcut: say('只读下排', 'Bottom row'),
        expected: say('按行名读', 'Read the label'),
        result: [
          say('两种读法都答 22:40。只凭这一张，分不出它到底在看什么。', 'Both rules say 22:40. One correct answer can’t tell us which rule the reader used.'),
          say('两种读法都跟着改成 23:10。它读到了新数字，可它认识「末班」吗？', 'Both switch to 23:10. The reader noticed the new digits, but did it read “Last”?'),
          say('现在下排是首班。还报 06:10 的话，数字读对了，行选错了。', 'Now the bottom row is the first train. An answer of 06:10 gets the digits right and the row wrong.')
        ][step]
      };
    }
    if (kind === 'label') {
      const target = [0, null, 1][step];
      const logit = 2;
      const gradient = target === null ? 0 : 1 / (1 + Math.exp(-logit)) - target;
      const loss = target === null ? 0 : Math.log1p(Math.exp(logit)) - target * logit;
      return {
        title: say('同一张周末表拍了两次。第二张也得 2 分，该怎么标？', 'Two photos of the same weekend board. How should we label the second match?'),
        options: say(['误标为负', '暂时跳过', '也算正例'], ['Negative', 'Skip pair', 'Positive']),
        caption: say('搜的是「周末列车时刻表」。只算第二张图和这句话，看梯度下降会把分数往哪边推。', 'The query is “weekend timetable.” Hold the second photo’s score at 2. Which way does gradient descent push it?'),
        gradient, loss,
        directions: say(['压低', '提高'], ['Lower', 'Raise']),
        stats: [[say('单对损失', 'Pair loss'), loss.toFixed(3)], [say('对分数的导数', 'Derivative'), (gradient > 0 ? '+' : '') + gradient.toFixed(3)]],
        result: [
          say('照片明明符合查询，却被当成了错配。它越像，训练时受到的惩罚越大。', 'The photo matches, yet the label penalizes it. A higher score only makes the penalty larger.'),
          say('这对不计入损失。其他配对仍会更新同一套编码器。', 'This pair contributes nothing. Other pairs still update the same encoders.'),
          say('方向反过来了。它已经得了较高的分数，所以往上推的力道小一些。', 'The direction flips. The score is already high, so the upward push is smaller.')
        ][step]
      };
    }
    if (kind === 'prefix') {
      const visual = [196, 64, 32][step];
      const length = visual + 20;
      const square = length ** 2;
      return {
        title: say('把这张表交给语言模型，要算多大的注意力矩阵？', 'How big is the attention matrix when the reader gets this photo?'),
        options: say(['全部图块', '64 个查询', '32 个查询'], ['All patches', '64 queries', '32 queries']),
        caption: say('原图有 196 块，文字占 20 个位置。方阵的边长是传给语言模型的图文总长度。', 'Start with 196 patches and 20 text tokens. Each side of the square spans the whole prefix sent to the language model.'),
        visual, length, square,
        reference: say('原长 216', 'Full: 216'),
        shape: visual + ' + 20 = ' + length,
        count: length + '² = ' + square.toLocaleString('en-US'),
        result: [
          say('196 个图块各传一个向量。只改向量的宽度，方阵还是这么大。', 'Send one vector per patch. Changing the width of each vector won’t shrink this square.'),
          say('64 个查询汇总 196 块。文字仍占 20 个位置，边长是 84，不是 64。', '64 queries summarize 196 patches. The text still takes 20 positions, so each side is 84, not 64.'),
          say('这里数的是分数矩阵的格子。光看格子少了多少，猜不出末班时间还能不能读对。', 'The square has shrunk. It can’t tell us whether the reader can still make out the last departure.')
        ][step]
      };
    }
    if (kind === 'check') {
      const unknown = say('看不清', 'Unclear');
      const tests = say(['原图', '末班改点', '上下对调', '遮住时间'], ['Original', 'New time', 'Swap rows', 'Hidden']);
      const cases = tests.map((name, index) => {
        const board = timetable(index);
        const last = board.find(row => row.last).time;
        const expected = last ?? unknown;
        const guess = [board[1].time ?? unknown, last ?? original, expected][step];
        return {name, expected, guess, correct: guess === expected};
      });
      const score = cases.filter(item => item.correct).length;
      return {
        title: say('同样问四次末班时间。两份 75% 的答卷，错在同一题吗？', 'Four photos, one question. Do two scores of 75% hide different mistakes?'),
        options: say(['只读下排', '看不清就猜', '按行名读'], ['Bottom row', 'Guess if hidden', 'Label + abstain']),
        caption: say('每次只给一张图，问末班时间。最后一张遮住了时间。以下是模拟答卷。', 'Ask for the last train in each photo. The time is covered in the fourth. These are simulated answers.'),
        cases, score, headers: [say('照片', 'Photo'), say('正确答案', 'Target'), say('助手回答', 'Reply'), score + '/4'],
        result: [
          say('换行那题读成了首班。补一对时间不变、行序不同的图，检查它会不会跟着行名找。', 'It reads the first train after the swap. Add pairs with the same times in different row orders.'),
          say('这次看得见的三题都对，遮住时间却猜了 22:40。该补的是证据不足的例子。', 'All visible times are right. It guesses 22:40 under the cover. Add examples with missing evidence.'),
          say('这一组过了。换个车站、换种排版，再测一次，别拿四题的成绩估计线上准确率。', 'This set passes. Try new stations and layouts before estimating accuracy in use.')
        ][step]
      };
    }
    throw new RangeError('Unknown timetable exercise');
  }

  function draw(chart, state, make) {
    const pair = (label, value) => {
      const item = make('div', 'rail-pair');
      item.append(make('span', '', label), make('b', '', value));
      return item;
    };
    if (state.patch !== undefined) {
      const overview = make('div', 'rail-overview');
      const grid = make('div', 'rail-grid');
      grid.setAttribute('aria-hidden', 'true');
      const spot = make('span', '');
      spot.style.gridColumn = state.patch % 14 + 1;
      grid.append(spot);
      const math = make('div', 'rail-math');
      math.append(make('span', '', state.location), make('b', 'rail-formula', state.formula));
      overview.append(grid, math);
      const strip = make('div', 'rail-strip');
      strip.setAttribute('aria-hidden', 'true');
      for (const start of [160, 176]) {
        const patch = make('div', 'rail-patch');
        const cells = make('div', 'rail-pixels');
        for (let column = start; column < start + 16; column++) {
          cells.append(make('span', column === state.column ? 'marked' : ''));
        }
        const labels = make('div', 'rail-scale');
        labels.append(make('span', '', start), make('span', '', start + 15));
        patch.append(make('b', '', start === 160 ? 108 : 109), cells, labels);
        strip.append(patch);
      }
      chart.append(overview, strip);
    }
    if (state.board) {
      const board = make('div', 'rail-board');
      board.append(make('div', 'rail-heading', state.heading));
      for (const row of state.board) {
        const line = pair(state.names[Number(row.last)], row.time);
        if (row.last) line.classList.add('rail-last');
        board.append(line);
      }
      const answers = make('div', 'rail-results');
      answers.append(pair(state.shortcut, state.bottom), pair(state.expected, state.answer));
      chart.append(board, answers);
    }
    if (state.stats) {
      const meter = make('div', 'rail-gradient');
      const scale = make('div', 'rail-scale');
      scale.append(...state.directions.map(name => make('span', '', name)));
      const fill = make('span', state.gradient > 0 ? 'lower' : 'raise');
      fill.style.width = Math.abs(state.gradient) * 50 + '%';
      meter.append(fill);
      const stats = make('div', 'rail-results');
      stats.append(...state.stats.map(([name, value]) => pair(name, value)));
      chart.append(scale, meter, stats);
    }
    if (state.square) {
      const frame = make('div', 'rail-frame');
      const square = make('div', 'rail-square');
      square.style.width = state.length / 216 * 100 + '%';
      frame.append(square);
      const math = make('div', 'rail-math');
      math.append(make('span', '', state.reference), make('b', '', state.shape), make('b', '', state.count));
      const figure = make('div', 'rail-figure');
      figure.append(frame, math);
      chart.append(figure);
    }
    if (state.cases) {
      const table = make('table', 'rail-paper');
      const head = table.createTHead().insertRow();
      for (const header of state.headers) head.append(make('th', '', header));
      const body = table.createTBody();
      for (const item of state.cases) {
        const row = body.insertRow();
        if (!item.correct) row.className = 'rail-miss';
        row.append(make('th', '', item.name), make('td', '', item.expected), make('td', '', item.guess),
          make('td', '', item.correct ? '✓' : '×'));
      }
      chart.append(table);
    }
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {describe};
  if (typeof window !== 'undefined') window.TimetableCase = {describe, draw};
})();
