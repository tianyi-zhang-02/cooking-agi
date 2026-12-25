(() => {
  'use strict';
  const english = document.documentElement.lang.startsWith('en');
  const say = (zh, en) => english ? en : zh;
  const decimal = value => String(Number(value.toFixed(3))).replace('-', '−');
  function element(tag, style, ...children) {
    const node = document.createElement(tag);
    node.className = style;
    node.append(...children);
    return node;
  }
  const box = (style, ...children) => element('div', style, ...children);
  const label = (style, text) => element('span', style, text);
  function guide(pose, name, ...message) {
    const portrait = label('plot-portrait ' + pose, '');
    portrait.setAttribute('role', 'img');
    portrait.setAttribute('aria-label', name);
    portrait.title = name;
    return box('plot-readout plot-guide', portrait, box('', ...message));
  }
  function wires(edges) {
    const namespace = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(namespace, 'svg');
    svg.setAttribute('viewBox', '0 0 100 50');
    svg.setAttribute('preserveAspectRatio', 'none');
    svg.setAttribute('aria-hidden', 'true');
    svg.setAttribute('class', 'plot-wires');
    for (const [start, end, style] of edges) {
      const path = document.createElementNS(namespace, 'path');
      path.setAttribute('d', 'M' + start + ' 0 C' + start + ' 23 ' + end + ' 27 ' + end + ' 50');
      path.setAttribute('class', style);
      svg.append(path);
    }
    return svg;
  }

  function heads(groups) {
    const top = box('plot-nodes'), bottom = box('plot-nodes');
    const edges = [];
    const style = index => index % 2 ? 'plot-teal' : 'plot-blue';
    for (let index = 0; index < 8; index++) {
      const group = Math.floor(index * groups / 8);
      top.append(label(style(group), 'Q' + (index + 1)));
      edges.push([(index + .5) * 100 / 8, (group + .5) * 100 / groups, style(group)]);
    }
    for (let group = 0; group < groups; group++) bottom.append(label(style(group), 'KV' + (group + 1)));
    const count = groups + ' × 2 × 64 = ' + (groups * 128).toLocaleString('en-US');
    const storage = [say('每层每个 token 存 ', 'Values per token per layer: '), label('plot-number', count), say(' 个数。', '.')];
    const hint = groups === 8
      ? say('顺着线看，8 个查询头各有一对 K/V。', 'Follow the lines. Each of the eight heads gets its own K/V pair.')
      : groups === 2
        ? say('看 Q1 和 Q4，连的是同一对 K/V。8 个头分成两组，缓存里只存两对。', 'Trace Q1 and Q4 to the same K/V pair. Two groups of four heads need just two pairs.')
        : say('八条线都连到了 KV1。省下的是七对 K/V，查询头还是 8 个。', 'All eight lines lead to KV1. We saved seven K/V pairs and kept all eight query heads.');
    return [top, wires(edges), bottom, guide('plot-octopus', say('八爪领航员', 'Octopus'), hint, box('plot-storage', ...storage))];
  }

  function attentionRow(mode) {
    const tokens = say(['小猫', '爱', '睡觉'], ['Cats', 'love', 'naps']);
    const values = [[2, 0], [0, 4], [4, 4]];
    const future = mode === 'open' ? 4 : mode === 'zero' ? 1 : 0;
    const masses = mode === 'B' ? [1, 3, 0] : [3, 1, future];
    const total = masses.reduce((sum, mass) => sum + mass, 0);
    const output = [0, 0];
    const vector = numbers => '[' + numbers.map(decimal).join(', ') + ']';
    const grid = box('plot-mix', label('', say('词', 'Token')), label('', say('权重', 'Weight')),
      label('', say('值向量', 'Value')), label('', say('加权后', 'Weighted')));
    const colors = ['plot-blue', 'plot-teal', future ? 'plot-negative' : 'plot-cut'];
    values.forEach((value, index) => {
      const weight = masses[index] / total;
      const scaled = value.map(component => component * weight);
      scaled.forEach((component, axis) => { output[axis] += component; });
      const fill = label('plot-fill', '');
      fill.style.width = weight * 100 + '%';
      const track = box('plot-track', fill);
      if (!weight) track.classList.add('plot-blocked');
      grid.append(label(colors[index], tokens[index]),
        box('plot-share ' + colors[index], track, label('plot-number', decimal(weight * 100) + '%')),
        label('', vector(value)), label('plot-number', vector(scaled)));
    });
    const result = box('plot-mix-result', label('', say('加起来', 'Sum')), label('plot-number', vector(output)));
    // the pufferfish sits only beside the score-0 case (it can still peek); the other cases read as plain text
    if (mode === 'zero') {
      return [grid, result, guide('plot-puffer', say('蒙眼河豚', 'Pufferfish'), say('我还能偷看！0 分也有一份，因为 e⁰ = 1。「睡觉」拿到 1 / (3 + 1 + 1) = 20%。换成 −∞ 才能遮住它。',
        'I can still peek! Since e⁰ = 1, “naps” gets 1 / (3 + 1 + 1) = 20%. Use −∞ to block it.'))];
    }
    const explanation = {
      A: say('「睡觉」被遮住了。拿掉遮罩，它会分走多少权重？',
        '“Naps” is masked. How much weight would it get without the mask?'),
      B: say('「爱」还是 [0, 4]。这次它占了 75%，所以第二个数从 1 变成了 3。',
        '“Love” still contributes [0, 4] before weighting. Now it gets 75%, so the second number goes from 1 to 3.'),
      open: say('不遮住时，「睡觉」拿走了一半权重。把它的分数改成 0 试试？',
        'Without the mask, “naps” takes half the weight. What if we set its score to zero?')
    }[mode];
    return [grid, result, box('plot-readout', explanation)];
  }

  function rescale(stage) {
    const masses = [1, 2, 3];
    const values = [10, 20, 0];
    const maximum = stage === 'first' ? 2 : 3;
    const included = stage === 'merged' ? 3 : 2;
    const active = masses.slice(0, included);
    const total = active.reduce((sum, mass) => sum + mass, 0);
    const numerator = active.reduce((sum, mass, index) => sum + mass * values[index], 0);
    const ratio = (part, whole) => part % whole === 0 ? String(part / whole) : part + '/' + whole;
    const grid = box('plot-rescale', label('', say('值', 'Value')),
      element('span', '', 'e', element('sup', '', 's − m')), label('', say('当前权重', 'Weight so far')));
    const colors = ['plot-blue', 'plot-teal', 'plot-negative'];
    values.forEach((value, index) => {
      const visible = index < included;
      const mass = masses[index];
      const fill = label('plot-fill', '');
      fill.style.width = (visible ? mass / total * 100 : 0) + '%';
      grid.append(label(visible ? colors[index] : 'plot-cut', String(value)),
        label('', visible ? ratio(mass, maximum) : '—'),
        box('plot-share ' + colors[index], box('plot-track', fill),
          label('plot-number', visible ? ratio(mass, total) : '—')));
    });
    const scaled = numerator % maximum ? '(' + ratio(numerator, maximum) + ')' : String(numerator / maximum);
    const result = box('plot-mix-result', label('', 'u / ℓ'),
      label('plot-number', scaled + ' ÷ ' + decimal(total / maximum) + ' ≈ ' + (numerator / total).toFixed(2)));
    const hint = {
      first: say('前两项里，20 占了三分之二的权重。等第三项进来，它还能占这么多吗？',
        'Right now, 20 gets two thirds of the weight. Will it keep that share when we add the third position?'),
      aligned: say('最高分变成了 log 3，先把原来的分子和分母都乘以 2/3。你看，结果还是 16.67。',
        'The maximum rose from log 2 to log 3, so we multiply the numerator and denominator by 2/3. The output is still 16.67.'),
      merged: say('第三项的值是 0，权重却占了一半。分子没变，分母从 1 变成了 2，结果就减半了。',
        'The third value is zero, but it gets half the weight. The numerator stays the same and the denominator doubles, cutting the output in half.')
    };
    return [grid, result, guide('plot-ray', say('闪电鳐', 'Lightning ray'), hint[stage])];
  }

  function norm(method) {
    const batch = method === 'BatchNorm';
    const rms = method === 'RMSNorm';
    const grid = box('plot-axis', label('', ''), label('', say('特征 1', 'Feature 1')), label('', say('特征 2', 'Feature 2')));
    const samples = [[1, 3], [0, 7]];
    samples.forEach((row, sample) => {
      grid.append(label('', say('样本 ', 'Sample ') + (sample + 1)));
      row.forEach((value, feature) => {
        const selected = (batch ? feature : sample) === 0;
        grid.append(label(selected ? 'plot-blue' : 'plot-cut', String(value)));
      });
    });
    const pair = batch ? samples.map(row => row[0]) : samples[0];
    const center = rms ? 0 : (pair[0] + pair[1]) / 2;
    const divisor = Math.hypot(pair[0] - center, pair[1] - center) / Math.SQRT2;
    const expression = rms ? '1 ÷ √5 ≈ ' : '(1 − ' + center + ') ÷ ' + decimal(divisor) + ' = ';
    const result = box('plot-mix-result', label('plot-number', expression + decimal((1 - center) / divisor)));
    const hint = batch ? say('竖着看。1 比这列的均值 0.5 大，所以结果是正的。', 'Read down. The 1 is above the column mean of 0.5, so the result is positive.')
      : rms ? say('还是看第一行。这次没减均值，所以 1 除完还是正的。', 'Same row, but no subtraction. Dividing by the root mean square keeps the sign.')
        : say('横着看。1 比这行的均值 2 小，所以结果是负的。', 'Read across. The 1 is below the row mean of 2, so the result is negative.');
    return [grid, result, box('plot-readout', hint)];
  }

  function skip(slope) {
    const incoming = box('plot-nodes', label('plot-blue', '∂L/∂y = 1'));
    const paths = box('plot-nodes', label('plot-blue', say('直通：1', 'Skip: 1')),
      label('plot-teal', 'f′ = ' + decimal(slope)));
    const total = box('plot-nodes', label('plot-blue', '∂L/∂x = ' + decimal(1 + slope)));
    const hint = slope === -1 ? say('两路一加，刚好抵消。直通的那份 1 还在。', 'The skip still contributes 1. The branch cancels it exactly.')
      : slope === 1 ? say('两路同号，梯度翻倍。再过一层相同的，就变成 4。', 'Both contributions are positive. The gradient doubles here and reaches 4 after another identical layer.')
        : say('分支传回 −0.2，和直通的 1 相加，还剩 0.8。', 'The branch sends back −0.2. Add the 1 from the skip and 0.8 reaches the input.');
    return [incoming, wires([[50, 25, 'plot-blue'], [50, 75, 'plot-teal']]), paths,
      wires([[25, 50, 'plot-blue'], [75, 50, 'plot-teal']]), total, box('plot-readout', hint)];
  }

  function direction(unit) {
    const score = unit ? Math.SQRT1_2 : 2;
    const canvas = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    canvas.setAttribute('viewBox', '0 0 280 180');
    canvas.setAttribute('class', 'plot-direction');
    canvas.setAttribute('aria-hidden', 'true');
    function mark(tag, style, attributes, text = '') {
      const node = document.createElementNS(canvas.namespaceURI, tag);
      node.setAttribute('class', style);
      for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
      node.textContent = text;
      canvas.append(node);
    }
    const origin = 64, baseline = 144, scale = 60;
    const end = origin + scale * score, height = baseline - scale * score;
    mark('path', 'plot-cut', {d: 'M64 10V144H260'});
    mark('line', 'plot-blue plot-projection', {x1: end, x2: end, y1: height, y2: baseline});
    mark('line', 'plot-blue', {x1: origin, x2: end, y1: baseline, y2: height});
    mark('circle', 'plot-blue', {cx: end, cy: height, r: 3});
    mark('text', 'plot-blue', {x: end + 7, y: height + 3}, unit ? 'a / ‖a‖' : 'a');
    mark('line', 'plot-teal', {x1: origin, x2: origin + scale, y1: baseline, y2: baseline});
    mark('circle', 'plot-teal', {cx: origin + scale, cy: baseline, r: 3});
    mark('text', 'plot-teal', {x: origin + scale + 8, y: baseline - 9}, 'b = q');
    for (const tick of [0, 1, 2]) mark('text', 'plot-cut', {x: origin + scale * tick, y: baseline + 20, 'text-anchor': 'middle'}, tick);
    const result = box('plot-mix-result', label('plot-blue', (unit ? 'a ≈ ' : 'a = ') + decimal(score)), label('plot-teal', 'b = 1'));
    const hint = unit ? say('把 a 缩到长度 1，虚线就落在 1 左边。b 本来就是单位向量，和 q 完全重合。', 'After scaling a to unit length, its projection falls short of 1. The unit vector b still coincides with q.')
      : say('沿虚线往下看，a 在横轴上投到了 2。它虽然偏了 45°，但够长，点积还是赢了。', 'Follow the dashed line down to 2. Even at a 45° angle, a is long enough to win on dot product.');
    return [canvas, result, box('plot-readout', hint)];
  }

  function slots([first, capacity]) {
    const loads = [first, 8 - first];
    const grid = box('plot-slots');
    let overflow = 0;
    loads.forEach((load, index) => {
      const row = box('plot-slot-row');
      for (let slot = 0; slot < Math.max(load, capacity); slot++) {
        if (slot >= capacity) overflow++;
        row.append(label(slot >= capacity ? 'plot-negative' : slot < load ? 'plot-blue' : 'plot-cut',
          slot >= capacity ? '×' : slot < load ? '●' : ''));
      }
      row.setAttribute('aria-hidden', 'true');
      grid.append(label('', say('专家 ', 'Expert ') + index), row, label('plot-number', load + ' / ' + capacity));
    });
    const unused = capacity * 2 - (8 - overflow);
    const result = say('溢出 ' + overflow + ' 次，空着 ' + unused + ' 个槽位。', overflow + ' assignments dropped, ' + unused + ' slots unused.');
    const hint = overflow ? say('专家 1 还有空位，但路由选的是专家 0。', 'Expert 1 has room, but the router chose expert 0.')
      : first === 4 ? say('换两个 token 的去向，原来的 8 个槽位就够了。', 'Routing two tokens differently makes the original eight slots enough.')
        : say('去向没变。给两边各加两个槽位，专家 1 这边就空了四个。', 'Same routing. Giving both experts two extra slots leaves four empty on expert 1.');
    return [grid, guide('plot-octopus', say('八爪领航员', 'Octopus'), result + ' ' + hint)];
  }

  const plots = {
    norm: {draw: norm, choices: ['LayerNorm', 'BatchNorm', 'RMSNorm'].map(method => [method, method])},
    skip: {draw: skip, choices: [['f′ = −0.2', -0.2], ['f′ = −1', -1], ['f′ = 1', 1]]},
    direction: {draw: direction, choices: [[say('点积', 'Dot product'), false], [say('余弦相似度', 'Cosine similarity'), true]]},
    slots: {draw: slots, choices: [['6 : 2', [6, 4]], [say('增加容量', 'Add slots'), [6, 6]], [say('改成 4 : 4', 'Route 4 : 4'), [4, 4]]]},
    row: {draw: attentionRow, choices: [[say('头 A', 'Head A'), 'A'], [say('头 B', 'Head B'), 'B'],
      [say('A · 不遮住', 'A · No mask'), 'open'], [say('A · 设为 0', 'A · Score 0'), 'zero']]},
    heads: {draw: heads, choices: [['MHA', 8], ['GQA', 2], ['MQA', 1]], initial: 1},
    rescale: {draw: rescale, choices: [[say('前两项', 'First two'), 'first'], [say('换基准', 'Rescale'), 'aligned'],
      [say('加上第三项', 'Add the third'), 'merged']]}
  };
  function mount(figure, kind) {
    const {draw, choices, initial = 0} = plots[kind];
    const body = box('plot-body');
    const controls = box('plot-choices');
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', figure.querySelector('figcaption').textContent);
    function select(index) {
      [...controls.children].forEach((button, position) => button.setAttribute('aria-pressed', String(position === index)));
      body.replaceChildren(...draw(choices[index][1]));
    }
    choices.forEach(([text], index) => {
      const button = element('button', '', text);
      button.type = 'button';
      button.addEventListener('click', () => select(index));
      controls.append(button);
    });
    select(initial);
    body.setAttribute('aria-live', 'polite');
    body.setAttribute('aria-atomic', 'true');
    figure.append(controls);
    figure.append(body);
    figure.hidden = false;
  }
  document.querySelectorAll('figure.concept-plot[data-widget]').forEach(figure => {
    mount(figure, figure.dataset.widget.slice('sketch-'.length));
  });
})();
