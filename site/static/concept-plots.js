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
    const puff = say('泡芙', 'Puff');
    const [pose, name, explanation] = {
      A: ['plot-puff', puff, say('我把「睡觉」遮住了。猜猜看，拿掉遮罩，它会分走多少权重？',
        'I hid “naps.” How much weight do you think it’ll get if we take the mask off?')],
      B: ['plot-pencil', puff, say('「爱」还是 [0, 4]。这次它占了 75%，所以第二个数从 1 变成了 3。',
        '“Love” still contributes [0, 4] before weighting. Now it gets 75%, so the second number goes from 1 to 3.')],
      open: ['plot-surprise', puff, say('哎，看到答案了！「睡觉」拿走了一半。把它的分数改成 0 试试？',
        'Oops, we peeked! “Naps” took half the weight. What if we set its score to zero?')],
      zero: ['plot-puffer', say('蒙眼河豚', 'Pufferfish'), say('我还能偷看！0 分也有一份，因为 e⁰ = 1。「睡觉」拿到 1 / (3 + 1 + 1) = 20%。换成 −∞ 才能遮住它。',
        'I can still peek! Since e⁰ = 1, “naps” gets 1 / (3 + 1 + 1) = 20%. Use −∞ to block it.')]
    }[mode];
    return [grid, result, guide(pose, name, explanation)];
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

  const plots = {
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
