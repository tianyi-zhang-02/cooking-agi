/* 例 01 on the home page (build.example_html, site/home.toml [example]).
   The page ships the whole calculation written out, so it reads the same without this script. Here it
   becomes two linked drawings: on the left the line weight × input through the two points, with each
   error drawn as a square (loss is the mean of their areas); on the right the loss curve, the slope at
   the current weight and where one step would land. The reader drags either drawing or the slider,
   picks a learning rate and takes steps; the arithmetic under each drawing follows the current numbers.
   The formulas are build.example_numbers' own. Nothing moves on its own: a step glides only after a
   click, and jumps instead under reduced motion. */
(function () {
  'use strict';
  var figure = document.querySelector('[data-home-example]');
  if (!figure) return;
  var data;
  try { data = JSON.parse(figure.getAttribute('data-home-example')); } catch (error) { return; }
  var fallback = figure.querySelector('.ex1-static');
  if (!fallback) return;

  var SVG = 'http://www.w3.org/2000/svg';
  var zh = /^zh/.test((window.SITE && window.SITE.lang) || document.documentElement.lang || '');
  var comma = zh ? '，' : ', ', stop = zh ? '。' : '. ';
  var reduce = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var xs = data.inputs, ys = data.targets, count = xs.length;
  var REACH = [0, 4];                    // what dragging and the slider reach; a step may land outside
  // view: the right drawing's range, held still while the reader drags on it
  var state = { w: data.weight, rate: 0, trail: [], moving: null, view: null };
  var lastView = null;

  function num(value) {
    var r = Math.round(value * 1000) / 1000;
    return String(r === 0 ? 0 : r).replace('-', '−');
  }
  function lossAt(w) {
    var total = 0;
    for (var i = 0; i < count; i += 1) total += Math.pow(w * xs[i] - ys[i], 2);
    return total / count;
  }
  function gradAt(w) {
    var total = 0;
    for (var i = 0; i < count; i += 1) total += 2 * (w * xs[i] - ys[i]) * xs[i];
    return total / count;
  }
  function nextOf(w) { return w - data.rates[state.rate] * gradAt(w); }
  function clamp(value, range) { return Math.min(range[1], Math.max(range[0], value)); }

  function el(tag, attributes, text) {
    var node = document.createElement(tag);
    Object.keys(attributes || {}).forEach(function (key) { node.setAttribute(key, attributes[key]); });
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function add(parent, tag, attributes, text) {
    var node = document.createElementNS(SVG, tag);
    Object.keys(attributes || {}).forEach(function (key) { node.setAttribute(key, attributes[key]); });
    if (text !== undefined) node.textContent = text;
    parent.appendChild(node);
    return node;
  }
  function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

  // ---- the frame: two panels, each a drawing, its key and its arithmetic; the controls under both
  var VW = 360, VH = 236, L = 34, R = 348, T = 10, B = 204;
  var live = el('div', { 'class': 'ex1-live' });
  var panels = el('div', { 'class': 'ex1-panels' });
  function panel(index, keys) {
    var box = el('div', { 'class': 'ex1-panel' });
    var title = el('p', { 'class': 'ex1-panel-title' });
    title.appendChild(el('span', { 'class': 'ex1-n', 'aria-hidden': 'true' }, String(index + 1)));
    title.appendChild(document.createTextNode(data.panels[index]));
    box.appendChild(title);
    var drawing = add(box, 'svg', { viewBox: '0 0 ' + VW + ' ' + VH, 'class': 'ex1-plot ex1-plot-' + index,
                                    'aria-hidden': 'true', focusable: 'false' });
    var key = el('ul', { 'class': 'ex1-key', 'aria-hidden': 'true' });
    keys.forEach(function (item) {
      var row = el('li');
      row.appendChild(el('span', { 'class': 'ex1-sw ex1-sw-' + item[0] }));
      row.appendChild(document.createTextNode(item[1]));
      key.appendChild(row);
    });
    box.appendChild(key);
    var math = el('dl', { 'class': 'ex1-math' });
    box.appendChild(math);
    panels.appendChild(box);
    return { drawing: drawing, math: math };
  }
  var left = panel(0, [['target', data.columns[1]], ['pred', data.columns[2]], ['sq', data.columns[3]]]);
  var right = panel(1, [['now', data.marks[0]], ['slope', data.slope], ['ghost', data.marks[1]], ['trail', data.marks[2]]]);
  function row(math, label) {
    math.appendChild(el('dt', {}, label));
    var dd = el('dd');
    math.appendChild(dd);
    return dd;
  }
  var rows = { predict: row(left.math, data.terms[0]), loss: row(left.math, data.terms[1]),
               gradient: row(right.math, data.terms[2]), after: row(right.math, data.terms[3]) };

  var controls = el('div', { 'class': 'ex1-controls' });
  var weight = el('label', { 'class': 'ex1-weight' });
  weight.appendChild(el('span', {}, data.axis[0]));
  var slider = el('input', { type: 'range', min: String(REACH[0]), max: String(REACH[1]), step: '0.05' });
  var readout = el('output', { 'aria-hidden': 'true' });
  weight.appendChild(slider);
  weight.appendChild(readout);
  var rates = el('div', { 'class': 'ex1-rates', role: 'group', 'aria-label': data.rate });
  rates.appendChild(el('span', { 'aria-hidden': 'true' }, data.rate));
  var rateButtons = data.rates.map(function (rate, index) {
    var button = el('button', { type: 'button', 'class': 'lab-btn', 'aria-pressed': 'false' }, num(rate));
    button.addEventListener('click', function () { state.rate = index; render(); });
    rates.appendChild(button);
    return button;
  });
  var go = el('div', { 'class': 'ex1-go' });
  var stepButton = el('button', { type: 'button', 'class': 'lab-btn is-primary' }, data.step);
  var resetButton = el('button', { type: 'button', 'class': 'lab-btn' }, data.reset);
  go.appendChild(stepButton);
  go.appendChild(resetButton);
  controls.appendChild(weight);
  controls.appendChild(rates);
  controls.appendChild(go);
  var status = el('p', { 'class': 'ex1-status', role: 'status', 'aria-live': 'polite' });

  live.appendChild(panels);
  live.appendChild(controls);
  live.appendChild(status);
  figure.insertBefore(live, fallback.nextSibling);
  fallback.hidden = true;
  figure.classList.add('is-live');

  // ---- the arithmetic, as text with the results in bold (coloured like their marks in the drawings)
  function fill(dd, parts) {
    clear(dd);
    parts.forEach(function (part) {
      if (typeof part === 'string') dd.appendChild(document.createTextNode(part));
      else dd.appendChild(el('b', { 'class': part[1] || '' }, part[0]));
    });
  }
  function mean(values, kind) {     // (a + b) / n = , with a true minus sign for negative terms
    var parts = ['('];
    values.forEach(function (value, i) {
      if (i === 0) parts.push([num(value), kind]);
      else { parts.push(value < 0 ? ' − ' : ' + '); parts.push([num(Math.abs(value)), kind]); }
    });
    parts.push(') / ' + values.length + ' = ');
    return parts;
  }
  function arithmetic(w) {
    var predictions = xs.map(function (x) { return w * x; });
    var predict = [];
    xs.forEach(function (x, i) {
      if (i) predict.push(comma);
      predict.push(num(w) + ' × ' + num(x) + ' = ');
      predict.push([num(predictions[i]), 'is-pred']);
    });
    fill(rows.predict, predict);
    var errors = predictions.map(function (p, i) { return Math.pow(p - ys[i], 2); });
    fill(rows.loss, mean(errors, 'is-err').concat([[num(lossAt(w))]]));
    var terms = predictions.map(function (p, i) { return 2 * (p - ys[i]) * xs[i]; });
    var g = gradAt(w);
    fill(rows.gradient, mean(terms).concat([[num(g)]]));
    var rate = data.rates[state.rate], next = nextOf(w);
    fill(rows.after, [num(w) + ' − ' + num(rate) + ' × ' + (g < 0 ? '(' + num(g) + ')' : num(g)) + ' = ', [num(next), 'is-new'],
                      comma + 'loss ' + num(lossAt(w)) + ' → ', [num(lossAt(next)), 'is-new']]);
  }

  // ---- the left drawing: the two points, the line weight × input, each error as a square
  var LEFT = { x: 3, y: 7 };
  function drawLeft(w) {
    var svg = left.drawing;
    clear(svg);
    var X = function (x) { return L + x / LEFT.x * (R - L); };
    var Y = function (y) { return B - y / LEFT.y * (B - T); };
    var unit = (B - T) / LEFT.y;
    var clip = add(add(svg, 'defs'), 'clipPath', { id: 'ex1-clip-0' });
    add(clip, 'rect', { x: L, y: T, width: R - L, height: B - T });
    [2, 4, 6].forEach(function (y) { add(svg, 'line', { 'class': 'ex1-grid', x1: L, y1: Y(y), x2: R, y2: Y(y) }); });
    [0, 2, 4, 6].forEach(function (y) { add(svg, 'text', { 'class': 'ex1-tick', x: L - 8, y: Y(y) + 4, 'text-anchor': 'end' }, String(y)); });
    [0, 1, 2, 3].forEach(function (x) { add(svg, 'text', { 'class': 'ex1-tick', x: X(x), y: B + 17, 'text-anchor': 'middle' }, String(x)); });
    add(svg, 'line', { 'class': 'ex1-axis', x1: L, y1: B, x2: R, y2: B });
    add(svg, 'line', { 'class': 'ex1-axis', x1: L, y1: B, x2: L, y2: T });
    add(svg, 'text', { 'class': 'ex1-axis-name', x: R, y: B + 30, 'text-anchor': 'end' }, data.columns[0]);
    var layer = add(svg, 'g', { 'clip-path': 'url(#ex1-clip-0)' });
    xs.forEach(function (x, i) {       // the square sits on the side away from the line, so they never cross
      var p = w * x, y = ys[i], side = Math.abs(p - y) * unit;
      add(layer, 'rect', { 'class': 'ex1-sq', x: p < y ? X(x) - side : X(x), y: Y(Math.max(p, y)), width: side, height: side });
      add(layer, 'line', { 'class': 'ex1-res', x1: X(x), y1: Y(y), x2: X(x), y2: Y(p) });
    });
    add(layer, 'line', { 'class': 'ex1-line', x1: X(0), y1: Y(0), x2: X(LEFT.x), y2: Y(w * LEFT.x) });
    xs.forEach(function (x, i) {
      add(layer, 'circle', { 'class': 'ex1-target', cx: X(x), cy: Y(ys[i]), r: 5 });
      add(layer, 'circle', { 'class': 'ex1-pred', cx: X(x), cy: Y(w * x), r: 4.5 });
    });
  }

  // ---- the right drawing: the loss curve, the slope at the weight, where one step lands
  function nice(span) {
    var raw = span / 5, mag = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10)), n = raw / mag;
    return (n < 1.5 ? 1 : n < 3 ? 2 : n < 7 ? 5 : 10) * mag;
  }
  function viewFor(w, next, both) {
    // the weight and where the step lands, unless that is far up the curve; 0–4 and loss 12 at least
    var shown = [w];
    if (both || lossAt(next) <= 4 * Math.max(12, lossAt(w))) shown.push(next);
    return { lo: Math.min(0, Math.min.apply(null, shown) - 0.4), hi: Math.max(4, Math.max.apply(null, shown) + 0.4),
             top: Math.max(12, Math.max.apply(null, shown.map(lossAt)) * 1.15) };
  }
  function drawRight() {
    var svg = right.drawing;
    clear(svg);
    // a step is drawn as a jump: an arc from the weight to where it lands, and the point travels along it
    var moving = state.moving;
    var from = moving ? moving.from : state.w, next = moving ? moving.to : nextOf(state.w);
    var view = state.view || viewFor(from, next, !!moving), lo = view.lo, hi = view.hi, top = view.top;
    lastView = view;
    var X = function (v) { return L + (v - lo) / (hi - lo) * (R - L); };
    var Y = function (l) { return B - l / top * (B - T); };
    var clip = add(add(svg, 'defs'), 'clipPath', { id: 'ex1-clip-1' });
    add(clip, 'rect', { x: L, y: T, width: R - L, height: B - T });
    var ls = nice(top), ws = nice(hi - lo);
    for (var l = 0; l <= top; l += ls) {
      if (l > 0) add(svg, 'line', { 'class': 'ex1-grid', x1: L, y1: Y(l), x2: R, y2: Y(l) });
      add(svg, 'text', { 'class': 'ex1-tick', x: L - 8, y: Y(l) + 4, 'text-anchor': 'end' }, num(l));
    }
    for (var v = Math.ceil(lo / ws) * ws; v <= hi; v += ws) {
      add(svg, 'text', { 'class': 'ex1-tick', x: X(v), y: B + 17, 'text-anchor': 'middle' }, num(v));
    }
    add(svg, 'line', { 'class': 'ex1-axis', x1: L, y1: B, x2: R, y2: B });
    add(svg, 'line', { 'class': 'ex1-axis', x1: L, y1: B, x2: L, y2: T });
    add(svg, 'text', { 'class': 'ex1-axis-name', x: R, y: B + 30, 'text-anchor': 'end' }, data.axis[0]);
    var layer = add(svg, 'g', { 'clip-path': 'url(#ex1-clip-1)' });
    var points = [];
    for (var i = 0; i <= 160; i += 1) {
      var at = lo + (hi - lo) * i / 160;
      points.push(X(at).toFixed(1) + ',' + Y(lossAt(at)).toFixed(1));
    }
    add(layer, 'polyline', { 'class': 'ex1-curve', points: points.join(' ') });
    state.trail.forEach(function (past) { add(layer, 'circle', { 'class': 'ex1-trail', cx: X(past), cy: Y(lossAt(past)), r: 3.5 }); });

    var p0 = [X(from), Y(lossAt(from))], p2 = [X(next), Y(lossAt(next))], p1 = null;
    if (isFinite(next) && Math.abs(next - from) > 1e-9) {
      p1 = [(p0[0] + p2[0]) / 2, Math.max(T + 6, Math.min(p0[1], p2[1]) - 16 - 0.35 * Math.abs(p2[0] - p0[0]))];
      add(layer, 'path', { 'class': 'ex1-move' + (moving ? ' is-going' : ''), d: 'M' + p0 + 'Q' + p1 + ' ' + p2 });
      add(layer, 'circle', { 'class': 'ex1-ghost', cx: p2[0], cy: p2[1], r: 6 });
      if (!moving) {                    // the head, at the ring's edge, along the arc's last direction
        var dx = p2[0] - p1[0], dy = p2[1] - p1[1], d = Math.sqrt(dx * dx + dy * dy) || 1, ux = dx / d, uy = dy / d;
        var tip = [p2[0] - ux * 7, p2[1] - uy * 7];
        add(layer, 'path', { 'class': 'ex1-head', d: 'M' + tip + 'L' + [tip[0] - ux * 8 - uy * 4.5, tip[1] - uy * 8 + ux * 4.5] +
                                                    'L' + [tip[0] - ux * 8 + uy * 4.5, tip[1] - uy * 8 - ux * 4.5] + 'Z' });
      }
      if (next < lo || next > hi) {      // off the drawing: say where it lands, at the edge it leaves by
        add(svg, 'text', { 'class': 'ex1-off', x: next > hi ? R - 6 : L + 6, y: T + 30, 'text-anchor': next > hi ? 'end' : 'start' },
            (next > hi ? '→ ' : '← ') + data.axis[0] + ' ' + num(next));
      }
    }
    if (moving && p1) {
      var t = moving.t, s = 1 - t;
      add(layer, 'circle', { 'class': 'ex1-now', r: 6.5,
                             cx: s * s * p0[0] + 2 * s * t * p1[0] + t * t * p2[0], cy: s * s * p0[1] + 2 * s * t * p1[1] + t * t * p2[1] });
      return;
    }
    var cx = p0[0], cy = p0[1];
    var m = -gradAt(from) * ((B - T) / top) / ((R - L) / (hi - lo));      // the slope in drawing units
    var hx = 44 / Math.sqrt(1 + m * m), hy = m * hx;
    add(layer, 'line', { 'class': 'ex1-tangent', x1: cx - hx, y1: cy - hy, x2: cx + hx, y2: cy + hy });
    add(layer, 'circle', { 'class': 'ex1-now', cx: cx, cy: cy, r: 6.5 });
  }

  function render() {
    var w = state.w;
    drawLeft(w);
    drawRight();
    arithmetic(w);
    slider.value = String(clamp(w, REACH));
    slider.setAttribute('aria-valuetext', 'weight ' + num(w) + comma + 'loss ' + num(lossAt(w)));
    readout.textContent = num(w);
    rateButtons.forEach(function (button, index) { button.setAttribute('aria-pressed', String(index === state.rate)); });
    var next = nextOf(w);
    stepButton.disabled = !state.moving && (!isFinite(next) || Math.abs(next) > 1000);
  }

  // ---- input: the slider, dragging either drawing, a step, a reset
  function setWeight(w) {
    state.moving = null;
    state.trail = [];
    state.w = clamp(w, REACH);
    status.textContent = '';
    render();
  }
  slider.addEventListener('input', function () { setWeight(parseFloat(slider.value)); });

  function drag(svg, toWeight, hold) {
    function at(event) {
      var box = svg.getBoundingClientRect();
      return { x: (event.clientX - box.left) * VW / box.width, y: (event.clientY - box.top) * VH / box.height };
    }
    function move(event) {
      var w = toWeight(at(event));
      if (w !== null && isFinite(w)) setWeight(Math.round(w * 20) / 20);   // the slider's 0.05 grid keeps the arithmetic short
    }
    svg.addEventListener('pointerdown', function (event) {
      if (event.button !== 0) return;
      svg.setPointerCapture(event.pointerId);
      svg.classList.add('is-dragging');
      if (hold) state.view = lastView;          // the scale stays put under the pointer
      move(event);
      event.preventDefault();
    });
    svg.addEventListener('pointermove', function (event) {
      if (svg.hasPointerCapture(event.pointerId)) move(event);
    });
    function end(event) {
      if (!svg.classList.contains('is-dragging')) return;
      svg.classList.remove('is-dragging');
      if (svg.hasPointerCapture(event.pointerId)) svg.releasePointerCapture(event.pointerId);
      if (hold) { state.view = null; render(); }
    }
    svg.addEventListener('pointerup', end);
    svg.addEventListener('pointercancel', end);
  }
  // left: the line through the origin and the pointer; right: the weight under the pointer
  drag(left.drawing, function (p) {
    var x = (p.x - L) / (R - L) * LEFT.x, y = (B - p.y) / (B - T) * LEFT.y;
    return x > 0.25 ? y / x : null;
  }, false);
  drag(right.drawing, function (p) {
    return lastView.lo + (p.x - L) / (R - L) * (lastView.hi - lastView.lo);
  }, true);

  stepButton.addEventListener('click', function () {
    if (state.moving) state.moving.land();       // a second click lands the step in flight, then takes the next
    var from = state.w, to = nextOf(from), before = lossAt(from);
    if (!isFinite(to) || Math.abs(to) > 1000) return;
    function land() {
      state.moving = null;
      state.w = to;
      state.trail.push(from);
      if (state.trail.length > 12) state.trail.shift();
      var after = lossAt(to);
      var verdict = Math.abs(to - from) < 1e-9 ? data.still : after < before ? data.better : data.worse;
      status.textContent = 'weight ' + num(from) + ' → ' + num(to) + comma + 'loss ' + num(before) + ' → ' + num(after) + stop + verdict;
      render();
    }
    if (reduce || Math.abs(to - from) < 1e-9) { land(); return; }
    var move = { from: from, to: to, t: 0, land: land }, started = null;
    state.moving = move;
    render();
    requestAnimationFrame(function frame(now) {
      if (state.moving !== move) return;            // a drag or a reset took over
      if (started === null) started = now;
      var t = Math.min(1, (now - started) / 650);
      var eased = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
      move.t = eased;
      state.w = from + (to - from) * eased;
      if (t < 1) { render(); requestAnimationFrame(frame); } else land();
    });
  });
  resetButton.addEventListener('click', function () {
    state.rate = 0;
    setWeight(data.weight);
  });

  render();
})();
