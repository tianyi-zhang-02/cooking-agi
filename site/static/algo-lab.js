/* The stepper the chapter figures (static/figure-lab.js) are drawn with, and their drawing
   vocabulary. Loaded by app.js before figure-lab.js, only on pages with a [data-widget^="step-"]
   figure. (It began as the algorithm lab for the LeetCode method notes; those left the site with
   Interview prep in 2026-11, and their drawings with them.)

   A figure runs its worked example once, up front, as a pure function that returns a list of
   frames (state + a caption in both languages); the drawing only shows the current frame.
   Moving parts keep their SVG nodes so CSS can slide them between frames. Nothing plays by
   itself; the reader steps or presses Play. */
(function (scope) {
  'use strict';
  if (typeof document === 'undefined') return;

  const SVGNS = 'http://www.w3.org/2000/svg';
  const LANG = (scope.SITE && scope.SITE.lang) === 'en' ? 'en' : 'zh';
  const t = (zh, en) => (LANG === 'zh' ? zh : en);
  function attrs(node, values) {
    for (const [key, value] of Object.entries(values || {})) {
      if (value == null || value === false) continue;
      if (key === 'text') node.textContent = value;
      else if (key === 'on') for (const [type, fn] of Object.entries(value)) node.addEventListener(type, fn);
      else node.setAttribute(key, value === true ? '' : value);
    }
    return node;
  }
  const h = (tag, values, kids = []) => { const node = attrs(document.createElement(tag), values); node.append(...kids); return node; };
  const s = (tag, values, kids = []) => { const node = attrs(document.createElementNS(SVGNS, tag), values); node.append(...kids); return node; };

  /* A stepper inside the figure shell build.py emits: an optional row of modes, the drawing, the
     current step as a sentence, the readouts, then Start over / Back / Play / Next. The step count
     sits in the head, at the right of the title.
     setup(svg) -> update(frame, index); optional readouts(frame) -> [[label, value, tone?], ...].
     The drawing is cropped to what any frame draws (every frame is laid out once, invisibly,
     before the first is shown), so figures fill the width without hand-tuned margins;
     fit: false keeps the given viewBox. */
  function stepper(name, source, {width = 640, height = 220, setup, readouts, fit = true}) {
    const root = document.querySelector('[data-widget="' + name + '"]');
    const body = root && root.querySelector('.widget-body');
    if (!body) return;
    body.textContent = '';
    // either a list of frames, or {modes: [{id, zh, en, frames}]} with a switch
    const modes = Array.isArray(source) ? null : source.modes;
    let list = modes ? modes[0].frames : source;
    const svg = s('svg', {viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': root.querySelector('.widget-title')?.textContent || ''});
    const update = setup(svg);
    // one frame and no modes: a still diagram; one frame per mode: only the switch
    const still = !modes && list.length === 1;
    const flat = Boolean(modes) && modes.every(mode => mode.frames.length === 1);
    const stepping = !still && !flat;

    const caption = h('p', {class: 'fig-caption algo-caption', 'aria-live': 'polite'});
    const board = readouts ? h('div', {class: 'readouts algo-readouts'}) : null;

    const button = (label, aria, cls, on) => h('button', {type: 'button', class: 'lab-btn algo-btn ' + cls, 'aria-label': aria, text: label, on: {click: on}});
    let index = 0, timer = null;
    const reset = button(t('重来', 'Start over'), t('从头开始', 'Start over'), 'algo-reset', () => { stop(); go(0); });
    const prev = button(t('← 上一步', '← Back'), t('上一步', 'Previous step'), 'algo-prev', () => { stop(); go(index - 1); });
    const next = button(t('下一步 →', 'Next →'), t('下一步', 'Next step'), 'algo-next is-primary', () => { stop(); go(index + 1); });
    const play = button(t('播放', 'Play'), t('播放', 'Play'), 'algo-play', () => (timer ? stop() : start()));
    const count = h('span', {class: 'widget-count algo-count'});
    if (stepping) root.querySelector('.widget-head')?.append(count);
    function showReadouts(items) {
      board.textContent = '';
      (items || []).forEach(([label, value, tone]) => board.append(h('div', {class: 'ro' + (tone ? tone.split(' ').map(x => ' is-' + x).join('') : '')},
        [h('span', {class: 'ro-label', text: label}), h('span', {class: 'ro-val', text: value})])));
      board.hidden = !(items && items.length);
    }
    function go(i) {
      index = Math.max(0, Math.min(list.length - 1, i));
      update(list[index], index);
      caption.textContent = list[index][LANG];
      count.textContent = `${index + 1} / ${list.length}`;
      prev.disabled = index === 0;
      next.disabled = index === list.length - 1;
      root.classList.toggle('is-last', index === list.length - 1);
      if (board) showReadouts(readouts(list[index], index));
    }
    function start() {
      if (index === list.length - 1) go(0);
      play.textContent = t('暂停', 'Pause');
      play.setAttribute('aria-label', t('暂停', 'Pause'));
      play.setAttribute('aria-pressed', 'true');
      timer = scope.setInterval(() => { if (index >= list.length - 1) stop(); else go(index + 1); }, 1500);
    }
    function stop() {
      if (timer) scope.clearInterval(timer);
      timer = null;
      play.textContent = t('播放', 'Play');
      play.setAttribute('aria-label', t('播放', 'Play'));
      play.removeAttribute('aria-pressed');
    }
    if (stepping) {
      root.tabIndex = -1;
      root.addEventListener('keydown', event => {
        if (event.target.closest('button') && event.key === ' ') return;
        if (event.key === 'ArrowRight') { stop(); go(index + 1); event.preventDefault(); }
        if (event.key === 'ArrowLeft') { stop(); go(index - 1); event.preventDefault(); }
      });
    }
    const top = [];
    if (modes) {
      const group = h('div', {class: 'lab-seg', role: 'group', 'aria-label': t('选一种', 'Choose one')});
      const buttons = modes.map((mode, i) => h('button', {type: 'button', class: 'lab-btn seg-btn', 'aria-pressed': String(i === 0), text: mode[LANG], on: {click: () => {
        stop();
        buttons.forEach(other => other.setAttribute('aria-pressed', String(other === buttons[i])));
        list = mode.frames;
        update.reset?.(mode, i);
        go(0);
      }}}));
      group.append(...buttons);
      top.push(h('div', {class: 'fig-controls algo-controls'}, [group]));
    }
    root.classList.toggle('is-still', still);
    const nav = stepping ? [h('div', {class: 'algo-nav'}, [reset, prev, h('span', {class: 'algo-gap'}), play, next])] : [];
    body.append(...top,
      h('div', {class: 'fig-stage algo-stage'}, [h('div', {class: 'fig-scroll algo-scroll'}, [svg])]),
      h('div', {class: 'fig-foot algo-foot'}, [caption, ...(board ? [board] : []), ...nav]));
    if (fit) fitView(root, svg, modes ? modes.map(mode => mode.frames) : [list], update, width);
    if (modes) list = modes[0].frames;
    go(0);
    scope.requestAnimationFrame(() => scope.requestAnimationFrame(() => root.classList.remove('is-measuring')));
  }

  // Lay every frame out once with transitions off and crop the viewBox to what is visible.
  // Each drawn element is measured on its own so hidden helpers parked far away do not count.
  function fitView(root, svg, lists, update, width) {
    root.classList.add('is-measuring');
    let box = null;
    const grow = (x0, y0, x1, y1) => {
      box = box ? {x0: Math.min(box.x0, x0), y0: Math.min(box.y0, y0), x1: Math.max(box.x1, x1), y1: Math.max(box.y1, y1)} : {x0, y0, x1, y1};
    };
    try {
      lists.forEach(frames => frames.forEach((frame, i) => {
        update(frame, i);
        const inverse = svg.getScreenCTM().inverse();
        const point = (x, y) => { const p = svg.createSVGPoint(); p.x = x; p.y = y; return p.matrixTransform(inverse); };
        svg.querySelectorAll('rect, circle, ellipse, line, path, polyline, polygon, text').forEach(node => {
          if (node.closest('defs, .is-hidden, .is-hidden-layer')) return;
          if (node.tagName === 'text' && !node.textContent.trim()) return;
          const r = node.getBoundingClientRect();
          if (!r.width && !r.height) return;
          const a = point(r.left, r.top), b = point(r.right, r.bottom);
          grow(a.x, a.y, b.x, b.y);
        });
      }));
    } catch (error) { box = null; }
    if (!box) return;
    const pad = 14, minWidth = Math.min(width, 560);
    const w = Math.max(box.x1 - box.x0 + 2 * pad, minWidth), h0 = box.y1 - box.y0 + 2 * pad;
    const x = (box.x0 + box.x1) / 2 - w / 2;
    svg.setAttribute('viewBox', `${x.toFixed(1)} ${(box.y0 - pad).toFixed(1)} ${w.toFixed(1)} ${h0.toFixed(1)}`);
    // narrow drawings should not blow their text up past ~1.25x
    svg.style.maxWidth = Math.round(w * 1.25) + 'px';
  }

  /* drawing vocabulary */
  const V = {
    // a row of boxes; returns {group, cells: [{rect, label}], x(i)}
    row(svg, values, {x = 40, y = 70, size = 42, gap = 6, index = true, cls = ''} = {}) {
      const group = s('g', {class: 'algo-row ' + cls});
      const cells = values.map((value, i) => {
        const cx = x + i * (size + gap);
        const rect = s('rect', {x: cx, y, width: size, height: size, rx: 7, class: 'algo-cell'});
        const label = s('text', {x: cx + size / 2, y: y + size / 2 + 5, class: 'algo-val', 'text-anchor': 'middle', text: String(value)});
        group.append(rect, label);
        if (index) group.append(s('text', {x: cx + size / 2, y: y + size + 16, class: 'algo-idx', 'text-anchor': 'middle', text: String(i)}));
        return {rect, label};
      });
      svg.append(group);
      return {group, cells, x: i => x + i * (size + gap) + size / 2, size, y};
    },
    // a labelled pointer below (or above) a row; moves with CSS transform
    pointer(svg, label, cls, {y = 140, up = true} = {}) {
      const group = s('g', {class: 'algo-pointer ' + cls});
      group.append(
        s('path', {d: up ? 'M0 0 L-7 11 L7 11 Z' : 'M0 0 L-7 -11 L7 -11 Z', class: 'algo-arrow'}),
        s('text', {x: 0, y: up ? 28 : -18, 'text-anchor': 'middle', class: 'algo-plabel', text: label}));
      svg.append(group);
      const text = group.querySelector('text');
      return {group, at(x, hide, lower = 0) {
        group.style.transform = `translate(${x}px, ${y}px)`;
        group.classList.toggle('is-hidden', Boolean(hide));
        text.setAttribute('y', (up ? 28 : -18) + lower);
      }};
    },
    text(svg, x, y, value, cls = 'algo-note', anchor = 'start') {
      const node = s('text', {x, y, class: cls, 'text-anchor': anchor, text: value});
      svg.append(node);
      return node;
    },
    mark(cells, i, cls, on) { if (cells[i]) cells[i].rect.classList.toggle(cls, Boolean(on)); },
    // arrowheads: id (ember), id-blue, id-bad (red)
    markers(id) {
      const marker = (suffix, cls) => s('marker', {id: id + suffix, viewBox: '0 0 10 10', refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: 'auto'},
        [s('path', {d: 'M0 0 L10 5 L0 10 Z', class: cls})]);
      return s('defs', {}, [marker('', 'algo-arrowhead'), marker('-blue', 'algo-arrowhead is-blue'), marker('-bad', 'algo-arrowhead is-bad-head')]);
    }
  };

  scope.AlgoLab = {stepper, V, h, s, t};
})(typeof window === 'undefined' ? globalThis : window);
