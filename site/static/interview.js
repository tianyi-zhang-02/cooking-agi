/* Interview 50 (learn/plans/interview-50, site/interview.py): which questions this browser knows, the filter and
   the random pick. Marks are workspace records (interview-<id>: {known, updatedAt}), so backups carry them.
   Without this script every answer still opens and every link works; the controls it needs stay hidden. */
(() => {
  'use strict';
  const PREFIX = 'interview-';
  const start = () => {
    const progress = window.PreparationProgress;
    const root = document.querySelector('[data-interview-plan]');
    const cards = [...document.querySelectorAll('[data-iq-card]')];
    if (!progress || (!root && !cards.length)) return;
    const known = id => progress.getState().workspace?.records?.[PREFIX + id]?.known === true;
    const fill = (holder, counts, any) => {
      holder.querySelectorAll('[data-iq-done]').forEach(node => { node.textContent = String(counts[node.dataset.iqDone] || 0); });
      holder.querySelectorAll('[data-iq-progress]').forEach(node => { node.hidden = !any; });
    };
    const drawCards = () => cards.forEach(card => {
      const done = card.dataset.iqCard.split(' ').filter(known).length;
      fill(card, {'': done}, done > 0);
    });
    drawCards();
    if (!root) { listen(drawCards); return; }

    const items = [...root.querySelectorAll('[data-iq]')];
    const chips = [...root.querySelectorAll('[data-iq-filter]')];
    const go = root.querySelector('[data-iq-go]');
    const firstLabel = go.querySelector('[data-iq-go-label]').textContent;
    let filter = 'all';
    let last = null;

    function draw() {
      const counts = {'': 0};
      items.forEach(item => {
        const done = known(item.dataset.iq);
        item.querySelector('summary').classList.toggle('is-done', done);
        const key = item.closest('[data-iq-section]').dataset.iqSection;
        if (done) { counts[''] += 1; counts[key] = (counts[key] || 0) + 1; }
        // an open question stays in view when it is marked, and leaves the list once it is closed
        item.closest('li').hidden = !(filter === 'all' || item.open || done === (filter === 'known'));
      });
      const total = counts[''];
      fill(root, counts, total > 0);
      root.classList.toggle('has-history', total > 0);
      root.querySelector('[data-iq-bar]').style.setProperty('--p', (total / items.length).toFixed(3));
      const size = {all: items.length, left: items.length - total, known: total};
      root.querySelectorAll('[data-iq-count]').forEach(node => { node.textContent = String(size[node.dataset.iqCount]); });
      chips.forEach(chip => chip.setAttribute('aria-pressed', String(chip.dataset.iqFilter === filter)));
      let shown = 0;
      root.querySelectorAll('[data-iq-section]').forEach(section => {
        section.hidden = !section.querySelector('li:not([hidden])');
        shown += section.hidden ? 0 : 1;
      });
      root.querySelector('[data-iq-empty]').hidden = shown > 0;
      const next = items.findIndex(item => !known(item.dataset.iq));
      go.hash = items[Math.max(0, next)].id;
      go.querySelector('[data-iq-go-label]').textContent = next < 0 ? go.dataset.again
        : total ? go.dataset.continue.replace('{n}', String(next + 1)) : firstLabel;
    }

    function show(item) {
      if (item.closest('li').hidden || item.closest('[data-iq-section]').hidden) { filter = 'all'; }
      item.open = true;
      draw();
      item.scrollIntoView({block: 'start', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
      item.querySelector('summary').focus({preventScroll: true});
    }

    function mark(item, value) {
      progress.updateWorkspace({[PREFIX + item.dataset.iq]: {known: value, updatedAt: new Date().toISOString()}});
      item.open = false;
      draw();
      const summary = item.querySelector('summary');
      if (!item.closest('li').hidden) summary.focus({preventScroll: true});
      else (root.querySelector('li:not([hidden]) > .iq > summary') || chips[0]).focus({preventScroll: true});
    }

    root.addEventListener('click', event => {
      const target = event.target.closest('button, [data-iq-go]');
      if (!target) return;
      const item = target.closest('[data-iq]');
      if (target.matches('[data-iq-got]')) mark(item, true);
      else if (target.matches('[data-iq-again]')) mark(item, false);
      else if (target.matches('[data-iq-filter]')) { filter = target.dataset.iqFilter; items.forEach(node => { node.open = false; }); draw(); }
      else if (target.matches('[data-iq-random]')) {
        const open = items.filter(node => !known(node.dataset.iq));
        const pool = (open.length ? open : items).filter(node => node !== last || (open.length || items.length) === 1);
        if (last) last.open = false;
        last = pool[Math.floor(Math.random() * pool.length)];
        show(last);
      } else if (target.matches('[data-iq-go]')) {
        event.preventDefault();
        show(items.find(node => node.id === decodeURIComponent(target.hash.slice(1))));
      }
    });
    items.forEach(item => item.addEventListener('toggle', () => { if (!item.open && filter !== 'all') draw(); }));
    root.querySelectorAll('[data-iq-tools]').forEach(node => { node.hidden = false; });
    listen(() => { draw(); drawCards(); });
    draw();
    // a link to one question (#id) opens it
    const linked = () => items.find(item => item.id === decodeURIComponent(location.hash.slice(1)));
    if (linked()) show(linked());
    window.addEventListener('hashchange', () => { if (linked()) show(linked()); });
  };
  const listen = redraw => ['notes:prep-storage', 'notes:prep-restored', 'pageshow'].forEach(name => window.addEventListener(name, redraw));
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start, {once: true});
  else start();
})();
