/* The reader's library (round 10): the sidebar's three views, the four marks on every note link, a returning
   reader's home (the note to continue, the progress card, recently opened and saved), the topic pages' filters and
   sort, the All notes list, and the line under a note's title that says how far this browser got.

   Everything comes from the reading records this browser already keeps (PreparationProgress):
     position-<lang>-note-<id>  {anchor, furthest, updatedAt}  the last section reached in a note, and
                                the one furthest down (records written before furthest have anchor only)
     reads-YYYYMMDD             {notes: {id: count}}  which notes were opened that day
     bookmark-note-<id>         {saved, updatedAt}    saved notes
   How far a note is read is the furthest section's place among its h2 sections
   (static/note-headings.<lang>.json), in whichever language got further. Nothing leaves the browser. */
(function (scope) {
  'use strict';
  const DAY = /^reads-(\d{4})(\d{2})(\d{2})$/;
  const POSITION = /^position-(zh|en)-(note-[a-f0-9]{16})$/;
  const BOOKMARK = /^bookmark-(note-[a-f0-9]{16})$/;

  /* id -> {when (ms, last opened), anchor, furthest, furthestOther, saved, savedAt} from the records; pure, for tests.
     anchor and furthest are this language's; furthestOther is how far the other language got */
  function readState(records, lang) {
    const out = {};
    const of = id => (out[id] = out[id] || {when: 0, anchor: '', saved: false, savedAt: 0});
    for (const [key, record] of Object.entries(records || {})) {
      let match = DAY.exec(key);
      if (match && record && record.notes) {
        const day = Date.UTC(+match[1], +match[2] - 1, +match[3], 12);
        for (const [id, count] of Object.entries(record.notes)) {
          if (/^note-[a-f0-9]{16}$/.test(id) && count > 0) { const s = of(id); s.when = Math.max(s.when, day); }
        }
        continue;
      }
      match = POSITION.exec(key);
      if (match && record && typeof record.anchor === 'string') {
        const s = of(match[2]);
        const at = Date.parse(record.updatedAt) || 0;
        if (match[1] === lang && (!s.anchorAt || at > s.anchorAt)) { s.anchor = record.anchor; s.anchorAt = at; }
        // how far each language got; the other one counts too (a note read in Chinese is read in English)
        const reached = typeof record.furthest === 'string' && record.furthest ? record.furthest : record.anchor;
        if (reached) s[match[1] === lang ? 'furthest' : 'furthestOther'] = reached;
        s.when = Math.max(s.when, at);
        continue;
      }
      match = BOOKMARK.exec(key);
      if (match && record && record.saved === true) {
        const s = of(match[1]);
        s.saved = true;
        s.savedAt = Date.parse(record.updatedAt) || 0;
      }
    }
    return out;
  }

  /* how far: 0 (opened) .. 1 (reached the last section); null if never opened. otherHeadings are the
     note's sections in the other language, for a position recorded there. */
  function fraction(state, headings, otherHeadings) {
    if (!state || !state.when) return null;
    const share = (anchor, sections) => {
      const anchors = sections ? Object.keys(sections) : [];
      const index = anchor ? anchors.indexOf(anchor) : -1;
      return index < 0 ? 0 : Math.min(1, (index + 1) / anchors.length);
    };
    // the last section counts too, in case the furthest one has since been renamed or removed
    return Math.max(share(state.furthest, headings), share(state.anchor, headings), share(state.furthestOther, otherHeadings)) || 0.08;
  }

  /* the mark a note gets: 'done' | 'half' | '' (never opened) */
  function markOf(p) { return p === null ? '' : p >= 1 ? 'done' : 'half'; }

  /* the two editions of one page: X.html (English) and X.zh.html (Chinese); an X.en.html remembered
     from before English took the plain address counts too */
  function bothEditions(one, other) {
    const plain = path => typeof path === 'string' ? path.replace(/\.(?:zh|en)\.html$/, '.html') : null;
    return plain(one) !== null && plain(one) === plain(other);
  }

  function topicReturn(last, path, siblingPath, from, row, height) {
    if (last?.viaSearch && (last.path === path || last.path === siblingPath) &&
        bothEditions(last.to, from)) return last;
    if (!row) return null;
    if (last?.path === path && (!last.to || last.to === from)) return last;
    if (!row.deepOf) return null;
    const sameNote = siblingPath && last?.path === siblingPath && typeof last.to === 'string' &&
      bothEditions(last.to, from);
    const view = sameNote ? last : {};
    const open = Array.isArray(view.open) ? view.open : [];
    return {...view, id: row.progressId, open: [...new Set([...open, row.deepOf])],
      top: view.id === row.progressId && Number.isFinite(view.top) ? view.top : height * 0.4};
  }

  function resumeTarget(entries, states, notes) {
    const positioned = [...notes.keys()].filter(id => states[id]?.anchorAt && /^[\p{L}\p{N}_:.-]{1,180}$/u.test(states[id].anchor))
      .sort((left, right) => states[right].anchorAt - states[left].anchorAt)[0];
    const day = Object.keys(entries).filter(key => DAY.test(key)).sort().pop();
    if (positioned) {
      const stamp = new Date(states[positioned].anchorAt);
      const localDay = String(stamp.getFullYear()) + String(stamp.getMonth() + 1).padStart(2, '0') + String(stamp.getDate()).padStart(2, '0');
      if (!day || day.slice(6) <= localDay) return {note: notes.get(positioned), anchor: states[positioned].anchor};
    }
    const opened = Object.entries(entries[day]?.notes || {}).filter(([id, count]) => notes.has(id) && Number.isInteger(count) && count > 0);
    return opened.length === 1 ? {note: notes.get(opened[0][0]), anchor: ''} : null;
  }

  /* a study plan from its notes' marks in plan order: whether any was opened, how many are read, and the
     place of the first one not read yet (-1 once all are; 0 before any was opened) */
  function planState(marks) {
    const opened = marks.some(Boolean);
    return {opened, done: marks.filter(kind => kind === 'done').length, next: opened ? marks.findIndex(kind => kind !== 'done') : 0};
  }

  if (typeof module !== 'undefined' && module.exports) { module.exports = {readState, fraction, markOf, topicReturn, resumeTarget, planState}; return; }

  const doc = scope.document;
  const progress = scope.PreparationProgress;
  const zh = (doc.documentElement.lang || '').startsWith('zh');
  const lang = zh ? 'zh' : 'en';
  const say = (chinese, english) => (zh ? chinese : english);
  const base = new URL((scope.SITE && scope.SITE.prefix) || './', location.href);
  let headings = null, headingsLoading = null, otherHeadings = null, otherLoading = null;

  // On Back a note's head says how much was read as it did when the reader left, so the text under it stays at
  // the offset the browser returns them to (static/note-reading.js does the same for the line beside it). The page
  // they come back from saves its own place as it closes; that news (storage) arrives here and must not count.
  const headKey = 'cooking-agi:note-read:' + location.pathname;
  let headRead = null, headLeft;
  try {
    if (performance.getEntriesByType('navigation')[0].type === 'back_forward') headLeft = JSON.parse(sessionStorage.getItem(headKey)) || undefined;
  } catch {}

  function records() {
    try { return (progress && progress.getState && progress.getState()?.workspace?.records) || {}; } catch (error) { return {}; }
  }
  const headingsOf = language => fetch(new URL(`static/note-headings.${language}.json`, base)).then(r => (r.ok ? r.json() : {}))
    .catch(() => ({})).then(data => data || {});
  function loadHeadings() {
    if (headings || headingsLoading) return headingsLoading || Promise.resolve(headings);
    headingsLoading = headingsOf(lang).then(data => { headings = data; headingsLoading = null; return headings; });
    return headingsLoading;
  }
  /* the other language's sections, fetched once, and only when a position was recorded in that language */
  function loadOtherHeadings(states) {
    if (otherHeadings || otherLoading || !Object.values(states).some(s => s.furthestOther)) return;
    otherLoading = headingsOf(zh ? 'en' : 'zh').then(data => { otherHeadings = data; otherLoading = null; render(); });
  }

  /* every note this page links to with an id: title, href, topic (from the sidebar's tree) */
  function catalog() {
    const notes = new Map();
    doc.querySelectorAll('#side-directory .lib-tree a[data-progress-id]').forEach(link => {
      const topic = link.closest('.lib-topic');
      if (!notes.has(link.dataset.progressId)) {
        notes.set(link.dataset.progressId, {
          id: link.dataset.progressId, href: link.getAttribute('href'), current: link.classList.contains('active'),
          title: link.getAttribute('title') || link.textContent.trim(), short: (link.querySelector('.drawer-name') || link).textContent.trim(),
          topic: topic ? topic.dataset.topicName : '',
          updated: Date.parse(link.dataset.updated || '') || 0});
      }
    });
    return notes;
  }

  function mark(element, state, p, updated) {
    const kind = markOf(p);
    element.classList.toggle('is-done', kind === 'done');
    element.classList.toggle('is-half', kind === 'half');
    element.classList.toggle('is-saved', Boolean(state && state.saved));
    element.classList.toggle('is-new', Boolean(state && state.when && updated && updated > state.when + 36e5 * 24));
    if (kind === 'half') element.style.setProperty('--p', Math.max(.12, p).toFixed(2));
    else element.style.removeProperty('--p');
    // with no legend on screen, each mark says what it is when pointed at
    const markNode = element.querySelector(':scope > .lib-mark');
    if (markNode) {
      if (kind === 'done') markNode.title = say('读完', 'Read');
      else if (kind === 'half') markNode.title = say(`读到一半（${Math.round(p * 100)}%）`, `Half read (${Math.round(p * 100)}%)`);
      else markNode.removeAttribute('title');
    }
    const flagNode = element.querySelector(':scope > .lib-flags');
    if (flagNode) {
      const said = [];
      if (element.classList.contains('is-new')) said.push(say('读过之后有更新', 'Updated since you read it'));
      if (element.classList.contains('is-saved')) said.push(say('已收藏', 'Saved'));
      if (said.length) flagNode.title = said.join(say('，', ', '));
      else flagNode.removeAttribute('title');
    }
  }

  function el(tag, cls, text) {
    const node = doc.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    return node;
  }

  function when(ms) {
    const days = Math.floor((Date.now() - ms) / 864e5);
    if (days < 1) return new Date(ms).toTimeString().slice(0, 5);
    if (days < 2) return say('昨天', 'yesterday');
    if (days < 7) return say(`${days} 天前`, `${days} days ago`);
    const d = new Date(ms);
    return `${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
  }

  function item(note, state, p) {
    const link = el('a', 'lib-item' + (note.current ? ' is-here' : ''));
    link.href = note.href;
    const markSpan = el('span', 'lib-mark');
    markSpan.setAttribute('aria-hidden', 'true');
    const text = el('span', 'lib-item-text');
    text.append(el('strong', '', note.short));
    text.append(el('small', '', note.topic));
    const flags = el('span', 'lib-flags');
    flags.setAttribute('aria-hidden', 'true');
    link.append(markSpan, text, flags);
    mark(link, state, p, note.updated);
    return link;
  }

  function render() {
    const notes = catalog();
    const entries = records();
    const states = readState(entries, lang);
    const pOf = id => fraction(states[id], headings && headings[id], otherHeadings && otherHeadings[id]);
    loadOtherHeadings(states);

    // the marks on every note link in the sidebar, the home route and the topic page
    doc.querySelectorAll('.lib-tree a[data-progress-id], .home-start a[data-progress-id], [data-topic-row], [data-plan-row]').forEach(node => {
      const id = node.dataset.progressId;
      mark(node, states[id], pOf(id), Date.parse(node.dataset.updated || '') || 0);
    });

    // Recent: by last opened, grouped today / this week / earlier
    const recentBox = doc.querySelector('[data-lib-list="recent"]');
    const opened = [...notes.values()].filter(note => states[note.id] && states[note.id].when)
      .sort((a, b) => states[b.id].when - states[a.id].when);
    if (recentBox) {
      recentBox.replaceChildren();
      const now = new Date();
      const today = Date.UTC(now.getFullYear(), now.getMonth(), now.getDate()) - now.getTimezoneOffset() * 6e4;
      let last = '';
      opened.slice(0, 40).forEach(note => {
        const age = states[note.id].when;
        const band = age >= today ? say('今天', 'Today') : age >= today - 6 * 864e5 ? say('这周', 'This week') : say('更早', 'Earlier');
        if (band !== last) { recentBox.append(el('div', 'lib-section', band)); last = band; }
        const row = item(note, states[note.id], pOf(note.id));
        row.append(el('time', '', when(age)));
        recentBox.append(row);
      });
      const empty = doc.querySelector('[data-lib-empty="recent"]');
      if (empty) empty.hidden = opened.length > 0;
    }

    // Saved: grouped by topic, in catalogue order
    const saved = [...notes.values()].filter(note => states[note.id] && states[note.id].saved);
    const savedBox = doc.querySelector('[data-lib-list="saved"]');
    if (savedBox) {
      savedBox.replaceChildren();
      let last = null;
      saved.forEach(note => {
        if (note.topic !== last) {
          savedBox.append(el('div', 'lib-section', note.topic));
          last = note.topic;
        }
        savedBox.append(item(note, states[note.id], pOf(note.id)));
      });
      const empty = doc.querySelector('[data-lib-empty="saved"]');
      if (empty) empty.hidden = saved.length > 0;
    }

    // the home: a returning reader's first screen (the note to continue, the progress card), recently opened and saved
    const back = doc.querySelector('[data-home-back]');
    if (back) {
      doc.documentElement.classList.toggle('reader-back', opened.length > 0);    // as template.html decided before painting
      homeBack(back, entries, states, notes, opened, pOf);
    }
    const homeRecent = doc.querySelector('[data-lib-list="home-recent"]');
    if (homeRecent) homeRecent.replaceChildren(...opened.slice(0, 4).map(note => {
      const row = item(note, states[note.id], pOf(note.id));
      row.append(el('time', '', when(states[note.id].when)));
      return row;
    }));
    const homeSaved = doc.querySelector('[data-lib-list="home-saved"]');
    if (homeSaved) {
      homeSaved.replaceChildren(...saved.slice(0, 4).map(note => item(note, states[note.id], pOf(note.id))));
      const empty = doc.querySelector('[data-lib-empty="home-saved"]');
      if (empty) empty.hidden = saved.length > 0;
    }

    // a note's head: how far this browser got
    const tools = doc.querySelector('.note-tools[data-progress-id]');
    const readState_ = doc.querySelector('[data-read-state]');
    if (tools && readState_) {
      const p = headRead = headLeft ? headLeft.read : pOf(tools.dataset.progressId);
      readState_.hidden = p === null;
      if (p !== null) {
        readState_.replaceChildren();
        const ringSpan = el('span', 'lib-mark');
        const holder = el('span', p >= 1 ? 'is-done' : 'is-half');
        holder.style.setProperty('--p', Math.max(.12, p).toFixed(2));
        holder.append(ringSpan);
        readState_.append(holder, doc.createTextNode(p >= 1 ? say('读完了', 'Read') : say(`读到 ${Math.round(p * 100)}%`, `${Math.round(p * 100)}% read`)));
      }
    }

    topicPage(states, pOf);
    planPages(pOf);
    notesList(pOf);
  }

  /* ---------------------------------------------------------------- study plans (learn/plans/, study_plans.py)
     Read and half read mean what they mean on the topic pages. The counts, the route and the Continue button
     appear once one of the plan's notes has been opened in this browser; until then the page is the same for
     everyone and the button starts at the first note. */
  function planPages(pOf) {
    if (!headings) return;     // until each note's sections are known, a note read to the end looks half read
    const showProgress = (holder, opened) => holder.querySelectorAll('[data-plan-progress]').forEach(node => { node.hidden = !opened; });
    // the catalog: one count per plan
    doc.querySelectorAll('[data-plan-notes]').forEach(card => {
      const plan = planState(card.dataset.planNotes.split(' ').map(id => markOf(pOf(id))));
      showProgress(card, plan.opened);
      card.querySelectorAll('[data-plan-done]').forEach(node => { node.textContent = String(plan.done); });
    });
    doc.querySelectorAll('[data-study-plan]').forEach(root => {
      const rows = [...root.querySelectorAll('[data-plan-row]')];
      const marks = rows.map(row => markOf(pOf(row.dataset.progressId)));
      const plan = planState(marks);
      const next = plan.opened && plan.next >= 0 ? rows[plan.next] : null;
      const sectionOf = row => row.closest('[data-plan-section]').dataset.planSection;
      const done = {'': plan.done}, size = {};
      rows.forEach((row, index) => {
        const key = sectionOf(row);
        size[key] = (size[key] || 0) + 1;
        done[key] = (done[key] || 0) + (marks[index] === 'done' ? 1 : 0);
        row.classList.toggle('is-next', row === next);
      });
      root.classList.toggle('has-history', plan.opened);
      showProgress(root, plan.opened);
      root.querySelectorAll('[data-plan-done]').forEach(node => { node.textContent = String(done[node.dataset.planDone] || 0); });
      root.querySelectorAll('[data-plan-bar]').forEach(bar => bar.style.setProperty('--p', (plan.done / Math.max(1, rows.length)).toFixed(3)));
      // the route and the rail: finished sections, and the one the next note is in
      const current = next ? sectionOf(next) : '';
      const stops = [...root.querySelectorAll('[data-plan-stop]')];
      stops.forEach(stop => {
        const key = stop.dataset.planStop;
        stop.classList.toggle('is-done', plan.opened && done[key] === size[key]);
        stop.classList.toggle('is-current', key === current);
      });
      const reached = !plan.opened ? 0 : next ? stops.findIndex(stop => stop.dataset.planStop === current) : stops.length - 1;
      root.querySelector('[data-plan-route]')?.style.setProperty('--p', (reached / Math.max(1, stops.length - 1)).toFixed(4));
      root.querySelectorAll('[data-plan-index]').forEach(link => {
        const key = link.dataset.planIndex;
        link.classList.toggle('is-done', plan.opened && done[key] === size[key]);
        link.classList.toggle('is-current', key === current);
      });
      // one button: the first note, the first one not read yet, or the first again once all are read
      const go = root.querySelector('[data-plan-go]');
      if (go && rows.length) {
        const target = next || rows[0];
        go.href = target.href;
        go.querySelector('[data-plan-go-label]').textContent =
          (!plan.opened ? go.dataset.start : next ? go.dataset.continue : go.dataset.again) + target.dataset.planLabel;
      }
    });
  }

  /* ---------------------------------------------------------------- topic pages */
  const topicState = {filter: 'all', sort: 'order'};
  const originalHome = new Map();
  const topicReturnKey = 'cooking-agi:topic-return';
  const openDeep = new Set();    // core notes whose deep dives are unfolded on this topic page
  function topicPage(states, pOf) {
    const index = doc.querySelector('[data-topic-index]');
    if (!index) return;
    const rows = [...originalHome.keys()];
    const kind = row => {
      const id = row.dataset.progressId;
      return {p: pOf(id), saved: Boolean(states[id] && states[id].saved), when: (states[id] && states[id].when) || 0};
    };
    const counts = {all: rows.length, unread: 0, half: 0, done: 0, saved: 0};
    rows.forEach(row => {
      const k = kind(row);
      const m = markOf(k.p);
      if (!m) counts.unread += 1; else counts[m] += 1;
      if (k.saved) counts.saved += 1;
    });
    index.querySelectorAll('[data-topic-count]').forEach(node => { node.textContent = String(counts[node.dataset.topicCount]); });
    const bar = index.querySelector('[data-topic-progress]');
    if (bar) {
      const read = counts.done + counts.half;
      bar.hidden = read === 0;
      bar.querySelector('.topic-bar i').style.setProperty('--p', (counts.done / Math.max(1, rows.length)).toFixed(3));
      bar.querySelector('[data-topic-progress-text]').textContent = say(
        `读完 ${counts.done} 篇、读到一半 ${counts.half} 篇，共 ${rows.length} 篇`, `${counts.done} read, ${counts.half} half read, of ${rows.length}`);
    }
    const keep = row => {
      const k = kind(row);
      const m = markOf(k.p);
      return topicState.filter === 'all' || (topicState.filter === 'unread' ? !m : topicState.filter === 'saved' ? k.saved : m === topicState.filter);
    };
    const grouped = index.querySelector('[data-topic-groups]');
    const flat = index.querySelector('[data-topic-flat]');
    const none = index.querySelector('[data-topic-none]');
    const foldable = topicState.sort === 'order' && topicState.filter === 'all';
    let shown = 0;
    // a deep dive shows under its core note once that note is unfolded, or whenever a reading filter is on
    rows.forEach(row => {
      if (row.dataset.deepOf) row.classList.toggle('is-open', topicState.filter !== 'all' || openDeep.has(row.dataset.deepOf));
    });
    index.querySelectorAll('[data-deep-toggle]').forEach(button => {
      button.hidden = !foldable;
      button.setAttribute('aria-expanded', String(openDeep.has(button.dataset.deepToggle)));
    });
    const all = index.querySelector('[data-deep-all]');
    if (all) {
      all.hidden = !foldable;
      const toggles = [...index.querySelectorAll('[data-deep-toggle]')];
      const every = toggles.length > 0 && toggles.every(button => openDeep.has(button.dataset.deepToggle));
      all.setAttribute('aria-pressed', String(every));
      all.textContent = every ? say('全部收起', 'Fold all') : say('全部展开', 'Expand all');
    }
    if (topicState.sort === 'order') {
      if (flat.childElementCount) originalHome.forEach((home, row) => home.append(row));
      // the groups, in suggested order, with rows that pass the filter
      rows.forEach(row => {
        const ok = keep(row) && (!row.dataset.deepOf || row.classList.contains('is-open'));
        row.hidden = !ok;
        if (ok) shown += 1;
      });
      grouped.querySelectorAll('.topic-group').forEach(group => {
        group.hidden = ![...group.querySelectorAll('[data-topic-row]')].some(row => !row.hidden);
      });
      grouped.hidden = false;
      flat.hidden = true;
    } else {
      const key = {recent: row => -kind(row).when, updated: row => -(Date.parse(row.dataset.updated) || 0),
                   short: row => +row.dataset.minutes}[topicState.sort];
      const list = rows.sort((a, b) => key(a) - key(b) || a.dataset.order - b.dataset.order);
      list.forEach(row => { row.hidden = !keep(row); if (!row.hidden) shown += 1; });
      flat.replaceChildren(...list);
      grouped.hidden = true;
      flat.hidden = false;
    }
    if (none) none.hidden = shown > 0;
  }
  function setupTopicPage() {
    const index = doc.querySelector('[data-topic-index]');
    if (!index) return;
    index.querySelectorAll('[data-topic-row]').forEach(row => originalHome.set(row, row.parentElement));
    const filters = [...index.querySelectorAll('[data-topic-filter]')];
    const select = index.querySelector('[data-topic-sort]');
    const notePaths = new Map([...index.querySelectorAll('.topic-link')].map(link =>
      [new URL(link.href).pathname, link.closest('[data-topic-row]')]));
    let saved = history.state?.topicView;
    if (!saved && doc.referrer) {
      try {
        const last = JSON.parse(sessionStorage.getItem(topicReturnKey));
        const from = new URL(doc.referrer);
        const row = from.origin === location.origin && notePaths.get(from.pathname);
        const sibling = doc.querySelector('.topbar [data-language-switch]');
        if (from.origin === location.origin) saved = topicReturn(last, location.pathname, sibling && new URL(sibling.href).pathname,
          from.pathname, row?.dataset, scope.innerHeight);
      } catch {}
    }
    if (saved) {
      if (filters.some(button => button.dataset.topicFilter === saved.filter)) topicState.filter = saved.filter;
      if (select && [...select.options].some(option => option.value === saved.sort)) topicState.sort = saved.sort;
      if (Array.isArray(saved.open)) saved.open.forEach(id => openDeep.add(id));
    }
    let searchView;
    doc.addEventListener('notes:search-opening', () => {
      const bar = doc.querySelector('.topbar')?.getBoundingClientRect().bottom || 0;
      const row = [...originalHome.keys()].find(item => {
        const rect = item.getBoundingClientRect();
        return rect.height && rect.top >= bar && rect.top < scope.innerHeight;
      });
      searchView = {scroll: scope.scrollY, hash: location.hash, viaSearch: true};
      if (row) Object.assign(searchView, {id: row.dataset.progressId, top: row.getBoundingClientRect().top});
    });
    function remember(row, to, fromSearch) {
      const view = {...topicState, path: location.pathname, open: [...openDeep]};
      if (row && !fromSearch) {
        view.id = row.dataset.progressId;
        view.top = row.getBoundingClientRect().top;
      }
      if (to) {
        view.to = to;
        view.scroll = scope.scrollY;
        if (fromSearch && searchView) Object.assign(view, searchView);
        try { sessionStorage.setItem(topicReturnKey, JSON.stringify(view)); } catch {}
      }
      try { history.replaceState({...history.state, topicView: view}, ''); } catch {}
    }
    function updateFilters() {
      filters.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.topicFilter === topicState.filter)));
    }
    updateFilters();
    filters.forEach(button => button.addEventListener('click', () => {
      topicState.filter = button.dataset.topicFilter;
      updateFilters();
      remember();
      render();
    }));
    if (select) {
      select.value = topicState.sort;
      select.addEventListener('change', () => { topicState.sort = select.value; remember(); render(); });
    }
    index.querySelectorAll('[data-deep-toggle]').forEach(button => button.addEventListener('click', () => {
      const id = button.dataset.deepToggle;
      if (openDeep.has(id)) openDeep.delete(id); else openDeep.add(id);
      remember();
      render();
    }));
    const all = index.querySelector('[data-deep-all]');
    if (all) all.addEventListener('click', () => {
      const ids = [...index.querySelectorAll('[data-deep-toggle]')].map(button => button.dataset.deepToggle);
      const every = ids.every(id => openDeep.has(id));
      ids.forEach(id => { if (every) openDeep.delete(id); else openDeep.add(id); });
      remember();
      render();
    });
    doc.addEventListener('click', event => {
      if (event.defaultPrevented || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      const link = event.target.closest('.topic-link, .note-search-result, .study a.hit');
      if (!link) return;
      const destination = new URL(link.href);
      const fromSearch = link.matches('.note-search-result, .study a.hit');
      if (destination.origin !== location.origin || (!fromSearch && !notePaths.has(destination.pathname))) return;
      const row = notePaths.get(destination.pathname);
      remember(row?.offsetHeight ? row : null, destination.pathname, fromSearch);
    });
    scope.addEventListener('pageshow', event => {
      const view = event.persisted ? history.state?.topicView : saved;
      if (event.persisted) {
        doc.querySelector('dialog#note-search[open]')?.close();
        render();
      }
      if (!view || (location.hash && (!history.state?.topicView || view.hash !== location.hash))) return;
      requestAnimationFrame(() => {
        const row = [...originalHome.keys()].find(item => item.dataset.progressId === view.id);
        if (row?.offsetHeight && Number.isFinite(view.top))
          scope.scrollBy({top: row.getBoundingClientRect().top - view.top, behavior: 'instant'});
        else if (Number.isFinite(view.scroll)) scope.scrollTo({top: view.scroll, behavior: 'instant'});
      });
    });
  }

  /* ---------------------------------------------------------------- the progress card
     On the All notes list and a returning reader's home: how many notes are read in all, by group and by topic
     ([data-notes-read] "total", "group-<id>", "topic-<id>"), the bars that go with them, how many are half read,
     and one square per note. entries: [{id, group, topic}] in group order; marks: id -> 'done' | 'half' | ''. */
  function paintProgress(root, entries, marks) {
    const done = {}, size = {};
    let reading = 0;
    for (const entry of entries) {
      const m = marks.get(entry.id) || '';
      for (const key of ['total', 'group-all', `group-${entry.group}`, `topic-${entry.topic}`]) {
        size[key] = (size[key] || 0) + 1;
        if (m === 'done') done[key] = (done[key] || 0) + 1;
      }
      if (m === 'half') reading += 1;
    }
    root.querySelectorAll('[data-notes-read]').forEach(node => { node.textContent = String(done[node.dataset.notesRead] || 0); });
    root.querySelectorAll('[data-notes-bar]').forEach(bar => {
      const key = bar.dataset.notesBar;
      bar.style.setProperty('--p', ((done[key] || 0) / Math.max(1, size[key] || 0)).toFixed(4));
    });
    // the line under the count: how many are half read, else (before anything is read) what the squares are for
    const sub = root.querySelector('[data-notes-sub]');
    if (sub) {
      if (sub.dataset.first === undefined) sub.dataset.first = sub.textContent;
      sub.hidden = !reading && (Boolean(done.total) || !sub.dataset.first);
      sub.textContent = reading ? say(`${reading} 篇在读`, `${reading} in progress`) : sub.dataset.first;
    }
    const waffle = root.querySelector('[data-notes-waffle]');
    if (!waffle) return;
    if (waffle.childElementCount !== entries.length) waffle.replaceChildren(...entries.map(entry => {
      const square = el('i');
      square.dataset.group = entry.group;
      return square;
    }));
    entries.forEach((entry, index) => {
      const m = marks.get(entry.id) || '';
      waffle.children[index].classList.toggle('is-done', m === 'done');
      waffle.children[index].classList.toggle('is-half', m === 'half');
    });
  }

  /* ---------------------------------------------------------------- a returning reader's home (home_shelf.back)
     The note to continue: where this browser last was (resumeTarget), else the note opened last; its topic, how far
     along it is, and Continue at that section. The progress card counts every note in the sidebar's tree, which the
     card's topic-to-group map sorts into the groups; the topic columns below take the same counts. */
  let homeEntries = null;
  function homeBack(root, records_, states, notes, opened, pOf) {
    const groupOf = JSON.parse(root.querySelector('[data-home-progress]').dataset.topicGroups || '{}');
    if (!homeEntries) {
      const order = [...new Set(Object.values(groupOf))];
      const seen = new Set();
      homeEntries = [];
      doc.querySelectorAll('#side-directory .lib-topic').forEach(topic => topic.querySelectorAll('a[data-progress-id]').forEach(link => {
        if (seen.has(link.dataset.progressId) || !groupOf[topic.dataset.topic]) return;
        seen.add(link.dataset.progressId);
        homeEntries.push({id: link.dataset.progressId, topic: topic.dataset.topic, group: groupOf[topic.dataset.topic]});
      }));
      homeEntries.sort((a, b) => order.indexOf(a.group) - order.indexOf(b.group));
    }
    paintProgress(root.closest('.shelf-home') || root, homeEntries, new Map(homeEntries.map(entry => [entry.id, headings ? markOf(pOf(entry.id)) : ''])));
    const card = root.querySelector('[data-resume]');
    const next = continueTarget(root, records_, states, notes, opened, pOf);
    card.hidden = !next;
    if (!next) return;
    const {note, anchor} = next;
    const topic = doc.querySelector(`#side-directory .lib-tree a[data-progress-id="${note.id}"]`)?.closest('.lib-topic');
    card.dataset.group = (topic && groupOf[topic.dataset.topic]) || '';
    card.querySelector('[data-resume-topic]').textContent = topic?.querySelector('.lib-topic-link')?.textContent.trim() || note.topic;
    const glyph = topic?.querySelector('summary svg');
    card.querySelector('[data-resume-glyph]').replaceChildren(...(glyph ? [glyph.cloneNode(true)] : []));
    const title = card.querySelector('[data-resume-title]');
    title.textContent = note.title;
    title.href = note.href;
    card.querySelector('#shelf-resume').href = note.href + (anchor ? '#' + encodeURIComponent(anchor) : '');
    card.querySelector('[data-resume-top]').href = note.href;
    const sections = headings && headings[note.id] ? Object.entries(headings[note.id]) : [];
    const at = sections.findIndex(([key]) => key === anchor);
    const p = pOf(note.id) || 0;
    card.querySelector('[data-resume-bar]').style.setProperty('--p', (at >= 0 ? (at + 1) / sections.length : p).toFixed(3));
    // where in it: the section, else how far the other language got, else that it was only opened
    card.querySelector('[data-resume-at]').textContent = at >= 0
      ? `${card.dataset.section.replace('{i}', at + 1).replace('{n}', sections.length)} · ${sections[at][1]}`
      : p > .08 ? say(`读到 ${Math.round(p * 100)}%`, `${Math.round(p * 100)}% read`) : card.dataset.opened;
  }

  /* the note to continue: where this browser last was, unless that note is read to the end; then the latest note
     still half read, then the first plan's next note, and only then the finished one */
  function continueTarget(root, records_, states, notes, opened, pOf) {
    const last = resumeTarget(records_, states, notes) || (opened[0] ? {note: opened[0], anchor: states[opened[0].id].anchor || ''} : null);
    if (!last || !headings || markOf(pOf(last.note.id)) !== 'done') return last;
    const half = opened.find(note => markOf(pOf(note.id)) === 'half');
    if (half) return {note: half, anchor: states[half.id].anchor || ''};
    const row = [...root.querySelectorAll('[data-plan-row]')].find(link => markOf(pOf(link.dataset.progressId)) !== 'done');
    const planned = row && notes.get(row.dataset.progressId);
    return planned ? {note: planned, anchor: ''} : last;
  }

  /* ---------------------------------------------------------------- the All notes list (topics/, notes_list.py)
     The group cards, topic chips, reading status, deep-dive switch and filter box narrow one list of every note.
     The counts, the bars, one square per note and each note's mark come from this browser's records (once each
     note's sections are known, as for the plans). The view is kept in the history entry, so coming back to the list
     keeps it, and the group or topic is written into the address (#shelf-<group>, #topic-<id>). */
  const listState = {group: 'all', topic: 'all', status: 'all', query: ''};
  const listText = new Map();
  let listRows = [];
  function notesList(pOf) {
    const root = doc.querySelector('[data-notes-list]');
    if (!root) return;
    const marks = new Map(listRows.map(row => [row.dataset.progressId, headings ? markOf(pOf(row.dataset.progressId)) : '']));
    const markOfRow = new Map(listRows.map(row => [row, marks.get(row.dataset.progressId)]));
    paintProgress(root, listRows.map(row => ({id: row.dataset.progressId, group: row.dataset.group, topic: row.dataset.topic})), marks);
    if (headings) listRows.forEach(row => {
      const m = markOfRow.get(row);
      const p = pOf(row.dataset.progressId);
      row.classList.toggle('is-done', m === 'done');
      row.classList.toggle('is-half', m === 'half');
      if (m === 'half') row.style.setProperty('--p', Math.max(.12, p).toFixed(2));
      else row.style.removeProperty('--p');
      row.querySelector('.nl-said').textContent = m === 'done' ? say('已读', 'Read')
        : m === 'half' ? say(`读到 ${Math.round(p * 100)}%`, `${Math.round(p * 100)}% read`) : '';
    });

    // the view: which notes the group and topic hold, then the switch, the status and the words typed
    const deep = root.querySelector('[data-notes-deep]').checked;
    const held = listRows.filter(row => (listState.group === 'all' || row.dataset.group === listState.group)
      && (listState.topic === 'all' || row.dataset.topic === listState.topic));
    const listed = held.filter(row => deep || !row.dataset.deepOf);
    const counts = {all: listed.length, unread: 0, half: 0, done: 0};
    listed.forEach(row => { counts[markOfRow.get(row) || 'unread'] += 1; });
    root.querySelectorAll('[data-notes-count]').forEach(node => { node.textContent = String(counts[node.dataset.notesCount]); });
    const words = listState.query.toLowerCase().split(/\s+/).filter(Boolean);
    const shown = new Set(listed.filter(row => {
      const m = markOfRow.get(row);
      const status = listState.status === 'all' || (listState.status === 'unread' ? !m : m === listState.status);
      return status && words.every(word => listText.get(row).includes(word));
    }));
    listRows.forEach(row => { row.hidden = !shown.has(row); });
    root.querySelectorAll('[data-notes-section]').forEach(section => {
      section.hidden = ![...section.querySelectorAll('[data-note-row]')].some(row => !row.hidden);
    });
    root.querySelector('[data-notes-shown]').textContent = say(`显示 ${shown.size} / ${held.length} 篇`, `${shown.size} of ${held.length} notes`);
    root.querySelector('[data-notes-none]').hidden = shown.size > 0;
    root.querySelectorAll('[data-notes-group]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.notesGroup === listState.group));
    });
    root.querySelectorAll('[data-notes-topic]').forEach(chip => {
      chip.hidden = listState.group !== 'all' && chip.dataset.group !== undefined && chip.dataset.group !== listState.group;
      chip.setAttribute('aria-pressed', String(chip.dataset.notesTopic === listState.topic));
    });
    root.querySelectorAll('[data-notes-status]').forEach(button => {
      button.setAttribute('aria-pressed', String(button.dataset.notesStatus === listState.status));
    });
  }
  function setupNotesList() {
    const root = doc.querySelector('[data-notes-list]');
    if (!root) return;
    listRows = [...root.querySelectorAll('[data-note-row]')];
    listRows.forEach(row => listText.set(row, `${row.querySelector('.nl-name').textContent} ${row.querySelector('.nl-q').textContent}`.toLowerCase()));
    const deep = root.querySelector('[data-notes-deep]');
    const query = root.querySelector('[data-notes-query]');
    const groups = [...root.querySelectorAll('[data-notes-group]')].map(button => button.dataset.notesGroup);
    const topics = [...root.querySelectorAll('[data-notes-topic]')].map(chip => chip.dataset.notesTopic);
    const statuses = [...root.querySelectorAll('[data-notes-status]')].map(button => button.dataset.notesStatus);
    function fromAddress() {
      const hash = decodeURIComponent(location.hash.slice(1));
      if (hash.startsWith('shelf-') && groups.includes(hash.slice(6))) Object.assign(listState, {group: hash.slice(6), topic: 'all'});
      else if (hash.startsWith('topic-') && topics.includes(hash.slice(6))) Object.assign(listState, {group: 'all', topic: hash.slice(6)});
    }
    const hashOf = () => (listState.topic !== 'all' ? `#topic-${listState.topic}` : listState.group !== 'all' ? `#shelf-${listState.group}` : '');
    // the language switch opens the other edition on the same group or topic
    const language = doc.querySelector('.topbar [data-language-switch]');
    const carry = () => {
      if (!language) return;
      const url = new URL(language.href);
      url.hash = hashOf();
      language.href = url.href;
    };
    // after language.js has aimed it at a heading (its own click listener), before the browser follows it
    doc.addEventListener('click', event => { if (language && event.target.closest?.('[data-language-switch]') === language) carry(); });
    function keep(address) {
      try {
        history.replaceState({...history.state, notesView: {...listState, deep: deep.checked}}, '',
          address ? location.pathname + location.search + hashOf() : undefined);
      } catch {}
      carry();
      render();
    }
    const saved = history.state?.notesView;
    if (saved) {
      if (groups.includes(saved.group)) listState.group = saved.group;
      if (topics.includes(saved.topic)) listState.topic = saved.topic;
      if (statuses.includes(saved.status)) listState.status = saved.status;
      if (typeof saved.query === 'string') listState.query = saved.query;
      deep.checked = saved.deep === true;
    } else fromAddress();
    query.value = listState.query;
    carry();
    root.querySelectorAll('[data-notes-group]').forEach(button => button.addEventListener('click', () => {
      Object.assign(listState, {group: button.dataset.notesGroup, topic: 'all'});
      keep(true);
    }));
    root.querySelectorAll('[data-notes-topic]').forEach(chip => chip.addEventListener('click', () => {
      listState.topic = chip.dataset.notesTopic;
      keep(true);
    }));
    root.querySelectorAll('[data-notes-status]').forEach(button => button.addEventListener('click', () => {
      listState.status = button.dataset.notesStatus;
      keep(false);
    }));
    deep.addEventListener('change', () => keep(false));
    query.addEventListener('input', () => { listState.query = query.value; keep(false); });
    root.querySelector('[data-notes-clear]').addEventListener('click', () => {
      Object.assign(listState, {group: 'all', topic: 'all', status: 'all', query: ''});
      query.value = '';
      deep.checked = false;
      keep(true);
    });
    scope.addEventListener('hashchange', () => { fromAddress(); keep(false); });
  }

  function searchReturnLink() {
    const head = doc.querySelector('.article-head .crumbs');
    if (!head || !doc.referrer) return;
    try {
      const last = JSON.parse(sessionStorage.getItem(topicReturnKey));
      const from = new URL(doc.referrer);
      if (!last?.viaSearch || from.origin !== location.origin || last.to !== location.pathname || last.path !== from.pathname) return;
      const topic = [...doc.querySelectorAll('.lib-topic-link')].find(link => bothEditions(new URL(link.href).pathname, last.path));
      if (!topic) return;
      // the sidebar row shows the topic's short name; its title holds the full one
      const link = el('a', 'topic-return-link', say('← 回到刚才的目录：', '← Back to your place in ') + (topic.title || topic.textContent).trim());
      link.href = from.origin + from.pathname;
      head.before(link);
    } catch {}
  }

  /* ---------------------------------------------------------------- the sidebar's views */
  const VIEW_KEY = 'cooking-agi:side-view';
  function setupViews() {
    const tabs = [...doc.querySelectorAll('[data-lib-view]')];
    if (!tabs.length) return;
    function show(view, focus) {
      tabs.forEach(tab => {
        const on = tab.dataset.libView === view;
        tab.setAttribute('aria-selected', String(on));
        tab.tabIndex = on ? 0 : -1;
        if (on && focus) tab.focus();
      });
      doc.querySelectorAll('[data-lib-panel]').forEach(panel => { panel.hidden = panel.dataset.libPanel !== view; });
      try { localStorage.setItem(VIEW_KEY, view); } catch (error) { /* private mode: the choice lasts this page */ }
    }
    tabs.forEach((tab, i) => {
      tab.addEventListener('click', () => show(tab.dataset.libView));
      tab.addEventListener('keydown', event => {
        if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
        event.preventDefault();
        const next = tabs[(i + (event.key === 'ArrowRight' ? 1 : tabs.length - 1)) % tabs.length];
        show(next.dataset.libView, true);
      });
    });
    let saved = 'topics';
    try { saved = localStorage.getItem(VIEW_KEY) || 'topics'; } catch (error) { /* keep Topics */ }
    if (tabs.some(tab => tab.dataset.libView === saved)) show(saved);
  }

  setupViews();
  setupTopicPage();
  setupNotesList();
  searchReturnLink();
  render();
  loadHeadings().then(render);
  scope.addEventListener('pageshow', event => { if (event.persisted && doc.getElementById('shelf-resume')) render(); });
  scope.addEventListener('pagehide', () => {
    if (!doc.querySelector('.note-tools[data-progress-id]')) return;
    try { sessionStorage.setItem(headKey, JSON.stringify({read: headRead})); } catch {}
  });
  scope.addEventListener('notes:prep-storage', render);
  scope.addEventListener('notes:prep-restored', () => { headLeft = undefined; render(); });
  scope.addEventListener('notes:bookmark-action', () => setTimeout(render, 0));
  scope.addEventListener('storage', render);
}(typeof window !== 'undefined' ? window : globalThis));
