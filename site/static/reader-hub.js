/* Reader hub: reading history, saved notes, settings, and the Star notice.

   Everything is stored in the shared progress envelope (workspace records), so
   it travels with the existing JSON backup and never leaves the browser:
     reads-YYYYMMDD   {notes: {note-id: count}, updatedAt}   one record per local day
     reading-total    {total, since, updatedAt}               every counted read, all time
     reader-settings  {history, mascot, buddy, starAskedOn, starDone, snoozedUntil, updatedAt}
   A page counts as read once per load, after it has been visible for 15 seconds.
   Days older than 90 are emptied (not deleted), so merges stay timestamp-based;
   the all-time total keeps counting past that window.
   No network request except the site's own public note catalog. */
(function (scope) {
  'use strict';
  const DAY = 'reads-';
  const DAY_KEY = /^reads-\d{8}$/;
  const TOTAL = 'reading-total';
  const SETTINGS = 'reader-settings';
  const KEEP_DAYS = 90;
  const WEEKS = 13;
  const MAX_PER_DAY = 200;
  const MAX_TOTAL = 9999999;
  const NOTE = /^note-[a-f0-9]{16}$/;
  const MASCOT_STATES = ['open', 'collapsed', 'hidden'];

  const pad = value => String(value).padStart(2, '0');
  function dayKey(date) {
    return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}`;
  }
  const civil = date => `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
  function fromKey(key) {
    const digits = key.slice(DAY.length);
    return new Date(Number(digits.slice(0, 4)), Number(digits.slice(4, 6)) - 1, Number(digits.slice(6, 8)));
  }
  function daysBetween(earlier, later) {
    return Math.round((new Date(later.getFullYear(), later.getMonth(), later.getDate()) -
      new Date(earlier.getFullYear(), earlier.getMonth(), earlier.getDate())) / 86400000);
  }
  const sum = notes => Object.values(notes || {}).reduce((total, count) => total + (Number.isInteger(count) && count > 0 ? count : 0), 0);

  function settings(records) {
    const record = records?.[SETTINGS] || {};
    return {
      history: record.history !== false,
      mascot: MASCOT_STATES.includes(record.mascot) ? record.mascot : 'collapsed',
      buddy: record.buddy === 'hidden' ? 'hidden' : 'shown',
      starAskedOn: typeof record.starAskedOn === 'string' ? record.starAskedOn : '',
      starDone: record.starDone === true,
      snoozedUntil: typeof record.snoozedUntil === 'string' ? record.snoozedUntil : ''
    };
  }

  /* All-time reads and the day counting started. Never less than the days still
     on record, so an import of older days cannot make the total look smaller. */
  function lifetime(records, today) {
    let kept = 0, earliest = '';
    for (const [key, record] of Object.entries(records || {})) {
      if (!DAY_KEY.test(key) || !sum(record?.notes)) continue;
      kept += sum(record.notes);
      const day = civil(fromKey(key));
      if (!earliest || day < earliest) earliest = day;
    }
    const record = records?.[TOTAL];
    const stored = Number.isSafeInteger(record?.total) && record.total > 0 ? record.total : 0;
    const since = typeof record?.since === 'string' && record.since && (!earliest || record.since <= earliest) ? record.since : (earliest || civil(today));
    return {total: Math.max(stored, kept), since};
  }

  /* Changes that add one read of noteId on date, and empty days past the window. */
  function increment(records, noteId, date, at) {
    if (!NOTE.test(noteId)) return {};
    const key = DAY + dayKey(date);
    const notes = Object.assign({}, records?.[key]?.notes || {});
    if (!(noteId in notes) && Object.keys(notes).length >= MAX_PER_DAY) return {};
    notes[noteId] = Math.min(9999, (Number.isInteger(notes[noteId]) ? notes[noteId] : 0) + 1);
    const changes = {[key]: {notes, updatedAt: at}};
    for (const [other, record] of Object.entries(records || {})) {
      if (!DAY_KEY.test(other) || other === key || !Object.keys(record?.notes || {}).length) continue;
      if (daysBetween(fromKey(other), date) >= KEEP_DAYS) changes[other] = {notes: {}, updatedAt: at};
    }
    const total = lifetime(records, date);
    changes[TOTAL] = {total: Math.min(MAX_TOTAL, total.total + 1), since: total.since, updatedAt: at};
    return changes;
  }

  /* Changes that empty every reading day and restart the all-time total. */
  function clear(records, at, date = new Date()) {
    const changes = Object.fromEntries(Object.keys(records || {})
      .filter(key => DAY_KEY.test(key) && Object.keys(records[key]?.notes || {}).length)
      .map(key => [key, {notes: {}, updatedAt: at}]));
    changes[TOTAL] = {total: 0, since: civil(date), updatedAt: at};
    return changes;
  }

  /* Today, this week (Monday first), the last 13 weeks, the streak, the all-time
     total and recently read notes, from the records alone. */
  function summarize(records, today) {
    const days = new Map();
    for (const [key, record] of Object.entries(records || {})) {
      if (!DAY_KEY.test(key)) continue;
      const age = daysBetween(fromKey(key), today);
      if (age < 0 || age >= KEEP_DAYS) continue;
      days.set(age, record?.notes || {});
    }
    const reads = age => (age >= 0 ? sum(days.get(age)) : 0);
    const dateAt = age => new Date(today.getFullYear(), today.getMonth(), today.getDate() - age);
    const weekday = (today.getDay() + 6) % 7;
    const cell = age => ({date: dateAt(age), total: reads(age), future: age < 0, old: age >= KEEP_DAYS});

    const weekNotes = new Set();
    for (let age = 0; age <= weekday; age++) {
      for (const [id, count] of Object.entries(days.get(age) || {})) if (count > 0) weekNotes.add(id);
    }
    const weekDays = Array.from({length: 7}, (_, index) => cell(weekday - index));
    let lastWeek = 0;
    for (let age = weekday + 1; age <= weekday + 7; age++) lastWeek += reads(age);

    const heat = Array.from({length: WEEKS}, (_, column) =>
      Array.from({length: 7}, (_, row) => cell(weekday - row + (WEEKS - 1 - column) * 7)));
    let streak = 0;
    for (let age = reads(0) ? 0 : 1; age < KEEP_DAYS && reads(age) > 0; age++) streak++;

    const todayNotes = Object.entries(days.get(0) || {}).filter(([, count]) => count > 0).sort((a, b) => b[1] - a[1]);
    const recent = new Map();
    [...days.entries()].sort((a, b) => a[0] - b[0]).forEach(([age, notes]) => {
      for (const [id, count] of Object.entries(notes)) {
        if (!count) continue;
        const item = recent.get(id) || {id, lastAge: age, total: 0};
        item.total += count;
        item.lastAge = Math.min(item.lastAge, age);
        recent.set(id, item);
      }
    });
    return {
      today: {total: sum(Object.fromEntries(todayNotes)), notes: todayNotes},
      week: {total: weekDays.reduce((total, day) => total + day.total, 0), notes: weekNotes.size, days: weekDays, last: lastWeek},
      heat,
      span: heat.flat().reduce((total, day) => total + day.total, 0),
      streak,
      lifetime: lifetime(records, today),
      recent: [...recent.values()].sort((a, b) => a.lastAge - b.lastAge || b.total - a.total)
    };
  }

  // An older bookmarks-only backup ({format: 'cooking-agi-bookmarks', saved: [page paths]}).
  // Paths map to note IDs through the catalog; unknown or malformed entries are skipped and
  // nothing already saved is touched. Returns null for any other file.
  function legacyBookmarks(parsed, notes, current, at) {
    if (!parsed || parsed.format !== 'cooking-agi-bookmarks' || !Array.isArray(parsed.saved)) return null;
    const byPath = new Map(Object.entries(notes || {}).map(([id, note]) => [note && note.source, id]));
    const changes = {};
    for (const path of parsed.saved.slice(0, 1000)) {
      const id = typeof path === 'string' ? byPath.get(path) : undefined;
      if (id && !current['bookmark-' + id]?.saved) changes['bookmark-' + id] = {saved: true, updatedAt: at};
    }
    return changes;
  }

  function lastPosition(records, notes, language) {
    const prefix = `position-${language}-`;
    return Object.entries(records || {}).flatMap(([key, record]) => {
      if (!key.startsWith(prefix)) return [];
      const id = key.slice(prefix.length);
      if (!NOTE.test(id) || !notes?.[id]?.pages?.[language] || typeof record?.anchor !== 'string'
        || !/^[\p{L}\p{N}_:.-]{1,180}$/u.test(record.anchor) || !Number.isFinite(Date.parse(record.updatedAt))) return [];
      return [{id, anchor: record.anchor, updatedAt: record.updatedAt}];
    }).sort((first, second) => Date.parse(second.updatedAt) - Date.parse(first.updatedAt))[0] || null;
  }

  /* Notes this browser has opened: any read still on record (the last 90 days) or a saved
     reading position. Opening is not finishing, and the page copy says so. */
  const POSITION = /^position-(?:zh|en)-(note-[a-f0-9]{16})$/;
  function openedNotes(records) {
    const ids = new Set();
    for (const [key, record] of Object.entries(records || {})) {
      if (DAY_KEY.test(key)) {
        for (const [id, count] of Object.entries(record?.notes || {})) if (NOTE.test(id) && Number.isInteger(count) && count > 0) ids.add(id);
      } else {
        const match = POSITION.exec(key);
        if (match && typeof record?.anchor === 'string') ids.add(match[1]);
      }
    }
    return ids;
  }

  /* The Foundations tracks (data from the build: [{id, name, href, stops: [{id, title, href}]}])
     with each stop marked opened or not, the count, and the first stop not yet opened. */
  function trackProgress(tracks, opened) {
    return (Array.isArray(tracks) ? tracks : []).filter(track => track && Array.isArray(track.stops)).map(track => {
      const stops = track.stops.map(stop => Object.assign({}, stop, {opened: opened.has(stop.id)}));
      return Object.assign({}, track, {stops, opened: stops.filter(stop => stop.opened).length, next: stops.find(stop => !stop.opened) || null});
    });
  }

  /* Where a note sits on the tracks: the first track that has it as a stop. */
  function stopOf(tracks, id) {
    for (const track of tracks || []) {
      const index = (track.stops || []).findIndex(stop => stop.id === id);
      if (index >= 0) return {track, number: index + 1, total: track.stops.length};
    }
    return null;
  }

  const api = {DAY, TOTAL, SETTINGS, KEEP_DAYS, WEEKS, dayKey, settings, lifetime, increment, clear, summarize, legacyBookmarks, lastPosition,
    openedNotes, trackProgress, stopOf};
  if (typeof module !== 'undefined' && module.exports) { module.exports = api; return; }
  scope.ReaderHub = api;

  /* ---------------------------------------------------------------- page UI */
  const progress = scope.PreparationProgress;
  if (!progress) return;
  const zh = (document.documentElement.lang || '').startsWith('zh');
  const say = (chinese, english) => (zh ? chinese : english);
  const lang = zh ? 'zh' : 'en';
  const base = new URL((scope.SITE && scope.SITE.prefix) || './', location.href);
  const repoLink = document.querySelector('.repo-btn');
  const repo = repoLink ? repoLink.href : 'https://github.com/tianyi-zhang-02/cooking-agi';
  // the note this page shows: its tools row carries the note's progress ID (sidebar links carry other notes' IDs)
  const pageNote = document.querySelector('.note-tools[data-progress-id]')?.dataset.progressId || '';
  const reduce = () => scope.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const records = () => progress.getState()?.workspace?.records || {};
  const now = () => new Date().toISOString();
  const todayKey = () => civil(new Date());
  let catalog = null;
  let catalogLoading = null;
  // the home cover (a returning reader) and the My reading page draw from the same records
  const returning = document.querySelector('[data-reader-return]');
  const pageRoot = document.querySelector('[data-reader-page]');
  const readTracks = node => { try { return JSON.parse(node?.dataset.tracks || '[]'); } catch { return []; } };
  const readingPage = new URL(zh ? 'my-reading.html' : 'my-reading.en.html', base).href;

  function write(changes, action) {
    if (!Object.keys(changes).length && !action) return true;
    let persisted;
    try { persisted = progress.updateWorkspace(changes, action)?.persisted !== false; } catch { return false; }
    if (persisted) {
      for (const [key, record] of Object.entries(changes)) {
        if (/^bookmark-note-[a-f0-9]{16}$/.test(key) && typeof record.saved === 'boolean')
          scope.dispatchEvent(new CustomEvent('notes:bookmark-action', {detail: {noteId: key.slice(9), saved: record.saved}}));
      }
    }
    return persisted;
  }
  function saveSettings(patch) {
    const current = settings(records());
    const saved = write({[SETTINGS]: Object.assign({}, current, patch, {updatedAt: now()})});
    if (!saved) status.textContent = say('没能保存设置，请检查浏览器存储。', 'Could not save this setting; please check browser storage.');
    // other widgets on this page (the study buddy) follow these settings
    scope.dispatchEvent(new CustomEvent('notes:reader-settings'));
    return saved;
  }
  function loadCatalog() {
    if (catalog) return Promise.resolve(catalog);
    const shared = progress.getCatalog && progress.getCatalog();
    if (shared) { catalog = shared; return Promise.resolve(catalog); }
    if (!catalogLoading) {
      catalogLoading = fetch(new URL('static/prep-progress-catalog.json', base)).then(response => {
        if (!response.ok) throw Error('catalog');
        return response.json();
      }).then(value => { catalog = value; return value; }).catch(() => null);
    }
    return catalogLoading;
  }
  function pageOf(id) {
    const note = catalog?.notes?.[id];
    const page = note?.pages?.[lang] || note?.pages?.zh || note?.pages?.en;
    return page ? {title: page.title, href: new URL(page.url, base).href} : null;
  }
  const el = (tag, attributes = {}, children = []) => {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attributes)) {
      if (key === 'text') node.textContent = value;
      else if (value !== false && value !== null && value !== undefined) node.setAttribute(key, value === true ? '' : value);
    }
    for (const child of [].concat(children)) if (child) node.append(child);
    return node;
  };
  // Class toggles are visual only, so environments without classList simply skip them.
  const mark = (node, name, on = true) => { if (node && node.classList) node.classList.toggle(name, on); };
  const svg = (tag, attributes = {}) => {
    const node = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    return node;
  };
  // Interface icons are Lucide 0.469.0 (ISC, site/static/LUCIDE-LICENSE.txt): one 24-unit grid and stroke.
  const lucide = (size, paths, attributes = {}) => {
    const node = svg('svg', {viewBox: '0 0 24 24', width: String(size), height: String(size), fill: 'none', stroke: 'currentColor',
      'stroke-width': '2', 'stroke-linecap': 'round', 'stroke-linejoin': 'round', 'aria-hidden': 'true', ...attributes});
    for (const d of paths) node.append(svg('path', {d}));
    return node;
  };
  const CLOSE = ['M18 6 6 18', 'm6 6 12 12'];
  const STAR = 'M11.525 2.295a.53.53 0 0 1 .95 0l2.31 4.679a2.123 2.123 0 0 0 1.595 1.16l5.166.756a.53.53 0 0 1 .294.904l-3.736 3.638a2.123 2.123 0 0 0-.611 1.878l.882 5.14a.53.53 0 0 1-.771.56l-4.618-2.428a2.122 2.122 0 0 0-1.973 0L6.396 21.01a.53.53 0 0 1-.77-.56l.881-5.139a2.122 2.122 0 0 0-.611-1.879L2.16 9.795a.53.53 0 0 1 .294-.906l5.165-.755a2.122 2.122 0 0 0 1.597-1.16z';

  /* Count this page once it has been visible for 15 seconds. The visible time
     keeps running afterwards so the drawer can show it live. */
  const COUNT_AFTER = 15000;
  const reading = {visible: 0, since: document.visibilityState === 'visible' ? Date.now() : 0, counted: false, failed: false};
  const visibleFor = () => reading.visible + (reading.since ? Date.now() - reading.since : 0);
  function tickReading() {
    if (!pageNote) return;
    if (document.visibilityState === 'visible') { if (!reading.since) reading.since = Date.now(); }
    else if (reading.since) { reading.visible += Date.now() - reading.since; reading.since = 0; }
    if (reading.counted || reading.failed || !settings(records()).history || visibleFor() < COUNT_AFTER) return;
    const changes = increment(records(), pageNote, new Date(), now());
    reading.counted = Object.keys(changes).length > 0 && write(changes);
    reading.failed = !reading.counted;
    render();
  }

  /* ------------------------------------------------------------- the drawer */
  const toggle = el('button', {type: 'button', class: 'icon-btn reader-hub-toggle', 'aria-label': say('我的阅读', 'My reading'),
    'aria-haspopup': 'dialog', 'aria-controls': 'reader-hub', 'aria-expanded': 'false'});
  const icon = lucide(18, ['m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z']);
  toggle.append(icon, el('span', {class: 'reader-hub-label', text: say('我的阅读', 'My reading')}),
    el('span', {class: 'reader-hub-badge', hidden: true, 'aria-hidden': 'true'}));
  const right = document.querySelector('.topbar-right');
  const themeButton = document.querySelector('.icon-btn.theme');
  if (right) right.insertBefore(toggle, themeButton || null);

  const tabs = [['reading', say('最近读过', 'Recently read')], ['saved', say('收藏的笔记', 'Saved notes')], ['settings', say('设置', 'Settings')]];
  const drawer = el('aside', {id: 'reader-hub', class: 'reader-hub', role: 'dialog', 'aria-labelledby': 'reader-hub-title', hidden: true});
  const close = el('button', {type: 'button', class: 'reader-hub-close', 'aria-label': say('关闭', 'Close')}, [lucide(16, CLOSE)]);
  const tabList = el('div', {class: 'reader-hub-tabs', role: 'tablist', 'aria-label': say('我的阅读', 'My reading')});
  const panels = {};
  for (const [name, label] of tabs) {
    tabList.append(el('button', {type: 'button', role: 'tab', id: `reader-tab-${name}`, 'aria-controls': `reader-panel-${name}`,
      'aria-selected': name === 'reading' ? 'true' : 'false', tabindex: name === 'reading' ? '0' : '-1', 'data-tab': name, text: label}));
    panels[name] = el('section', {class: 'reader-hub-panel', role: 'tabpanel', id: `reader-panel-${name}`,
      'aria-labelledby': `reader-tab-${name}`, hidden: name !== 'reading'});
  }
  const status = el('p', {class: 'reader-hub-status', role: 'status', 'aria-live': 'polite'});
  const quickBackup = el('div', {class: 'reader-hub-quick-backup'}, [backupRow(true)]);
  drawer.append(el('div', {class: 'reader-hub-nav'}, [
    el('header', {class: 'reader-hub-head'}, [el('h2', {id: 'reader-hub-title', text: say('我的阅读', 'My reading')}), close]),
    el('p', {class: 'reader-hub-intro'}, [el('span', {text: say('接着读，或回到收藏的笔记。', 'Pick up your reading, or return to a saved note.') + ' '}),
      el('a', {class: 'reader-hub-page-link', href: readingPage, text: say('打开「我的阅读」页', 'Open the My reading page')})]),
    tabList, quickBackup, status]), ...Object.values(panels),
    el('p', {class: 'reader-hub-local', text: say('记录只保存在这个浏览器。换浏览器、设备或清理数据前，请先导出备份。导入会合并已有记录，不会上传文件。',
      'Records stay in this browser. Export a backup before switching browsers or devices, or clearing browser data. Importing merges existing records; no file is uploaded.')}));
  document.body.append(drawer);

  // One small tooltip for every chart mark in the drawer.
  const tip = el('div', {class: 'reader-hub-tip', role: 'tooltip', hidden: true});
  drawer.append(tip);
  drawer.addEventListener('pointerover', event => {
    const mark = event.target.closest?.('[data-tip]');
    if (!mark) { tip.hidden = true; return; }
    tip.textContent = mark.getAttribute('data-tip');
    tip.hidden = false;
    const box = mark.getBoundingClientRect(), frame = drawer.getBoundingClientRect();
    const x = Math.min(frame.width - 12 - tip.offsetWidth / 2, Math.max(12 + tip.offsetWidth / 2, box.left + box.width / 2 - frame.left));
    tip.style.left = `${x}px`;
    tip.style.top = `${box.top - frame.top + drawer.scrollTop - 8}px`;
  });
  drawer.addEventListener('pointerleave', () => { tip.hidden = true; });
  drawer.addEventListener('scroll', () => { tip.hidden = true; }, {passive: true});

  let active = 'reading';
  function select(name) {
    active = name;
    tabList.querySelectorAll('[role="tab"]').forEach(tab => {
      const on = tab.dataset.tab === name;
      tab.setAttribute('aria-selected', String(on));
      tab.tabIndex = on ? 0 : -1;
    });
    for (const [key, panel] of Object.entries(panels)) panel.hidden = key !== name;
    quickBackup.hidden = name === 'settings';
    render();
  }
  tabList.addEventListener('click', event => { const tab = event.target.closest('[data-tab]'); if (tab) select(tab.dataset.tab); });
  tabList.addEventListener('keydown', event => {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault();
    const order = tabs.map(([name]) => name);
    const next = event.key === 'Home' ? order[0] : event.key === 'End' ? order[order.length - 1]
      : order[(order.indexOf(active) + (event.key === 'ArrowRight' ? 1 : order.length - 1)) % order.length];
    select(next);
    tabList.querySelector(`[data-tab="${next}"]`).focus();
  });
  function open(tab) {
    if (tab) select(tab);
    drawer.hidden = false;
    toggle.setAttribute('aria-expanded', 'true');
    loadCatalog().then(render);
    render();
    close.focus();
  }
  function shut() {
    drawer.hidden = true;
    toggle.setAttribute('aria-expanded', 'false');
    toggle.focus();
  }
  if (pageRoot) {
    toggle.setAttribute('aria-current', 'page');
    toggle.removeAttribute('aria-haspopup');
    toggle.removeAttribute('aria-expanded');
    toggle.removeAttribute('aria-controls');
  }
  toggle.addEventListener('click', () => {
    if (pageRoot) { scope.scrollTo?.({top: 0, behavior: reduce() ? 'auto' : 'smooth'}); return; }
    if (drawer.hidden) open(); else shut();
  });
  close.addEventListener('click', shut);
  document.addEventListener('keydown', event => { if (event.key === 'Escape' && !drawer.hidden) shut(); });
  document.addEventListener('click', event => {
    // Use the path from dispatch time: a button that re-rendered itself is no longer inside the drawer.
    const path = event.composedPath();
    if (!drawer.hidden && !path.includes(drawer) && !path.includes(toggle) && !(themeButton && path.includes(themeButton))) shut();
  });

  const dateLabel = date => (zh ? `${date.getMonth() + 1}月${date.getDate()}日` : date.toLocaleDateString('en', {month: 'short', day: 'numeric'}));
  const longDate = date => (date.getFullYear() === new Date().getFullYear() ? dateLabel(date)
    : zh ? `${date.getFullYear()}年${dateLabel(date)}` : date.toLocaleDateString('en', {year: 'numeric', month: 'short', day: 'numeric'}));
  const WEEKDAYS = zh ? ['一', '二', '三', '四', '五', '六', '日'] : ['M', 'T', 'W', 'T', 'F', 'S', 'S'];
  const fullDay = date => (zh ? `${dateLabel(date)} 周${WEEKDAYS[(date.getDay() + 6) % 7]}` : date.toLocaleDateString('en', {weekday: 'short', month: 'short', day: 'numeric'}));
  const times = count => say(`${count} 次`, `${count} ${count === 1 ? 'read' : 'reads'}`);
  const number = value => value.toLocaleString(zh ? 'zh-CN' : 'en');
  function noteLink(id, extra) {
    const page = pageOf(id);
    const item = el('li');
    item.append(page ? el('a', {href: page.href, text: page.title}) : el('span', {class: 'reader-hub-unknown', text: say('（目录里没有这篇）', '(not in the current catalog)')}));
    if (extra) item.append(el('small', {text: extra}));
    return item;
  }

  function resumeCard(state) {
    const position = lastPosition(state, catalog?.notes, lang);
    if (!position) return null;
    const page = pageOf(position.id);
    const target = new URL(page.href);
    target.hash = position.anchor;
    return el('section', {class: 'reader-hub-resume', 'aria-label': say('继续阅读', 'Continue reading')}, [
      el('div', {}, [el('p', {class: 'reader-hub-resume-label', text: say('上次保存的阅读位置', 'Your saved reading position')}),
        el('h3', {text: page.title}), el('p', {class: 'reader-hub-resume-hint', text: say('打开已记录的章节位置。', 'Opens the section saved in this browser.')})]),
      el('a', {class: 'reader-hub-continue', href: target.href, text: say('继续阅读', 'Continue reading')})
    ]);
  }

  /* Numbers count up from what was last shown, so a new read visibly lands. */
  const shown = {};
  function countTo(node, key, value) {
    const from = shown[key] ?? 0;
    shown[key] = value;
    if (from === value || reduce() || typeof scope.requestAnimationFrame !== 'function' || typeof performance === 'undefined') { node.textContent = number(value); return; }
    node.textContent = number(from);
    const start = performance.now();
    const step = time => {
      const progress = Math.min(1, (time - start) / 700);
      node.textContent = number(Math.round(from + (value - from) * (1 - Math.pow(1 - progress, 3))));
      if (progress < 1 && node.isConnected) scope.requestAnimationFrame(step);
    };
    scope.requestAnimationFrame(step);
  }

  function tile(key, label, value, note) {
    const strong = el('strong');
    countTo(strong, key, value);
    return el('div', {class: `reader-hub-tile is-${key}`}, [el('span', {text: label}), strong, el('small', {text: note})]);
  }

  const currentTitle = () => (pageOf(pageNote)?.title || document.querySelector('main h1, h1')?.textContent || document.title).trim();

  /* The live card on a note page: a ring that fills over the first 15 seconds,
     then this note's count for today and the time spent on this visit. */
  const live = {};
  function liveCard() {
    const ring = svg('svg', {class: 'reader-hub-ring', viewBox: '0 0 36 36', 'aria-hidden': 'true'});
    live.arc = svg('circle', {class: 'arc', cx: '18', cy: '18', r: '15', pathLength: '100', 'stroke-dasharray': '100', 'stroke-dashoffset': '100'});
    ring.append(svg('circle', {class: 'track', cx: '18', cy: '18', r: '15'}), live.arc, svg('path', {class: 'check', d: 'M12.5 18.5l3.8 3.8 7.4-8'}));
    live.line = el('span', {class: 'reader-hub-live-line'});
    live.clock = el('span', {class: 'reader-hub-live-clock', 'aria-label': say('这次在这页停留的时间', 'Time on this page this visit')});
    live.card = el('div', {class: 'reader-hub-live'}, [ring,
      el('div', {class: 'reader-hub-live-text'}, [el('small', {text: say('正在读', 'Reading now')}), el('strong', {text: currentTitle()}), live.line]),
      live.clock]);
    return live.card;
  }
  function updateLive() {
    if (!live.card?.isConnected) return;
    const spent = visibleFor();
    const fill = reading.counted ? 1 : Math.min(1, spent / COUNT_AFTER);
    live.arc.setAttribute('stroke-dashoffset', String(100 - fill * 100));
    live.arc.style.opacity = fill > .03 ? '1' : '0';
    mark(live.card, 'is-counted', reading.counted);
    const seconds = Math.floor(spent / 1000);
    live.clock.textContent = `${Math.floor(seconds / 60)}:${pad(seconds % 60)}`;
    if (reading.failed) {
      live.line.textContent = say('本次记录未保存，请检查浏览器存储。', 'This visit was not saved; please check browser storage.');
    } else if (!reading.counted) {
      const left = Math.max(1, Math.ceil((COUNT_AFTER - spent) / 1000));
      live.line.textContent = say(`再读 ${left} 秒记一次`, `Counts in ${left}s`);
    } else {
      const count = summarize(records(), new Date()).today.notes.find(([id]) => id === pageNote)?.[1] || 0;
      live.line.textContent = count ? say(`已记一次 · 这篇今天读了 ${count} 次`, `Counted · ${count}× today`) : say('这次打开没有计入', 'Not counted this visit');
    }
  }

  /* This week, Monday to Sunday: one bar per day, today in the accent. */
  function weekChart(week, fresh) {
    const width = 336, height = 112, base = 86, slot = width / 7, bar = 22;
    const average = week.last / 7;
    const peak = Math.max(1, average, ...week.days.map(day => day.total));
    const chart = svg('svg', {class: 'reader-hub-week', viewBox: `0 0 ${width} ${height}`, role: 'img',
      'aria-label': say(`本周每天的阅读次数，共 ${week.total} 次；上周日均 ${average.toFixed(1)} 次`,
        `Reads each day this week: ${week.total} in total; last week averaged ${average.toFixed(1)} a day`)});
    chart.append(svg('line', {class: 'baseline', x1: '0', x2: String(width), y1: String(base + .5), y2: String(base + .5)}));
    week.days.forEach((day, index) => {
      const x = index * slot + (slot - bar) / 2;
      const today = !day.future && index === week.days.findLastIndex(item => !item.future);
      const group = svg('g', {class: ['day', today ? 'is-today' : '', day.future ? 'is-future' : '', day.total ? 'has-reads' : '', today && fresh ? 'is-new' : ''].join(' ').trim(),
        'data-tip': day.future ? fullDay(day.date) : `${fullDay(day.date)} · ${times(day.total)}`});
      group.append(svg('rect', {class: 'hit', x: String(index * slot), y: '0', width: String(slot), height: String(height)}));
      if (day.total) {
        const h = Math.max(6, (base - 18) * day.total / peak), r = 4, top = base - h;
        group.append(svg('path', {class: 'bar', d: `M${x} ${base}V${top + r}q0 -${r} ${r} -${r}h${bar - 2 * r}q${r} 0 ${r} ${r}V${base}z`}));
        const value = svg('text', {class: 'value', x: String(x + bar / 2), y: String(top - 5), 'text-anchor': 'middle'});
        value.textContent = String(day.total);
        group.append(value);
      } else {
        group.append(svg('rect', {class: 'stub', x: String(x), y: String(base - 2), width: String(bar), height: '2', rx: '1'}));
      }
      const label = svg('text', {class: 'label', x: String(x + bar / 2), y: String(height - 6), 'text-anchor': 'middle'});
      label.textContent = WEEKDAYS[index];
      group.append(label);
      chart.append(group);
    });
    if (average > 0) {
      const y = String(base - (base - 18) * average / peak);
      chart.append(svg('line', {class: 'average', x1: '0', x2: String(width), y1: y, y2: y}));
    }
    return chart;
  }

  /* The last 13 weeks as a contribution-style grid: columns are weeks, rows
     Monday to Sunday, darker means more reads. */
  function heatmap(summary, fresh) {
    const cell = 18, gap = 4, left = 22, top = 16, step = cell + gap;
    const width = left + summary.heat.length * step - gap, height = top + 7 * step - gap;
    const peak = Math.max(1, ...summary.heat.flat().map(day => day.total));
    const grid = svg('svg', {class: 'reader-hub-heat', viewBox: `0 0 ${width} ${height}`, role: 'img',
      'aria-label': say(`近 ${WEEKS} 周的阅读，共 ${summary.span} 次`, `Reading over the last ${WEEKS} weeks: ${summary.span} reads`)});
    [0, 2, 4].forEach(row => {
      const label = svg('text', {class: 'axis', x: '0', y: String(top + row * step + cell - 5)});
      label.textContent = zh ? WEEKDAYS[row] : ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'][row];
      grid.append(label);
    });
    let lastLabel = -3;
    summary.heat.forEach((column, index) => {
      const monday = column[0].date;
      const previous = summary.heat[index - 1]?.[0].date;
      if ((!previous || previous.getMonth() !== monday.getMonth()) && index - lastLabel >= 3 && index <= summary.heat.length - 2) {
        const month = svg('text', {class: 'axis', x: String(left + index * step), y: '10'});
        month.textContent = zh ? `${monday.getMonth() + 1}月` : monday.toLocaleDateString('en', {month: 'short'});
        grid.append(month);
        lastLabel = index;
      }
      column.forEach((day, row) => {
        if (day.future) return;
        const level = day.total ? Math.min(4, Math.ceil(4 * day.total / peak)) : 0;
        const today = index === summary.heat.length - 1 && row === column.findLastIndex(item => !item.future);
        const square = svg('rect', {class: `level-${level}${day.old ? ' is-old' : ''}${today ? ' is-today' : ''}${today && fresh ? ' is-new' : ''}`,
          x: String(left + index * step), y: String(top + row * step), width: String(cell), height: String(cell), rx: '4',
          'data-tip': `${fullDay(day.date)} · ${day.old ? say('超出 90 天，已清理', 'older than 90 days') : times(day.total)}`});
        grid.append(square);
      });
    });
    return grid;
  }

  let lastToday = null;
  let activityOpen = false;
  function renderReading(panel, state) {
    panel.replaceChildren();
    const config = settings(state);
    const summary = summarize(state, new Date());
    const resume = resumeCard(state);
    if (resume) panel.append(resume);
    if (!config.history) {
      const enable = el('button', {type: 'button', class: 'reader-hub-button', text: say('打开阅读记录', 'Turn on reading history')});
      enable.addEventListener('click', () => {
        const saved = saveSettings({history: true});
        status.textContent = saved ? '' : say('没能保存设置，请检查浏览器存储。', 'Could not save this setting; please check browser storage.');
        render();
      });
      panel.append(el('p', {class: 'reader-hub-empty', text: say('阅读计数已关闭。已有记录和收藏仍然保留。', 'Reading counts are off. Existing history and saved notes are kept.')}), enable);
    }
    panel.append(el('h3', {text: say('最近读过', 'Recently read')}));
    if (summary.recent.length) {
      panel.append(el('ul', {class: 'reader-hub-list'}, summary.recent.slice(0, 20).map(item => noteLink(item.id,
        item.lastAge === 0 ? say('今天', 'Today') : item.lastAge === 1 ? say('昨天', 'Yesterday')
          : say(`${item.lastAge} 天前`, `${item.lastAge} days ago`)))));
    } else {
      panel.append(el('p', {class: 'reader-hub-empty', text: config.history
        ? pageRoot ? say('还没有阅读记录。打开一篇笔记读上 15 秒，它就会出现在这里。收藏的笔记在下面。', 'No reading history yet. Spend 15 seconds on a note and it will appear here. Your saved notes are further down.')
          : say('还没有阅读记录。打开一篇笔记读上 15 秒，它就会出现在这里。收藏的笔记可以在旁边的标签里找到。', 'No reading history yet. Spend 15 seconds on a note and it will appear here. Your saved notes have their own tab.')
        : say('还没有阅读记录。打开阅读计数后，读过的笔记会出现在这里。', 'No reading history yet. Turn on reading counts to record the notes you read.')}));
    }
    const activity = el('details', {class: 'reader-hub-activity', open: activityOpen});
    activity.append(el('summary', {text: say('阅读统计', 'Reading activity')}),
      el('p', {class: 'reader-hub-empty', text: say('这里只记录阅读次数，不代表掌握程度。', 'These are reading counts, not measures of mastery.')}));
    activity.addEventListener('toggle', () => { activityOpen = activity.open; });
    renderActivity(activity, state, summary);
    panel.append(activity);
    updateLive();
  }

  function renderActivity(panel, state, summary) {
    const fresh = lastToday !== null && summary.today.total > lastToday;
    lastToday = summary.today.total;
    const since = new Date(...summary.lifetime.since.split('-').map((part, index) => Number(part) - (index === 1 ? 1 : 0)));
    if (pageNote && settings(state).history) panel.append(liveCard());
    panel.append(el('div', {class: 'reader-hub-tiles'}, [
      tile('today', say('今天', 'Today'), summary.today.total, say(`${summary.today.notes.length} 篇`, `${summary.today.notes.length} ${summary.today.notes.length === 1 ? 'note' : 'notes'}`)),
      tile('week', say('本周', 'This week'), summary.week.total, say(`上周 ${summary.week.last} 次`, `${summary.week.last} last week`)),
      tile('total', say('累计', 'All time'), summary.lifetime.total, summary.lifetime.total ? say(`自 ${longDate(since)}`, `since ${longDate(since)}`) : say('尚无阅读记录', 'No reads recorded'))
    ]));

    const section = (title, aside, body) => el('section', {class: 'reader-hub-card'}, [
      el('header', {}, [el('h3', {text: title}), aside ? el('span', {text: aside}) : null]), ...[].concat(body)]);
    const average = summary.week.last / 7;
    const key = average > 0 ? el('span', {class: 'reader-hub-key'}, [el('i', {'aria-hidden': 'true'}),
      document.createTextNode(say(`上周日均 ${average.toFixed(1)}`, `last week ${average.toFixed(1)}/day`))]) : null;
    panel.append(el('section', {class: 'reader-hub-card'}, [
      el('header', {}, [el('h3', {text: say('本周每天', 'Each day this week')}), key]), weekChart(summary.week, fresh)]));
    const legend = el('div', {class: 'reader-hub-legend', 'aria-hidden': 'true'}, [el('span', {text: say('少', 'Less')}),
      ...[0, 1, 2, 3, 4].map(level => el('i', {class: `level-${level}`})), el('span', {text: say('多', 'More')})]);
    panel.append(section(say(`近 ${WEEKS} 周`, `Last ${WEEKS} weeks`),
      [say(`${summary.span} 次`, `${summary.span} reads`), summary.streak > 1 ? say(`连续 ${summary.streak} 天`, `${summary.streak}-day streak`) : ''].filter(Boolean).join(' · '),
      [heatmap(summary, fresh), legend]));

    if (summary.today.notes.length) {
      panel.append(el('h3', {text: say('今天读过', 'Read today')}),
        el('ul', {class: 'reader-hub-list'}, summary.today.notes.slice(0, 12).map(([id, count]) => noteLink(id, say(`${count} 次`, `${count}×`)))));
    }
  }

  const group = (title, rows, aside) => [
    el('div', {class: 'reader-hub-group-head'}, [el('h3', {text: title}), aside ? el('span', {text: aside}) : null]),
    el('div', {class: 'reader-hub-group'}, rows)];

  function renderSaved(panel, state) {
    panel.replaceChildren();
    const setSaved = (id, value) => {
      const ok = write({['bookmark-' + id]: {saved: value, updatedAt: now()}});
      status.textContent = ok ? (value ? say('已收藏。', 'Saved.') : say('已取消收藏。', 'Removed from saved notes.')) : say('没能保存，浏览器可能禁止了本地存储。', 'Could not save; browser storage may be blocked.');
      scope.dispatchEvent(new Event('notes:prep-storage'));
      render();
    };
    const saved = Object.entries(state).filter(([key, record]) => key.startsWith('bookmark-') && record?.saved)
      .sort((a, b) => String(b[1].updatedAt).localeCompare(String(a[1].updatedAt)));
    if (!saved.length) {
      panel.append(el('p', {class: 'reader-hub-empty', text: say('还没有收藏。在笔记标题下点「收藏本页」，就会出现在这里。', 'Nothing saved yet. Use “Save this page” under a note’s title and it will appear here.')}));
      return;
    }
    panel.append(...group(say('收藏的笔记', 'Saved notes'), [el('ul', {class: 'reader-hub-list'}, saved.slice(0, 100).map(([key, record]) => {
      const id = key.slice('bookmark-'.length);
      const when = Date.parse(record.updatedAt);
      const item = noteLink(id, !Number.isFinite(when) ? '' : dayKey(new Date(when)) === dayKey(new Date()) ? say('今天', 'today') : longDate(new Date(when)));
      const title = pageOf(id)?.title || id;
      const remove = el('button', {type: 'button', class: 'reader-hub-remove', 'aria-label': say(`取消收藏：${title}`, `Remove saved note: ${title}`)}, [lucide(14, CLOSE)]);
      remove.addEventListener('click', () => setSaved(id, false));
      item.append(remove);
      return item;
    }))], String(saved.length)));
  }

  // the colour options; their values live in palettes.css, the default in style.css
  const PALETTES = [['', say('夜空（默认）', 'Night sky (default)')], ['eyecare', say('护眼绿', 'Eye-care green')], ['sepia', say('纸书', 'Sepia')],
    ['morandi', say('莫兰迪', 'Morandi')], ['nighthawk', say('夜航', 'Night flight')], ['flexoki', 'Flexoki'], ['everforest', 'Everforest'],
    ['solarized', 'Solarized'], ['gruvbox', 'Gruvbox'], ['rosepine', 'Rosé Pine'], ['kon', say('紺紙金泥', 'Indigo & gold')], ['seiji', say('青磁', 'Celadon')],
    ['firefly', say('萤火', 'Firefly')]];
  const TEXT_SIZES = [['s', say('小', 'S')], ['', say('标准', 'M')], ['l', say('大', 'L')], ['xl', say('特大', 'XL')]];

  function backupRow(compact = false) {
    const exportButton = el('button', {type: 'button', class: 'reader-hub-chip', text: say('导出', 'Export')});
    const importButton = el('button', {type: 'button', class: 'reader-hub-chip', text: say('导入', 'Import')});
    const file = el('input', {type: 'file', accept: 'application/json,.json', hidden: true, 'aria-label': say('选择备份文件', 'Choose a backup file')});
    exportButton.addEventListener('click', () => {
      try {
        const text = progress.exportBackup();
        const url = URL.createObjectURL(new Blob([text], {type: 'application/json'}));
        const link = el('a', {href: url, download: 'agi-notes-backup-' + dayKey(new Date()) + '.json', hidden: true});
        drawer.append(link);
        try { link.click(); } finally {
          link.remove();
          setTimeout(() => URL.revokeObjectURL(url), 1000);
        }
        status.textContent = say('已导出备份：收藏、阅读记录和阅读位置都在里面。', 'Backup exported: saved notes, reading history and positions.');
      } catch {
        status.textContent = say('没能导出：浏览器里的记录暂时读不出来，或下载不可用。', 'Could not export: the records cannot be read right now, or downloads are unavailable.');
      }
    });
    importButton.addEventListener('click', () => file.click());
    file.addEventListener('change', async () => {
      const chosen = file.files && file.files[0];
      file.value = '';
      if (!chosen) return;
      try {
        if (chosen.size > 2 * 1024 * 1024) throw Error('size');
        const text = await chosen.text();
        let parsed = null;
        try { parsed = JSON.parse(text); } catch {}
        let changes = null;
        if (parsed?.format === 'cooking-agi-bookmarks') {
          const currentCatalog = await loadCatalog();
          if (!currentCatalog?.notes) throw Error('catalog');
          changes = legacyBookmarks(parsed, currentCatalog.notes, records(), now());
        }
        if (changes) {
          const ok = write(changes, say('导入收藏', 'Imported saved notes'));
          status.textContent = ok ? say(`已导入 ${Object.keys(changes).length} 篇收藏，原有记录都保留。`, `Imported ${Object.keys(changes).length} saved notes; everything already here is kept.`)
            : say('没能保存导入的收藏，浏览器可能禁止了本地存储。', 'Could not save the imported notes; browser storage may be blocked.');
        } else {
          const result = progress.importBackup(text);
          status.textContent = result.persisted
            ? say(`备份已合并，现在共有 ${result.bookmarks} 篇收藏；同一条记录保留较新的那份。`, `Backup merged: ${result.bookmarks} saved notes now; where both had a record, the newer one was kept.`)
            : say('备份读出来了，但浏览器没能保存。请检查存储空间后再试。', 'The backup was read, but the browser could not save it. Check storage and try again.');
        }
      } catch {
        status.textContent = say('没能读取这份备份。请选择本站导出的 JSON 文件（不超过 2 MB）；已有记录没有变。', 'Could not read this backup. Choose a JSON file exported by this site (up to 2 MB); nothing here was changed.');
      }
      scope.dispatchEvent(new Event('notes:prep-storage'));
      render();
    });
    return el('div', {class: 'reader-hub-setting', 'data-backup-row': true}, [
      el('div', {class: 'reader-hub-setting-text'}, [el('strong', {text: say('备份与恢复', 'Backup & restore')}),
        compact ? null : el('small', {text: say('收藏、阅读记录和阅读位置都在里面。换浏览器或设备前先导出，到新地方再导入；导入是合并，不会删掉已有记录。', 'Saved notes, reading history and positions. Export before switching browsers or devices, then import there; importing merges and never deletes anything.')})]),
      el('div', {class: 'reader-hub-backup'}, [exportButton, importButton, file])]);
  }

  function renderSettings(panel, state) {
    panel.replaceChildren();
    const config = settings(state);
    const row = (label, hint, control, tag = 'div', attributes = {}) => el(tag, Object.assign({class: 'reader-hub-setting'}, attributes),
      [el('div', {class: 'reader-hub-setting-text'}, [el('strong', {text: label}), hint ? el('small', {text: hint}) : null]), control]);
    const history = el('button', {type: 'button', role: 'switch', class: 'reader-hub-switch', 'aria-checked': String(config.history), 'aria-label': say('记录阅读次数', 'Count my reading')});
    history.addEventListener('click', () => { saveSettings({history: !config.history}); render(); });
    const segment = (label, options, current, choose) => {
      const box = el('div', {class: 'reader-hub-segment', role: 'radiogroup', 'aria-label': label});
      for (const [value, text] of options) {
        const option = el('button', {type: 'button', role: 'radio', 'aria-checked': String(value === current), text});
        option.addEventListener('click', () => choose(value));
        box.append(option);
      }
      return box;
    };
    const theme = segment(say('主题', 'Theme'), [['dark', say('深色', 'Dark')], ['light', say('浅色', 'Light')]],
      document.documentElement.dataset.theme === 'light' ? 'light' : 'dark',
      value => { if ((value === 'light') !== (document.documentElement.dataset.theme === 'light')) themeButton?.click(); render(); });
    const root = document.documentElement;
    const palettes = el('div', {class: 'reader-hub-palettes', role: 'radiogroup', 'aria-label': say('配色', 'Colours')});
    for (const [value, name] of PALETTES) {
      const option = el('button', {type: 'button', role: 'radio', class: 'reader-hub-palette', 'data-palette-option': value || 'night',
        'aria-checked': String((root.dataset.palette || '') === value)}, [el('span', {class: 'reader-hub-swatch', 'aria-hidden': 'true'}), el('span', {text: name})]);
      option.addEventListener('click', () => { scope.dispatchEvent(new CustomEvent('notes:palette', {detail: value})); render(); });
      palettes.append(option);
    }
    const textSize = segment(say('字号', 'Text size'), TEXT_SIZES, root.dataset.text || '',
      value => { scope.dispatchEvent(new CustomEvent('notes:text-size', {detail: value})); render(); });
    const star = segment(say('页脚的 Star 链接', 'Star link in the footer'), [['collapsed', say('显示', 'Show')], ['hidden', say('隐藏', 'Hide')]],
      config.mascot === 'hidden' ? 'hidden' : 'collapsed',
      value => {
        saveSettings({mascot: value, snoozedUntil: '', ...(value === 'collapsed' ? {starDone: false} : {})});
        render();
      });
    const buddy = segment(say('学习小伙伴', 'Study buddy'), [['shown', say('显示', 'Show')], ['hidden', say('隐藏', 'Hide')]],
      config.buddy, value => { saveSettings({buddy: value}); render(); });
    const backup = backupRow();
    let armed = false;
    const wipeLabel = el('strong', {text: say('清空阅读记录', 'Clear reading history')});
    const wipe = el('button', {type: 'button', class: 'reader-hub-setting is-danger reader-hub-danger'}, [el('div', {class: 'reader-hub-setting-text'}, [wipeLabel,
      el('small', {text: say('包括累计次数；收藏和阅读位置不受影响。', 'Includes the all-time total; saved notes and reading positions stay.')})])]);
    wipe.addEventListener('click', () => {
      if (!armed) { armed = true; wipeLabel.textContent = say('再点一次确认清空', 'Select again to confirm'); mark(wipe, 'is-armed'); return; }
      const saved = write(clear(records(), now()), say('清空阅读记录', 'Cleared reading history'));
      status.textContent = saved
        ? say('阅读记录和累计次数已清空，收藏和阅读位置没有变。', 'Reading history cleared, including the all-time total. Saved notes and reading positions are unchanged.')
        : say('没能保存清空操作。浏览器存储可能不可用或已满，请检查后重试。', 'Could not save the cleared history. Browser storage may be unavailable or full; please check and try again.');
      render();
    });
    panel.append(
      ...group(say('备份与恢复', 'Backup & restore'), [backup]),
      ...group(say('阅读', 'Reading'), [row(say('记录阅读次数', 'Count my reading'), say('一篇笔记在前台读满 15 秒记一次，只存在这个浏览器。', 'A note counts after 15 visible seconds; kept in this browser only.'), history)]),
      ...group(say('外观与提示', 'Look and notices'), [
        row(say('主题', 'Theme'), say('和顶栏的切换按钮是同一个设置。', 'Same as the toggle in the top bar.'), theme),
        row(say('字号', 'Text size'), say('只放大笔记正文，导航大小不变。', 'Only the note text changes; navigation stays the same.'), textSize),
        row(say('配色', 'Colours'), say('默认是原来的夜空配色。换一套只影响这个浏览器，深色浅色都跟着变。', 'The night-sky colours are the default. A choice stays in this browser and works in both themes.'), palettes, 'div', {'data-palette-row': true}),
        row(say('Star 提示', 'Star notice'), say('偶尔在右下角提醒一次。', 'An occasional notice in the corner.'), star),
        row(say('学习小伙伴', 'Study buddy'), say('右下角的小窗，跟着时间和节日变化。', 'The little window in the corner that follows the time of day.'), buddy)]),
      ...group(say('清理记录', 'Clear history'), [wipe]));
  }

  /* ------------------------------------------- tracks, the cover and the My reading page */
  const savedCount = state => Object.entries(state).filter(([key, record]) => key.startsWith('bookmark-') && record?.saved).length;
  const stopLabel = (number, total) => say(`第 ${number} 站，共 ${total} 站`, `stop ${number} of ${total}`);

  /* One row per track: its name, a thin bar with one segment per stop (ink once opened), the
     count, and on a track already started, a link to the next stop. */
  function trackRows(tracks) {
    return el('ol', {class: 'reader-tracks'}, tracks.map(track => {
      const bar = el('span', {class: 'reader-track-bar', 'aria-hidden': 'true'}, track.stops.map(stop =>
        el('i', {class: stop.opened ? 'is-on' : '', title: stop.title})));
      const count = `${track.opened}/${track.stops.length}`;
      const name = track.href ? el('a', {href: track.href, text: track.name}) : el('span', {text: track.name});
      const spoken = el('span', {class: 'reader-sr', text: say(`，打开过 ${track.opened} 站，共 ${track.stops.length} 站`, `, ${track.opened} of ${track.stops.length} stops opened`)});
      // only a track already started says where to go next; the others link from their name
      const next = track.opened && track.next ? el('a', {class: 'reader-track-next', href: track.next.href,
        text: say(`下一站：${track.next.title} →`, `Next: ${track.next.title} →`)}) : null;
      return el('li', {class: track.opened ? 'has-opened' : ''}, [el('span', {class: 'reader-track-name'}, [name, spoken]), bar,
        el('span', {class: 'reader-track-count', 'aria-hidden': 'true', text: count}), next]);
    }));
  }
  const tracksNote = () => el('p', {class: 'reader-tracks-note', text: say('深色的段是在这个浏览器里打开过的站，不代表已经读完。',
    'Dark segments are stops you have opened in this browser, not ones you have finished.')});

  /* The note to pick up: the last saved position, else the note read most recently. */
  function pickUp(state, tracks) {
    const position = lastPosition(state, catalog?.notes, lang);
    const id = position ? position.id : summarize(state, new Date()).recent.find(item => pageOf(item.id))?.id;
    const page = id && pageOf(id);
    if (!page) return null;
    const target = new URL(page.href);
    if (position) target.hash = position.anchor;
    const place = stopOf(tracks, id);
    return {href: target.href, title: page.title, positioned: Boolean(position), id, anchor: position ? position.anchor : '',
      meta: place ? `${place.track.name} · ${stopLabel(place.number, place.total)}` : ''};
  }
  /* The section a saved position points at, by its heading (static/note-headings.<lang>.json,
     written by the build). Loaded once, and only when a position is on record. */
  let headingsLoading = null;
  function sectionName(id, anchor) {
    if (!headingsLoading) {
      headingsLoading = fetch(new URL(`static/note-headings.${lang}.json`, base))
        .then(response => (response.ok ? response.json() : {})).catch(() => ({}));
    }
    return headingsLoading.then(headings => headings?.[id]?.[anchor] || '');
  }
  /* Hairlines, no box. An ember dot says "you stopped here"; the title is ink, then the section
     the position points at, and one filled ink button to go on. */
  function continueCard(item, cls) {
    const label = item.positioned ? say('接着上次读', 'Pick up where you left off') : say('最近读过', 'Recently read');
    const section = el('span', {class: `${cls}-section`, hidden: true});
    if (item.positioned) sectionName(item.id, item.anchor).then(name => {
      if (!name) return;
      section.textContent = say(`读到“${name}”`, `You were at “${name}”`);
      section.hidden = false;
    });
    return el('a', {class: cls, href: item.href}, [
      el('span', {class: `${cls}-label`}, [el('i', {class: 'reader-here', 'aria-hidden': 'true'}),
        el('span', {text: item.meta ? `${label} · ${item.meta}` : label})]),
      el('strong', {text: item.title}),
      section,
      el('span', {class: `${cls}-go`, text: say('继续读 →', 'Continue →')})]);
  }

  /* The home cover: the stop strip. Stops this browser has opened read bright; the red line and the
     readout move to where a returning reader stopped (the last reading position, else the first stop
     not yet opened), and the track cards count the stops opened. The strip itself is built by the
     build; this only toggles classes and fills the readout. */
  let returnReady = false;
  function renderReturn() {
    if (!returning || !returnReady) return;
    const state = records();
    const opened = openedNotes(state);
    const tracks = trackProgress(readTracks(returning), opened);
    const item = pickUp(state, tracks);
    const show = Boolean(item) || tracks.some(track => track.opened);
    mark(document.documentElement, 'reader-back', show);
    const bars = Array.from(returning.querySelectorAll('.strip-bar[data-progress-id]'));
    for (const bar of bars) bar.classList.toggle('is-opened', opened.has(bar.dataset.progressId));
    const atItem = item ? bars.find(bar => bar.dataset.progressId === item.id) : null;
    const started = tracks.find(track => track.opened && track.next);
    const atNext = started ? bars.find(bar => bar.dataset.progressId === started.next.id) : null;
    const here = (show && (atItem || atNext)) || bars[0];
    for (const bar of bars) bar.classList.toggle('is-here', bar === here);
    if (here) {
      const pos = returning.querySelector('[data-strip-pos]');
      const where = returning.querySelector('[data-strip-where]');
      const go = returning.querySelector('[data-strip-go]');
      if (pos) pos.textContent = here.dataset.pos || '';
      if (where) where.textContent = `${here.dataset.track} · ${here.dataset.stop} · ${say(`约 ${here.dataset.min} 分钟`, `${here.dataset.min} min`)}`;
      if (go) {
        go.setAttribute('href', here === atItem && item ? item.href : here.dataset.href);
        const label = go.querySelector('[data-strip-label]');
        if (label) label.textContent = show ? say('接着读这一站', 'Continue this stop') : say('从这里开始', 'Start here');
      }
    }
    for (const card of document.querySelectorAll('[data-card-track]')) {
      const track = tracks.find(entry => entry.id === card.dataset.cardTrack);
      const count = card.querySelector('[data-card-opened]');
      if (count) count.textContent = String(track ? track.opened : 0);
      for (const node of card.querySelectorAll('[data-progress-id]')) node.classList.toggle('is-opened', opened.has(node.dataset.progressId));
    }
  }

  /* The My reading page: the same panels as the drawer, laid out as sections, plus the tracks. */
  const pageSections = {};
  if (pageRoot) {
    const parts = [['continue', say('接着读', 'Continue')], ['tracks', say('你的学习线', 'Your tracks')],
      ['saved', say('收藏的笔记', 'Saved notes')], ['settings', say('设置和备份', 'Settings and backups')]];
    pageRoot.replaceChildren(status, ...parts.map(([name, title]) => {
      const body = el('div', {class: 'reader-page-body'});
      pageSections[name] = body;
      return el('section', {class: `reader-page-section is-${name}`, id: name, 'aria-labelledby': `${name}-title`},
        [el('h2', {id: `${name}-title`, text: title}), body]);
    }));
  }
  function keepFocus(container, draw) {
    const controls = () => Array.from(container.querySelectorAll('button, a[href], summary, input')).filter(node => node.getClientRects().length);
    const focused = document.activeElement;
    const index = focused && container.contains?.(focused) ? controls().indexOf(focused) : -1;
    draw();
    if (index >= 0) controls()[Math.min(index, controls().length - 1)]?.focus({preventScroll: true});
  }
  function renderPage(state) {
    if (!pageRoot) return;
    const tracks = trackProgress(readTracks(pageRoot), openedNotes(state));
    keepFocus(pageRoot, () => {
      const item = pickUp(state, tracks);
      renderReading(pageSections.continue, state);
      if (item) pageSections.continue.prepend(continueCard(item, 'reader-page-continue'));
      pageSections.continue.querySelector('.reader-hub-resume')?.remove();   // the card above says the same
      pageSections.tracks.replaceChildren(tracksNote(), trackRows(tracks));
      renderSaved(pageSections.saved, state);
      renderSettings(pageSections.settings, state);
    });
  }
  if (returning || pageRoot) loadCatalog().then(() => { returnReady = true; render(); });

  /* The Foundations tracks page: stops this browser has opened read bright; on a track already
     started, the first stop not yet opened gets an ember dot and the count says how far. */
  const trackMap = Array.from(document.querySelectorAll('.track-map .track'));
  function renderTrackMap(state) {
    if (!trackMap.length) return;
    const opened = openedNotes(state);
    for (const track of trackMap) {
      const stops = Array.from(track.querySelectorAll('.track-stops li[data-progress-id]'));
      const done = stops.filter(stop => opened.has(stop.dataset.progressId)).length;
      for (const stop of stops) {
        stop.classList.toggle('is-opened', opened.has(stop.dataset.progressId));
        stop.classList.remove('is-next');
      }
      if (done) stops.find(stop => !opened.has(stop.dataset.progressId))?.classList.add('is-next');
      const count = track.querySelector('[data-track-count]');
      if (!count) continue;
      count.dataset.total ||= count.textContent;
      count.textContent = done ? say(`打开过 ${done} 站，共 ${stops.length} 站`, `${done} of ${stops.length} stops opened`) : count.dataset.total;
    }
  }

  let renderedDay = dayKey(new Date());
  let badgeCount = null;
  function render() {
    const state = records();
    renderTrackMap(state);
    renderStarLinks();
    const summary = summarize(state, new Date());
    renderedDay = dayKey(new Date());
    const badge = toggle.querySelector('.reader-hub-badge');
    badge.hidden = !(settings(state).history && summary.today.total);
    badge.textContent = summary.today.total > 99 ? '99+' : String(summary.today.total);
    if (badgeCount !== null && summary.today.total > badgeCount && !reduce()) {
      mark(badge, 'is-bump', false);
      void badge.offsetWidth;
      mark(badge, 'is-bump');
    }
    badgeCount = summary.today.total;
    renderReturn();
    if (pageRoot && returnReady) renderPage(state);
    if (!drawer.hidden) {
      const panel = panels[active];
      const controls = () => Array.from(panel.querySelectorAll('button, a[href], summary, input')).filter(node => node.getClientRects().length);
      const focused = document.activeElement;
      const index = focused && panel.contains?.(focused) ? controls().indexOf(focused) : -1;
      if (active === 'reading') renderReading(panels.reading, state);
      if (active === 'saved') renderSaved(panels.saved, state);
      if (active === 'settings') renderSettings(panels.settings, state);
      if (index >= 0) {
        const next = controls();
        (next[Math.min(index, next.length - 1)] || tabList.querySelector(`[data-tab="${active}"]`)).focus({preventScroll: true});
      }
    }
  }

  // Once a second: advance this page's visible time, refresh the live card,
  // and redraw after midnight so "today" and "this week" roll over.
  if (scope.setInterval) scope.setInterval(() => {
    tickReading();
    if (dayKey(new Date()) !== renderedDay) render();
    else if (!drawer.hidden) updateLive();
  }, 1000);
  document.addEventListener('visibilitychange', () => { tickReading(); if (document.visibilityState === 'visible') render(); });

  /* ------------------------------------------------------- asking for a star
     The way most project sites do it: a quiet "Star" pill next to the GitHub
     icon in the top bar, plus at most one small notice a day that the reader
     can snooze or switch off. Hovering the pill lets a few tiny hearts rise. */
  const HEART = 'M12 21s-7.2-4.6-9.6-8.8C.7 9 2.6 4.8 6.7 4.8c2.2 0 3.6 1.2 5.3 3.1 1.7-1.9 3.1-3.1 5.3-3.1 4.1 0 6 4.2 4.3 7.4C19.2 16.4 12 21 12 21z';
  let pill = null;
  if (repoLink) {
    pill = repoLink;
    mark(pill, 'repo-pill');
    pill.setAttribute('aria-label', say('在 GitHub 上给这个项目点 Star', 'Star this project on GitHub'));
    const star = lucide(14, [STAR], {class: 'repo-pill-star'});
    const hearts = el('span', {class: 'repo-pill-hearts', 'aria-hidden': 'true'});
    pill.append(star, el('span', {class: 'repo-pill-label', text: 'Star'}), hearts);
    let last = 0;
    const rise = () => {
      if (reduce() || Date.now() - last < 900) return;
      last = Date.now();
      for (let i = 0; i < 3; i++) {
        const heart = el('span', {class: 'repo-pill-heart'});
        heart.style.setProperty('--drift', `${Math.round((Math.random() - .5) * 18)}px`);
        heart.style.animationDelay = `${i * 110}ms`;
        const shape = svg('svg', {viewBox: '0 0 24 24'});
        shape.append(svg('path', {d: HEART}));
        heart.append(shape);
        heart.addEventListener('animationend', () => heart.remove());
        hearts.append(heart);
      }
    };
    pill.addEventListener('pointerenter', event => { if (event.pointerType !== 'touch') rise(); });
    pill.addEventListener('click', () => saveSettings({starDone: true, starAskedOn: todayKey()}));
  }

  /* Asking for a Star is a quiet link in the page footer (.star-link, built into every footer),
     not a pop-up. The reader can hide it in the settings; following it counts as starred. */
  function renderStarLinks() {
    const hidden = settings(records()).mascot === 'hidden';
    for (const link of document.querySelectorAll('.star-link')) {
      link.hidden = hidden;
      if (link.dataset.bound) continue;
      link.dataset.bound = '1';
      link.addEventListener('click', () => saveSettings({starDone: true, starAskedOn: todayKey()}));
    }
  }

  scope.addEventListener('notes:prep-storage', render);
  scope.addEventListener('notes:prep-restored', render);
  render();
})(typeof window === 'undefined' ? globalThis : window);
