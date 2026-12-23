(function () {
  "use strict";

  function cleanPositions(value) {
    if (!Array.isArray(value)) return [];
    var seen = new Set();
    return value.filter(function (entry) {
      if (!entry || typeof entry.note !== "string" || !/^[a-zA-Z0-9_./-]{1,300}\.md$/.test(entry.note) ||
          !["zh", "en"].includes(entry.lang) || typeof entry.anchor !== "string" ||
          !/^[\p{L}\p{N}_:.-]{1,180}$/u.test(entry.anchor)) return false;
      var key = entry.note + ":" + entry.lang;
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    }).slice(0, 100).map(function (entry) {
      var clean = {note: entry.note, lang: entry.lang, anchor: entry.anchor};
      if (typeof entry.furthest === "string" && /^[\p{L}\p{N}_:.-]{1,180}$/u.test(entry.furthest)) clean.furthest = entry.furthest;
      return clean;
    });
  }

  function rememberPosition(value, entry) {
    return cleanPositions([entry].concat(cleanPositions(value).filter(function (saved) {
      return saved.note !== entry.note || saved.lang !== entry.lang;
    })));
  }

  /* the section further down the page: "Read" stays once the last section was reached, even after
     the reader scrolls back up (a record from before this field has only its last section) */
  function furthestOf(order, anchor, before) {
    return order.indexOf(before) > order.indexOf(anchor) ? before : anchor;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {cleanPositions: cleanPositions, rememberPosition: rememberPosition, furthestOf: furthestOf};
  }
  if (typeof document === "undefined") return;
  var tools = document.querySelector("[data-reading-note]");
  var article = document.querySelector(".article-body");
  if (!tools || !article) return;
  var headings = Array.from(article.querySelectorAll("h2[id]"));
  if (headings.length < 2) return;
  var resume = tools.querySelector("[data-note-resume]");
  var note = tools.dataset.readingNote;
  var lang = document.documentElement.lang.startsWith("zh") ? "zh" : "en";
  var storageKey = "cooking-agi:positions:v1";
  var library = window.PreparationProgress?.library;
  var identifier = tools.dataset.progressId;
  var identifiers = library && identifier ? Object.fromEntries(Array.from(document.querySelectorAll('a[data-note][data-progress-id]')).map(function (link) { return [link.dataset.note, link.dataset.progressId]; })) : {};
  if (identifier) identifiers[note] = identifier;
  var timer = null;
  var moved = false;
  var lastAnchor = null;

  function load() {
    if (library && identifier) {
      try { return cleanPositions(library.positions(identifiers)); } catch (error) { return []; }
    }
    try { return cleanPositions(JSON.parse(localStorage.getItem(storageKey) || "[]")); }
    catch (error) { return []; }
  }

  function showResume() {
    var saved = load().find(function (entry) { return entry.note === note && entry.lang === lang; });
    var heading = saved && headings.find(function (item) { return item.id === saved.anchor; });
    resume.hidden = !heading;
    if (!heading) {
      resume.removeAttribute("href");
      return;
    }
    var label = heading.textContent.replace(/¶|#\s*$/g, "").trim();
    resume.href = "#" + encodeURIComponent(heading.id);
    resume.textContent = (lang === "zh" ? "继续上次位置：" : "Pick up at: ") + label;
  }

  function remember() {
    clearTimeout(timer);
    if (!moved) return;
    moved = false;
    var passed = headings.filter(function (heading) {
      return heading.getClientRects().length && heading.getBoundingClientRect().top <= 160;
    });
    var heading = passed[passed.length - 1];
    if (!heading || heading.id === lastAnchor) return;
    try {
      var saved = load().find(function (entry) { return entry.note === note && entry.lang === lang; });
      var order = headings.map(function (item) { return item.id; });
      // the saved last section counts too, in case the saved furthest one has since been renamed or removed
      var furthest = furthestOf(order, furthestOf(order, heading.id, saved && saved.anchor), saved && saved.furthest);
      if (library && identifier) library.remember(identifier, lang, heading.id, furthest);
      else localStorage.setItem(storageKey, JSON.stringify(rememberPosition(load(), {note: note, lang: lang, anchor: heading.id, furthest: furthest})));
      lastAnchor = heading.id;
    } catch (error) {}
  }

  showResume();
  resume.addEventListener("click", function () { resume.hidden = true; });
  window.addEventListener("scroll", function () {
    moved = true;
    clearTimeout(timer);
    timer = setTimeout(remember, 250);
  }, {passive: true});
  window.addEventListener("pagehide", remember);
  document.addEventListener("visibilitychange", function () { if (document.hidden) remember(); });
  window.addEventListener("notes:reading-cleared", function () {
    clearTimeout(timer);
    moved = false;
    lastAnchor = null;
    showResume();
  });
  window.addEventListener("storage", function (event) {
    if (event.key === storageKey || event.key === window.PreparationProgress?.storageKey || event.key === null) {
      clearTimeout(timer);
      moved = false;
      lastAnchor = null;
      showResume();
    }
  });
})();
