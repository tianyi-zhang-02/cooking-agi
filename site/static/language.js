(function () {
  "use strict";

  function validLanguage(value) {
    return value === "en" || value === "zh";
  }

  function storageKeys(baseHref) {
    var prefix = "cooking-agi:" + new URL(baseHref).pathname;
    return {choice: prefix + ":language:v1"};
  }

  // A plain address (X.html) shows English and follows the reader's own saved choice. On an English
  // page that has a Chinese edition (the build names it: data-zh-edition), a saved 中文 choice or
  // ?lang=zh opens that edition before the page paints, with the query and the section kept.
  // ?lang=en shows English for this visit and saves nothing; a .zh.html address never moves.
  // An old link to a section only the Chinese edition has (X.html#<Chinese heading>, from when the
  // plain address was Chinese; data-zh-anchors) opens the Chinese edition at that section.
  // Going back or forward to a page, or reloading it, shows it as the reader left it.
  function entryDecision(href, baseHref, saved, edition, referrer, navigation) {
    var current = new URL(href);
    var base = new URL(baseHref);
    var decision = {redirect: null};
    if (!edition || !edition.url || current.origin !== base.origin ||
        navigation === "back_forward" || navigation === "reload") return decision;
    var target = new URL(edition.url, current);
    if (target.origin !== base.origin || !target.pathname.startsWith(base.pathname) ||
        target.pathname === current.pathname) return decision;
    try {   // never straight back to the page that sent the reader here
      if (referrer && new URL(referrer).pathname === target.pathname) return decision;
    } catch (error) {}
    var requested = current.searchParams.get("lang");
    var language = validLanguage(requested) ? requested : validLanguage(saved) ? saved : "en";
    var section = current.hash.slice(1);
    try { section = decodeURIComponent(section); } catch (error) {}
    var chineseSection = !validLanguage(requested) && section !== "" &&
      String(edition.anchors || "").split(" ").indexOf(section) >= 0;
    if (language !== "zh" && !chineseSection) return decision;
    target.search = current.search;
    target.searchParams.delete("lang");
    target.hash = current.hash;
    decision.redirect = target.href;
    return decision;
  }

  // The switch opens this page in the other language. It keeps this page's query (a view, a step)
  // but not its ?lang, and its own ?lang=en stays.
  function carryQuery(href, currentHref) {
    var target = new URL(href);
    var own = new Set(Array.from(target.searchParams.keys()));
    new URL(currentHref).searchParams.forEach(function (value, key) {
      if (key !== "lang" && !own.has(key)) target.searchParams.append(key, value);
    });
    return target.href;
  }

  function linkLanguage(href, declared, baseHref) {
    var base = new URL(baseHref);
    var target = new URL(href, base);
    if (target.origin !== base.origin || !target.pathname.startsWith(base.pathname)) return null;
    if (validLanguage(declared)) return declared;
    if (target.pathname === base.pathname + "index.zh.html") return "zh";
    if ([base.pathname, base.pathname + "index.html", base.pathname + "index.en.html"].includes(target.pathname)) return "en";
    return null;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {entryDecision: entryDecision, storageKeys: storageKeys, linkLanguage: linkLanguage,
      carryQuery: carryQuery};
  }
  if (typeof document === "undefined") return;

  var script = document.currentScript;
  var base = new URL(script.dataset.siteRoot || "./", window.location.href);
  var keys = storageKeys(base.href);
  function load(key) {
    try {
      var saved = window.localStorage.getItem(key);
      if (saved !== null) return saved;
    } catch (error) {}
    try { return window.sessionStorage.getItem(key); } catch (error) { return null; }
  }
  function save(key, value) {
    try { window.localStorage.setItem(key, value); } catch (error) {}
    try { window.sessionStorage.setItem(key, value); } catch (error) {}
  }

  var edition = script.dataset.zhEdition ? {url: script.dataset.zhEdition, anchors: script.dataset.zhAnchors} : null;
  var navigation = "";
  try { navigation = window.performance.getEntriesByType("navigation")[0].type; } catch (error) {}
  var decision = entryDecision(window.location.href, base.href, load(keys.choice), edition, document.referrer, navigation);
  if (decision.redirect) {
    window.location.replace(decision.redirect);
    return;
  }

  if (navigation === "back_forward" && window.history?.state?.languageReturn) {
    var rootStyle = document.documentElement.style;
    var previousBehavior = rootStyle.scrollBehavior;
    rootStyle.scrollBehavior = "auto";
    window.addEventListener("pageshow", function () {
      requestAnimationFrame(function () { rootStyle.scrollBehavior = previousBehavior; });
    }, {once: true});
  }

  function inlineExample(id) {
    var marker = document.getElementById(id);
    return marker && marker.matches(".article-body p > span[data-language-landmark]") ? marker : null;
  }

  // The switch keeps the reader's place in the example in this page's history entry, for Back. The
  // example may have begun above the screen. A reader who scrolls on because the other page never
  // opened (a stopped or failed load) has a newer place, so the saved one goes.
  var watching = null;
  function rememberExample(link) {
    var marker = inlineExample(link.hash.slice(1));
    if (!marker || !marker.getClientRects().length) return;
    var top = marker.getBoundingClientRect().top;
    if (top >= window.innerHeight) return;
    var position = {id: marker.id, top: top, hash: window.location.hash};
    try {
      window.history.replaceState({...window.history.state, languageReturn: position}, "");
    } catch (error) { return; }
    if (watching) watching.abort();
    var listeners = watching = new AbortController();
    window.addEventListener("scroll", function () {
      if (Math.abs(marker.getBoundingClientRect().top - top) <= 1) return;
      listeners.abort();
      takeExample();
    }, {signal: listeners.signal, passive: true});
  }

  function takeExample() {
    var state = window.history.state;
    if (!state || !state.languageReturn) return null;
    var {languageReturn: position, ...rest} = state;
    try {
      window.history.replaceState(Object.keys(rest).length ? rest : null, "");
    } catch (error) {}
    return position;
  }

  function restoreExample(event) {
    if (watching) watching.abort();
    var position = takeExample();
    if (!position || event.persisted || navigation !== "back_forward" || position.hash !== window.location.hash ||
        !Number.isFinite(position.top) || position.top >= window.innerHeight) return;
    var marker = inlineExample(position.id);
    if (!marker) return;

    var listeners = new AbortController();
    function align() {
      if (listeners.signal.aborted || !marker.getClientRects().length) return;
      var delta = marker.getBoundingClientRect().top - position.top;
      if (Math.abs(delta) > 1) window.scrollBy({top: delta, behavior: "instant"});
    }
    var changes = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(align);
    function stop() {
      if (changes) changes.disconnect();
      listeners.abort();
    }
    ["pointerdown", "wheel", "keydown", "touchstart", "hashchange", "pagehide"].forEach(function (type) {
      window.addEventListener(type, stop, {signal: listeners.signal, passive: true});
    });
    if (changes) changes.observe(marker.closest("article") || marker.closest(".article-body"));
    requestAnimationFrame(align);
    setTimeout(stop, 1800);
  }

  // A click on a link into the other language (the switch in the top bar, the line on the home
  // cover, the logo) remembers that language: plain addresses open in it from then on.
  function ready() {
    var languageSwitch = document.querySelector(".topbar a[data-language-switch]");
    if (languageSwitch) languageSwitch.href = carryQuery(languageSwitch.href, window.location.href);
    var switcher = document.querySelector(".topbar [data-shared-anchors]");
    if (switcher) {
      window.addEventListener("pageshow", restoreExample);
      var shared = new Set(switcher.dataset.sharedAnchors.split(" "));
      var original = switcher.href;
      var assigned = original;
      function alignSwitch() {
        if (switcher.href !== assigned) return;
        var header = switcher.closest(".topbar").getBoundingClientRect();
        var edge = Math.max(0, header.bottom) + 72;
        var anchor = "";
        var linked = window.location.hash && window.location.hash.slice(1);
        if (linked && linked.startsWith("practice-") && shared.has(linked)) {
          var destination = new URL(original);
          destination.hash = linked;
          assigned = switcher.href = destination.href;
          return;
        }
        for (var node of document.querySelectorAll(".article-body :is(h2,h3,h4,h5,h6,span,figure.concept-plot)[id]")) {
          if (node.id.startsWith("practice-")) continue;
          if (!node.getClientRects().length) continue;
          var rect = node.getBoundingClientRect();
          var top = rect.top;
          if (node.tagName === "FIGURE") {
            if (shared.has(node.id) && top < window.innerHeight * 0.55 && rect.bottom > edge) {
              anchor = node.id;
              break;
            }
            continue;
          }
          var limit = node.hasAttribute("data-language-landmark") ? window.innerHeight : edge;
          if (node.id === linked && shared.has(linked) && top >= header.bottom - 24 && top <= limit) {
            anchor = linked;
            break;
          }
          if (top > edge) continue;
          if (shared.has(node.id)) anchor = node.id;
          else if (node.tagName !== "SPAN") anchor = "";
        }
        var target = new URL(original);
        target.hash = anchor;
        assigned = switcher.href = target.href;
      }
      ["focus", "pointerdown", "contextmenu", "click"].forEach(function (type) {
        switcher.addEventListener(type, alignSwitch);
      });
    }
    document.addEventListener("click", function (event) {
      var link = event.target.closest("a[href]");
      if (!link || event.defaultPrevented || event.button !== 0 ||
          event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      var language = linkLanguage(link.href, link.dataset.languageSwitch, base.href);
      if (language && link === switcher && link.hash) rememberExample(link);
      if (language) save(keys.choice, language);
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready, {once: true});
  else ready();
})();
