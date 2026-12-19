(function () {
  "use strict";

  function validLanguage(value) {
    return value === "en" || value === "zh";
  }

  function storageKeys(baseHref) {
    var prefix = "cooking-agi:" + new URL(baseHref).pathname;
    return {choice: prefix + ":language:v1"};
  }

  function entryDecision(href, baseHref, saved) {
    var current = new URL(href);
    var base = new URL(baseHref);
    var decision = {redirect: null, choice: null};
    if (current.origin !== base.origin ||
        ![base.pathname, base.pathname + "index.html"].includes(current.pathname)) return decision;
    var requested = current.searchParams.get("lang");
    if (validLanguage(requested)) decision.choice = requested;
    var language = decision.choice || (validLanguage(saved) ? saved : "en");
    if (language === "zh") {
      var target = new URL("index.zh.html", base);
      target.search = current.search;
      target.searchParams.delete("lang");
      target.hash = current.hash;
      decision.redirect = target.href;
    }
    return decision;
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
    module.exports = {entryDecision: entryDecision, storageKeys: storageKeys, linkLanguage: linkLanguage};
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

  var decision = entryDecision(window.location.href, base.href, load(keys.choice));
  if (decision.choice) save(keys.choice, decision.choice);
  if (decision.redirect) {
    window.location.replace(decision.redirect);
    return;
  }

  // A click on a link into the other language (the switch in the top bar, the line on the home
  // cover) remembers that language for the next visit to the home page.
  function ready() {
    var switcher = document.querySelector(".topbar [data-shared-anchors]");
    if (switcher) {
      var shared = new Set(switcher.dataset.sharedAnchors.split(" "));
      var original = switcher.href;
      var assigned = original;
      function alignSwitch() {
        if (switcher.href !== assigned) return;
        var header = switcher.closest(".topbar").getBoundingClientRect();
        var edge = Math.max(0, header.bottom) + 72;
        var anchor = "";
        var linked = window.location.hash && window.location.hash.slice(1);
        var path = document.querySelector(".home-paths .route-choices a[aria-current]");
        if (linked && (linked.startsWith("practice-") || path?.hash === window.location.hash) && shared.has(linked)) {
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
      if (language) save(keys.choice, language);
    });
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready, {once: true});
  else ready();
})();
