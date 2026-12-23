// On the site's 404 page (GitHub Pages serves 404.html for every missing address): a few
// addresses people guess from the repository's file names lead to a real page. The script checks
// that the page exists before it moves, keeps the query and the #section, and otherwise leaves
// the 404 page as it is.
(function () {
  "use strict";

  // GitHub file name -> page address, first match wins (site/build.py, Page.out_rel): X.en.md is the
  // English page X.html, X.md the Chinese page X.zh.html, and a folder's README its index page; the
  // repository's own README.md is the English home (HOME). An English file name (marked "en") opens
  // its page in English even where 中文 was saved, as an old X.en.html address does; the others are
  // plain addresses. Keep this table the one place that knows it.
  var GUESSES = [
    [/\/README\.en\.(?:md|html)$/, "/index.html", "en"],
    [/\/README\.zh\.(?:md|html)$/, "/index.zh.html"],
    [/\/README\.(?:md|html)$/, "/index.zh.html"],
    [/\.en\.md$/, ".html", "en"],
    [/\.md$/, ".zh.html"]
  ];
  var HOME = /^README\.(?:md|html)$/;

  // root: the site's own path (/cooking-agi/), where the repository's README.md is the English home
  function guess(pathname, root) {
    if (root && pathname.indexOf(root) === 0 && HOME.test(pathname.slice(root.length))) return {page: root + "index.html", lang: ""};
    for (var i = 0; i < GUESSES.length; i++) {
      if (GUESSES[i][0].test(pathname)) return {page: pathname.replace(GUESSES[i][0], GUESSES[i][1]), lang: GUESSES[i][2] || ""};
    }
    return null;
  }

  function candidate(pathname, root) {
    var found = guess(pathname, root);
    return found ? found.page : null;
  }

  // the reader's query and #section, with ?lang=en for an English file name
  function address(found, search, hash) {
    var query = new URLSearchParams(search);
    if (found.lang) query.set("lang", found.lang);
    var text = query.toString();
    return found.page + (text ? "?" + text : "") + hash;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {candidate: candidate, guess: guess, address: address, GUESSES: GUESSES};
  }
  if (typeof window === "undefined" || typeof fetch !== "function") return;

  // this script is served from <site root>static/, so the root is one folder up from it
  var script = document.currentScript;
  var root = script && script.src ? new URL("..", script.src).pathname : "";
  var found = guess(window.location.pathname, root);
  if (!found || found.page === window.location.pathname) return;
  fetch(found.page, {method: "HEAD", cache: "no-store", credentials: "same-origin"}).then(function (response) {
    if (response.ok) window.location.replace(address(found, window.location.search, window.location.hash));
  }).catch(function () {});
})();
