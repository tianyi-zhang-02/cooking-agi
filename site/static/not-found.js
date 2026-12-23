// On the site's 404 page (GitHub Pages serves 404.html for every missing address): a few
// addresses people guess from the repository's file names lead to a real page. The script checks
// that the page exists before it moves, keeps the query and the #section, and otherwise leaves
// the 404 page as it is.
(function () {
  "use strict";

  // GitHub file name -> page address, first match wins. Folder READMEs build to index pages and
  // Markdown sources to .html pages (site/build.py, Page.out_rel). Keep this table the one place
  // that knows it.
  var GUESSES = [
    [/\/README\.en\.(?:md|html)$/, "/index.en.html"],
    [/\/README\.zh\.(?:md|html)$/, "/index.zh.html"],
    [/\/README\.(?:md|html)$/, "/index.html"],
    [/\.en\.md$/, ".en.html"],
    [/\.md$/, ".html"]
  ];

  function candidate(pathname) {
    for (var i = 0; i < GUESSES.length; i++) {
      if (GUESSES[i][0].test(pathname)) return pathname.replace(GUESSES[i][0], GUESSES[i][1]);
    }
    return null;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {candidate: candidate, GUESSES: GUESSES};
  }
  if (typeof window === "undefined" || typeof fetch !== "function") return;

  var target = candidate(window.location.pathname);
  if (!target || target === window.location.pathname) return;
  fetch(target, {method: "HEAD", cache: "no-store", credentials: "same-origin"}).then(function (response) {
    if (response.ok) window.location.replace(target + window.location.search + window.location.hash);
  }).catch(function () {});
})();
