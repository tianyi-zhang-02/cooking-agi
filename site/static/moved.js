// On a redirect page for an old address (site/build.py, write_redirects): open the page it moved to
// with the reader's own query and #section, so ?view=lab&step=2 on an old link still opens that view.
// The target's own query wins (an old English address adds ?lang=en), and a target that names a
// section keeps it. Without JavaScript the page's meta refresh opens the target as written.
(function () {
  "use strict";

  function movedTo(target, current) {
    var from = new URL(current);
    var to = new URL(target, from);
    if (to.origin !== from.origin) return null;
    var own = new Set(Array.from(to.searchParams.keys()));
    from.searchParams.forEach(function (value, key) {
      if (!own.has(key)) to.searchParams.append(key, value);
    });
    if (!to.hash) to.hash = from.hash;
    return to.href;
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = {movedTo: movedTo};
  }
  if (typeof document === "undefined") return;

  var script = document.currentScript;
  var target = script && script.dataset.movedTo ? movedTo(script.dataset.movedTo, window.location.href) : null;
  if (target) window.location.replace(target);
})();
