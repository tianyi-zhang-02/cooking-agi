/* A note's path (site/note_path.py): which main step the reader is in, shown in the head, the slim bar,
   the rail and the stepper; the bar once the head's path has scrolled away; and an optional section
   opened when a link, a search result or a saved place points inside it. */
(function () {
  "use strict";
  var road = document.querySelector("[data-path-road]");
  var bar = document.querySelector("[data-path-bar]");
  var badges = Array.prototype.slice.call(document.querySelectorAll(".article-body .path-badge"));
  if (!road || !bar || !badges.length) return;
  var fork = document.getElementById("path-optional");
  var stops = Array.prototype.slice.call(document.querySelectorAll("[data-path-stop]"));
  var rests = Array.prototype.slice.call(document.querySelectorAll(".path-stop-rest"));
  var labels = Array.prototype.slice.call(document.querySelectorAll("[data-path-label]"));
  var names = Array.prototype.slice.call(document.querySelectorAll("[data-path-name]"));
  var steppers = Array.prototype.slice.call(document.querySelectorAll(".path-steps"));
  var topbar = document.querySelector(".topbar");
  var of = road.dataset.pathOf, done = road.dataset.pathDone;
  var shown = null, pending = false;

  function edge() { return topbar ? Math.max(0, topbar.getBoundingClientRect().bottom) : 56; }

  /* the bar spans the text column's side of the page: from the sidebar's edge (when it is a column) to the
     right, its contents lined up with the text */
  function place() {
    var prose = document.querySelector(".prose");
    if (!prose) return;
    var side = document.getElementById("side");
    var left = 0;
    if (side && getComputedStyle(side).position !== "fixed" && side.offsetWidth && side.offsetWidth < innerWidth / 2) {
      left = Math.max(0, side.getBoundingClientRect().right);
    }
    var box = prose.getBoundingClientRect();
    var inner = bar.firstElementChild;
    bar.style.left = left + "px";
    inner.style.left = Math.max(16, box.left - left) + "px";
    inner.style.right = "auto";
    inner.style.width = Math.max(0, Math.min(box.width, innerWidth - left - 32)) + "px";
  }

  function update() {
    pending = false;
    var top = edge();
    bar.style.top = top + "px";
    var line = top + 64;
    var current = 1;
    badges.forEach(function (badge, index) { if (badge.getBoundingClientRect().top <= line) current = index + 1; });
    var past = Boolean(fork && fork.getBoundingClientRect().top <= line);
    stops.forEach(function (node) {
      var step = Number(node.dataset.pathStop);
      node.classList.toggle("is-done", step < current || past);
      node.classList.toggle("is-current", step === current && !past);
    });
    rests.forEach(function (node) { node.classList.toggle("is-current", past); });
    if (shown !== (past ? "past" : current)) {
      shown = past ? "past" : current;
      var label = past ? done : of.replace("{i}", current).replace("{n}", badges.length);
      var name = past ? "" : badges[current - 1].dataset.pathTitle;
      labels.forEach(function (node) { node.textContent = label; });
      names.forEach(function (node) { node.textContent = name; });
    }
    // the bar takes over once the head's path has scrolled away, or, where the head shows none, at the first step
    var on = road.getClientRects().length ? road.getBoundingClientRect().bottom < top : badges[0].getBoundingClientRect().top <= line;
    bar.classList.toggle("is-on", on);
    document.body.classList.toggle("path-bar-on", on);
    steppers.forEach(function (list) {
      var steps = Array.prototype.slice.call(list.children);
      var last = -1;
      steps.forEach(function (step, index) { if (step.getClientRects().length && step.getBoundingClientRect().top <= innerHeight * 0.45) last = index; });
      steps.forEach(function (step, index) {
        step.classList.toggle("is-done", index < last);
        step.classList.toggle("is-current", index === last);
      });
    });
  }
  function queue() {
    if (pending) return;
    pending = true;
    requestAnimationFrame(update);
  }

  /* a target inside a folded optional section: open the section first, so the page can scroll to it */
  function reveal(id) {
    if (!id) return null;
    var target;
    try { target = document.getElementById(decodeURIComponent(id)); } catch (error) { return null; }
    var box = target && target.closest("details.path-opt");
    if (!box) return null;
    if (!box.open) box.open = true;
    return target;
  }
  document.addEventListener("click", function (event) {
    var link = event.target.closest && event.target.closest('a[href^="#"]');
    if (link) reveal(link.hash.slice(1));
  }, true);
  addEventListener("hashchange", function () {
    var target = reveal(location.hash.slice(1));
    if (target) target.scrollIntoView();
  });
  /* on arrival the section opens at once; the page scrolls to the target only on a fresh visit, since on Back or
     a reload the browser puts the reader back where they were */
  var landing = reveal(location.hash.slice(1));
  var arrival = (performance.getEntriesByType && performance.getEntriesByType("navigation")[0] || {}).type;
  if (landing && (!arrival || arrival === "navigate")) requestAnimationFrame(function () { landing.scrollIntoView(); });
  document.querySelectorAll("details.path-opt").forEach(function (box) { box.addEventListener("toggle", queue); });

  addEventListener("scroll", queue, {passive: true});
  addEventListener("resize", function () { place(); queue(); }, {passive: true});
  addEventListener("pageshow", function () { place(); queue(); });
  place();
  update();
})();
