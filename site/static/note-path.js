/* A note's path (site/note_path.py): which main step the reader is in, shown in the head, the slim bar,
   the rail and the stepper; the bar once the head's path has scrolled away, which opens the note's contents
   where the rail has no room; and an optional section opened when a link, a search result or a saved place
   points inside it. */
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
    bar.style.setProperty("--path-inset", inner.style.left);
    if (opener && !opener.getClientRects().length) shut();      // the rail is back
  }

  /* the contents under the bar: the rail's list as it stands, its steps numbered, the reader's place marked */
  var opener = bar.querySelector("[data-path-open]");
  var contents = bar.querySelector("[data-path-contents]");
  var cover = bar.querySelector("[data-path-cover]");
  function shut(back) {
    if (contents.hidden) return;
    contents.hidden = cover.hidden = true;
    opener.setAttribute("aria-expanded", "false");
    if (back) opener.focus({preventScroll: true});
  }
  function open() {
    var list = document.querySelector(".rail .toc ul").cloneNode(true);
    list.querySelectorAll("[id]").forEach(function (node) { node.removeAttribute("id"); });
    list.querySelectorAll("li.toc-step > a").forEach(function (link) {
      var title = document.createElement("span"), number = document.createElement("i");
      title.append.apply(title, Array.prototype.slice.call(link.childNodes));
      number.textContent = link.parentNode.dataset.pathStop;
      link.append(number, title);
    });
    var here = list.querySelector("li.is-current > a") || list.querySelector("a.active");
    list.querySelectorAll("a.active").forEach(function (link) { link.classList.remove("active"); });
    if (here) here.setAttribute("aria-current", "true");
    contents.replaceChildren(contents.querySelector(".path-contents-top"), list);
    contents.hidden = cover.hidden = false;
    opener.setAttribute("aria-expanded", "true");
    contents.scrollTop = 0;
    if (here) contents.scrollTop = Math.max(0, here.offsetTop + here.offsetHeight + 60 - contents.clientHeight);
  }
  if (opener && document.querySelector(".rail .toc ul")) {
    opener.addEventListener("click", function () { if (contents.hidden) open(); else shut(); });
    contents.addEventListener("click", function (event) { if (event.target.closest("a")) shut(); });
    cover.addEventListener("click", function () { shut(); });
    document.addEventListener("pointerdown", function (event) { if (!bar.contains(event.target)) shut(); });
    bar.addEventListener("focusout", function (event) { if (event.relatedTarget && !bar.contains(event.relatedTarget)) shut(); });
    document.addEventListener("keydown", function (event) { if (event.key === "Escape") shut(true); });
  } else if (opener) { opener.remove(); opener = null; }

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
    if (!on && opener) shut();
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
