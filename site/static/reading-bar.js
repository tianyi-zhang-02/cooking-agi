(function () {
  "use strict";
  /* The reading bar at the bottom of a note: its name opens the whole track (or shelf) above it,
     Escape or a click elsewhere closes it, and stops opened in this browser read bright, from the
     same records as the drawer and My reading (reader-hub.js). It moves only with the reader's own
     scrolling: tucked away going down, back going up or at the end. */
  var bar = document.querySelector("[data-reading-bar]");
  if (!bar) return;
  var button = bar.querySelector(".rb-name");
  var panel = bar.querySelector(".rb-panel");
  document.documentElement.classList.add("has-reading-bar");

  function setOpen(open) {
    panel.hidden = !open;
    button.setAttribute("aria-expanded", String(open));
    if (open) {
      var here = panel.querySelector(".is-here");
      if (here) here.scrollIntoView({ block: "nearest" });
    }
  }
  button.addEventListener("click", function () { setOpen(panel.hidden); });
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && !panel.hidden) { setOpen(false); button.focus(); }
  });
  document.addEventListener("click", function (event) {
    if (!panel.hidden && !bar.contains(event.target)) setOpen(false);
  });

  function markOpened() {
    var hub = window.ReaderHub;
    var progress = window.PreparationProgress;
    if (!hub || !progress || typeof progress.getState !== "function") return;
    var opened;
    try { opened = hub.openedNotes((progress.getState() || {}).workspace ? progress.getState().workspace.records : {}); }
    catch (error) { return; }
    bar.querySelectorAll("[data-progress-id]").forEach(function (link) {
      link.classList.toggle("is-opened", opened.has(link.dataset.progressId));
    });
  }
  markOpened();

  // Out of the way while reading down; back when the reader scrolls up, reaches the end, or opens it.
  var lastY = window.scrollY;
  var ticking = false;
  function onScroll() {
    ticking = false;
    var y = window.scrollY;
    var atEnd = window.innerHeight + y >= document.documentElement.scrollHeight - 240;
    if (!panel.hidden || atEnd || y < 120 || y < lastY - 6) bar.classList.remove("is-tucked");
    else if (y > lastY + 6) bar.classList.add("is-tucked");
    if (Math.abs(y - lastY) > 6) lastY = y;
  }
  window.addEventListener("scroll", function () {
    if (!ticking) { ticking = true; window.requestAnimationFrame(onScroll); }
  }, { passive: true });
  bar.addEventListener("focusin", function () { bar.classList.remove("is-tucked"); });
  window.addEventListener("notes:prep-storage", markOpened);
  window.addEventListener("notes:prep-restored", markOpened);
  window.addEventListener("storage", markOpened);
}());
