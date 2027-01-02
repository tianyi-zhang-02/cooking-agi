/* WarmStart — site behaviour.
   Everything here is progressive enhancement: the page is fully readable with
   JS disabled. Order: chrome, then the live widgets. */

(function () {
  "use strict";
  var LANG = (window.SITE && window.SITE.lang) === "en" ? "en" : "zh";
  var $ = function (s, r) { return (r || document).querySelector(s); };
  var $$ = function (s, r) { return Array.prototype.slice.call((r || document).querySelectorAll(s)); };

  /* ---------------------------------------------------------- reading progress */
  var progress = $(".reading-progress span");
  if (progress && getComputedStyle(progress.parentElement).display === "none") progress = null;

  /* ---------------------------------------------------------- bilingual bits */
  $$("[data-zh]").forEach(function (el) {
    var v = el.getAttribute(LANG === "en" ? "data-en" : "data-zh");
    if (v) el.textContent = v;
  });

  /* ---------------------------------------------- concept-level bilingual flip */
  $$("[data-concept-card]").forEach(function (card) {
    var zh = $("[data-concept-zh]", card), en = $("[data-concept-en]", card);
    if (!zh || !en) return;

    // Each page opens on its own language; the other face is one click away.
    var home = LANG === "en" ? "en" : "zh";
    card.classList.add("has-flip");
    card.dataset.side = home;
    zh.lang = "zh-Hans";
    en.lang = "en";
    (home === "en" ? zh : en).hidden = true;

    var btn = document.createElement("button");
    btn.type = "button";
    btn.className = "concept-flip";
    btn.setAttribute("aria-pressed", "false");
    card.insertBefore(btn, card.firstChild);

    function show(side) {
      var english = side === "en";
      card.dataset.side = side;
      card.classList.toggle("is-en", english);
      zh.hidden = english;
      en.hidden = !english;
      btn.setAttribute("aria-pressed", String(english));
      btn.setAttribute("aria-label", LANG === "en"
        ? (english ? "Read this concept in Chinese" : "Read this concept in English")
        : (english ? "切换回中文" : "查看对应英文"));
      btn.innerHTML = "<span>" + (english ? "中文" : "English") +
        "</span><i aria-hidden=\"true\">↻</i>";
    }

    // only the button flips: the section has no box, so a click anywhere in it would surprise
    btn.addEventListener("click", function () { show(card.dataset.side === "zh" ? "en" : "zh"); });
    show(home);
  });

  /* ---------------------------------------------------------- colour option (settings → 配色)
     The default night-sky palette has no attribute; the head script in template.html restores a choice before first paint. */
  window.addEventListener("notes:palette", function (event) {
    var value = typeof event.detail === "string" && /^[a-z]*$/.test(event.detail) ? event.detail : "";
    var page = document.documentElement;
    if (value) page.dataset.palette = value; else delete page.dataset.palette;
    try { if (value) localStorage.setItem("palette", value); else localStorage.removeItem("palette"); } catch (error) {}
    window.dispatchEvent(new CustomEvent("themechange"));
  });

  /* ---------------------------------------------------------- text size (settings → 字号); reading.css scales the note text */
  window.addEventListener("notes:text-size", function (event) {
    var value = /^(s|l|xl)$/.test(event.detail) ? event.detail : "";
    var page = document.documentElement;
    if (value) page.dataset.text = value; else delete page.dataset.text;
    try { if (value) localStorage.setItem("text-size", value); else localStorage.removeItem("text-size"); } catch (error) {}
  });

  /* ---------------------------------------------------------- theme */
  var root = document.documentElement;
  var themeBtn = $(".icon-btn.theme");
  if (themeBtn) themeBtn.addEventListener("click", function () {
    var dark = root.dataset.theme !== "light";   // the site is dark unless light is pinned
    root.dataset.theme = dark ? "light" : "dark";
    localStorage.setItem("theme", root.dataset.theme);
    window.dispatchEvent(new CustomEvent("themechange"));
  });

  /* ---------------------------------------------------------- the directory drawer */
  // Small screens open it from the menu button in the top bar; wider screens show it beside the page.
  var side = $("#side"), scrim = $(".side-scrim"), menu = $(".icon-btn.menu"), opener = $("[data-side-open]");
  var drawerScreen = matchMedia("(max-width: 1080px)");
  var trigger = menu;
  function drawerMode() { return drawerScreen.matches; }
  function drawer(open) {
    if (!side) return;
    open = open && drawerMode();
    if (!open && side.contains(document.activeElement) && trigger) trigger.focus();
    side.classList.toggle("open", open);
    root.classList.toggle("drawer-is-open", open);
    side.inert = drawerMode() && !open;
    if (scrim) scrim.hidden = !open;
    if (opener) opener.setAttribute("aria-expanded", String(open));
    if (menu) {
      menu.setAttribute("aria-expanded", String(open));
      menu.setAttribute("aria-label", LANG === "en" ? (open ? "Close menu" : "Open menu") : (open ? "关闭菜单" : "打开菜单"));
    }
  }
  function toggle(button) {
    trigger = button;
    drawer(!side.classList.contains("open"));
    if (side.classList.contains("open")) {
      var firstControl = $$('button, summary, a[href]', side).find(function (element) {
        return element.getClientRects().length;
      });
      if (firstControl) firstControl.focus();
    }
  }
  drawer(false);
  drawerScreen.addEventListener("change", function () { drawer(false); });
  if (menu) menu.addEventListener("click", function () { toggle(menu); });
  if (scrim) scrim.addEventListener("click", function () { drawer(false); });
  if (side) side.addEventListener("click", function (event) {
    if (event.target.closest("a[href]")) drawer(false);
  });
  document.addEventListener("keydown", function (e) {
    if ($("#note-search[open]")) return;
    if (!side || !side.classList.contains("open")) return;
    if (e.key === "Escape") drawer(false);
    if (e.key === "Tab") {
      var focusable = [trigger].concat($$('a[href], button:not([disabled]), input, select, summary', side))
        .filter(function (element) { return element && element.getClientRects().length; });
      var first = focusable[0], last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    }
  });

  /* ---------------------------------------------------------- code copy */
  $$(".prose pre").forEach(function (pre) {
    var wrap = document.createElement("div");
    wrap.className = "code-wrap";
    pre.parentNode.insertBefore(wrap, pre);
    wrap.appendChild(pre);
    var btn = document.createElement("button");
    btn.className = "copy-btn";
    btn.type = "button";
    btn.textContent = LANG === "en" ? "copy" : "复制";
    btn.addEventListener("click", function () {
      // numbered blocks (build.code_blocks): copy every line, folded ones too, and none of the controls
      var lines = pre.querySelectorAll(".cl");
      var code = lines.length ? Array.prototype.map.call(lines, function (line) { return line.textContent; }).join("") : pre.innerText;
      navigator.clipboard.writeText(code).then(function () {
        btn.textContent = LANG === "en" ? "copied" : "已复制";
        btn.classList.add("done");
        setTimeout(function () {
          btn.textContent = LANG === "en" ? "copy" : "复制";
          btn.classList.remove("done");
        }, 1400);
      });
    });
    wrap.appendChild(btn);
  });

  /* ---------------------------------------------------------- the top bar leaves while reading onward */
  var reading = document.body && document.body.classList.contains("page-reading");
  var links = $$(".toc a");
  if (reading || progress || links.length) {
    var barRoot = document.documentElement, lastScroll = window.scrollY;
    var targets = links.map(function (link) { return document.getElementById(link.hash.slice(1)); });
    var currentHeading = -1, framePending = false;
    var updateReading = function () {
      framePending = false;
      var y = window.scrollY;
      var max = progress ? barRoot.scrollHeight - innerHeight : 0;
      var best = targets.length - 1;
      while (best > 0 && (!targets[best] || targets[best].offsetTop > y + 90)) best--;
      if (best !== currentHeading) {
        if (currentHeading >= 0) links[currentHeading].classList.remove("active");
        if (best >= 0) links[best].classList.add("active");
        currentHeading = best;
      }
      if (progress) progress.style.transform = "scaleX(" + (max > 0 ? Math.max(0, Math.min(1, y / max)) : 0) + ")";
      if (!reading || Math.abs(y - lastScroll) < 6) return;
      barRoot.toggleAttribute("data-bar-hidden", y > lastScroll && y > 120 && !barRoot.classList.contains("drawer-is-open"));
      lastScroll = y;
    };
    var queueReading = function () {
      if (framePending) return;
      framePending = true;
      requestAnimationFrame(updateReading);
    };
    addEventListener("scroll", queueReading, { passive: true });
    addEventListener("resize", queueReading, { passive: true });
    addEventListener("pageshow", queueReading);
    updateReading();
  }

  /* ---------------------------------------------------------- katex + mermaid */
  function typeset() {
    if (!window.renderMathInElement) return;
    // the rail and sidebar carry heading text too, so they need it as well
    $$(".prose, .toc, .side-nav").forEach(function (scope) {
    window.renderMathInElement(scope, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false }
      ],
      ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code", "option"],
      throwOnError: false
    });
    });
  }
  // No punctuation at the start of a line: a comma or full stop right after a short inline formula
  // stays on the formula's line. Long formulas are left alone so they can still wrap inside themselves.
  var CLOSING = /^[，。、；：？！）」』”’]/, BLOCK = "p, li, td, th, dd, figcaption, summary, blockquote";
  function holdPunctuation() {
    $$(".article-body .katex").forEach(function (math) {
      if (math.closest(".katex-display")) return;
      var tex = math.querySelector("annotation");
      if (!tex || tex.textContent.length > 16) return;
      var node = math;
      while (!node.nextSibling && node.parentElement && !node.parentElement.matches(BLOCK)) node = node.parentElement;
      var text = node.nextSibling;
      if (!text || text.nodeType !== 3 || !CLOSING.test(text.data)) return;
      var hold = document.createElement("span");
      hold.className = "math-hold";
      node.parentNode.insertBefore(hold, node);
      hold.appendChild(node);
      hold.appendChild(document.createTextNode(text.data.charAt(0)));
      text.data = text.data.slice(1);
    });
  }
  function typesetAll() { typeset(); holdPunctuation(); }
  if (document.readyState === "complete") typesetAll();
  else addEventListener("load", typesetAll);

  if ($(".mermaid")) {
    // Exact version, imported directly: no inline module script for the CSP to allow.
    import("https://cdn.jsdelivr.net/npm/mermaid@10.9.8/dist/mermaid.esm.min.mjs").then(function (module) {
      var m = module.default;
      var theme = document.documentElement.dataset.theme;
      var dark = theme === "dark" || (!theme && matchMedia("(prefers-color-scheme: dark)").matches);
      m.initialize({startOnLoad: false, theme: dark ? "dark" : "neutral", fontFamily: "Charter, Georgia, serif"});
      return m.run({querySelector: ".mermaid"});
    }).catch(function () {});
  }

  /* ====================================================================== */
  /* XOR playground                                                          */
  /* ====================================================================== */
  function css(name, fallback) {
    var v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function mulberry(seed) {           // small deterministic PRNG
    return function () {
      seed |= 0; seed = (seed + 0x6D2B79F5) | 0;
      var t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeData(n) {
    var rnd = mulberry(7), c = [[1.5, 1.5, 1], [-1.5, -1.5, 1], [1.5, -1.5, 0], [-1.5, 1.5, 0]];
    var pts = [];
    for (var b = 0; b < 4; b++) {
      for (var i = 0; i < n; i++) {
        // Box-Muller for a proper gaussian blob
        var u = Math.max(rnd(), 1e-9), v = rnd(), r = Math.sqrt(-2 * Math.log(u));
        pts.push({ x: c[b][0] + 0.42 * r * Math.cos(2 * Math.PI * v),
                   y: c[b][1] + 0.42 * r * Math.sin(2 * Math.PI * v),
                   t: c[b][2] });
      }
    }
    return pts;
  }

  function Net(H, useAct) {
    var rnd = mulberry(3), g = function () { return (rnd() * 2 - 1) * 0.9; };
    this.H = H; this.act = useAct;
    this.W1 = []; this.b1 = []; this.W2 = []; this.b2 = 0;
    for (var i = 0; i < H; i++) {
      this.W1.push([g(), g()]); this.b1.push(0); this.W2.push(g());
    }
    // Adam state
    this.m = { W1: this.W1.map(function () { return [0, 0]; }), b1: this.b1.map(function () { return 0; }),
               W2: this.W2.map(function () { return 0; }), b2: 0 };
    this.v = { W1: this.W1.map(function () { return [0, 0]; }), b1: this.b1.map(function () { return 0; }),
               W2: this.W2.map(function () { return 0; }), b2: 0 };
    this.t = 0;
  }

  Net.prototype.forward = function (x, y) {
    var z1 = new Float64Array(this.H), h = new Float64Array(this.H), z2 = this.b2;
    for (var i = 0; i < this.H; i++) {
      z1[i] = this.W1[i][0] * x + this.W1[i][1] * y + this.b1[i];
      h[i] = this.act ? Math.max(0, z1[i]) : z1[i];
      z2 += this.W2[i] * h[i];
    }
    return { z1: z1, h: h, z2: z2 };
  };

  Net.prototype.step = function (data, lr) {
    var H = this.H, N = data.length;
    var gW1 = [], gb1 = new Float64Array(H), gW2 = new Float64Array(H), gb2 = 0, loss = 0, ok = 0;
    for (var i = 0; i < H; i++) gW1.push([0, 0]);

    for (var n = 0; n < N; n++) {
      var p = data[n], f = this.forward(p.x, p.y);
      var z = Math.max(-30, Math.min(30, f.z2));
      var s = 1 / (1 + Math.exp(-z));
      loss += -(p.t * Math.log(s + 1e-9) + (1 - p.t) * Math.log(1 - s + 1e-9));
      if ((f.z2 > 0 ? 1 : 0) === p.t) ok++;
      var dz2 = (s - p.t) / N;                       // d(loss)/d(z2)
      gb2 += dz2;
      for (var j = 0; j < H; j++) {
        gW2[j] += dz2 * f.h[j];
        var dh = dz2 * this.W2[j];
        var dz1 = this.act ? (f.z1[j] > 0 ? dh : 0) : dh;
        gW1[j][0] += dz1 * p.x; gW1[j][1] += dz1 * p.y; gb1[j] += dz1;
      }
    }

    this.t++;
    var b1c = 1 - Math.pow(0.9, this.t), b2c = 1 - Math.pow(0.999, this.t), self = this;

    for (var k = 0; k < H; k++) {
      (function (k) {
        var mW = self.m.W1[k], vW = self.v.W1[k];
        for (var d = 0; d < 2; d++) {
          mW[d] = 0.9 * mW[d] + 0.1 * gW1[k][d];
          vW[d] = 0.999 * vW[d] + 0.001 * gW1[k][d] * gW1[k][d];
          self.W1[k][d] -= lr * (mW[d] / b1c) / (Math.sqrt(vW[d] / b2c) + 1e-8);
        }
        self.m.b1[k] = 0.9 * self.m.b1[k] + 0.1 * gb1[k];
        self.v.b1[k] = 0.999 * self.v.b1[k] + 0.001 * gb1[k] * gb1[k];
        self.b1[k] -= lr * (self.m.b1[k] / b1c) / (Math.sqrt(self.v.b1[k] / b2c) + 1e-8);

        self.m.W2[k] = 0.9 * self.m.W2[k] + 0.1 * gW2[k];
        self.v.W2[k] = 0.999 * self.v.W2[k] + 0.001 * gW2[k] * gW2[k];
        self.W2[k] -= lr * (self.m.W2[k] / b1c) / (Math.sqrt(self.v.W2[k] / b2c) + 1e-8);
      })(k);
    }
    this.m.b2 = 0.9 * this.m.b2 + 0.1 * gb2;
    this.v.b2 = 0.999 * this.v.b2 + 0.001 * gb2 * gb2;
    this.b2 -= lr * (this.m.b2 / b1c) / (Math.sqrt(this.v.b2 / b2c) + 1e-8);

    return { loss: loss / N, acc: ok / N };
  };

  /* ---- roadmap: route switcher, expand-all + read-it checkmarks -------------------------
     The markup (site/roadmap.toml -> build.py) is complete without this script:
     every module is already a link. Here we only hide the other tracks and keep
     a private "done" list in localStorage. */
  $$('[data-widget="roadmap"]').forEach(function (root) {
    var tabs = $$(".rm-tab", root), tracks = $$(".rm-track", root);
    var store = {
      get: function (key, fallback) { try { return JSON.parse(localStorage.getItem(key)) || fallback; } catch (e) { return fallback; } },
      set: function (key, value) { try { localStorage.setItem(key, JSON.stringify(value)); } catch (e) {} }
    };
    var done = store.get("roadmap-done", {});

    function progress(track) {
      var keys = {};
      $$(".rm-mod[data-key]", track).forEach(function (m) { keys[m.dataset.key] = true; });
      var all = Object.keys(keys), n = all.filter(function (k) { return done[k]; }).length;
      $(".rm-bar i", track).style.width = (all.length ? n / all.length * 100 : 0) + "%";
      $(".rm-count", track).textContent = n + " / " + all.length;
    }
    function paint() {
      $$(".rm-mod[data-key]", root).forEach(function (mod) {
        var on = !!done[mod.dataset.key];
        mod.classList.toggle("is-done", on);
        $(".rm-check", mod).setAttribute("aria-pressed", on ? "true" : "false");
      });
      tracks.forEach(progress);
    }
    function select(id, remember) {
      tabs.forEach(function (t) { t.setAttribute("aria-selected", t.dataset.track === id ? "true" : "false"); });
      tracks.forEach(function (t) { t.classList.toggle("is-current", t.dataset.track === id); });
      if (remember) store.set("roadmap-track", id);
    }

    $$(".rm-expand", root).forEach(function (btn) {
      btn.setAttribute("aria-pressed", "false");
      btn.addEventListener("click", function () {
        var open = btn.getAttribute("aria-pressed") !== "true";
        $$(".stack-layer", btn.closest(".rm-track")).forEach(function (layer) { layer.open = open; });
        btn.setAttribute("aria-pressed", open ? "true" : "false");
      });
    });
    root.classList.add("is-live");
    tabs.forEach(function (tab) { tab.addEventListener("click", function () { select(tab.dataset.track, true); }); });
    root.addEventListener("click", function (e) {
      var check = e.target.closest && e.target.closest(".rm-check");
      if (!check) return;
      var key = check.parentNode.dataset.key;
      if (done[key]) delete done[key]; else done[key] = 1;
      store.set("roadmap-done", done);
      paint();
    });
    var fromHash = (location.hash.match(/^#track-([a-z0-9-]+)$/) || [])[1];
    var ids = tracks.map(function (t) { return t.dataset.track; });
    var first = ids.indexOf(fromHash) >= 0 ? fromHash : ids.indexOf(store.get("roadmap-track", "")) >= 0 ? store.get("roadmap-track", "") : ids[0];
    select(first, false);
    paint();
  });

  /* ---- quick-review question bank: show all / answered / ask-yourself, open or close all, draw one at random ---- */
  $$("[data-qbank-tools]").forEach(function (bar) {
    var root = bar.parentNode;
    var cards = $$("details.qa", root);
    var asks = $$(".qa-ask li", root);
    var shows = $$("[data-qb-show]", bar);
    var picker = $(".practice-picker", root);
    var select = picker && $("select", picker);
    var rows = cards.concat(asks);
    var sets = $$(".practice-set", root);
    var tier = "all";
    function inScope(row, key) {
      return !key || row.dataset.practiceTopic === key || row.dataset.practiceNote === key ||
        (row.dataset.unit && "set-" + row.dataset.unit === key);
    }
    bar.hidden = false;                           // the controls need this script; without it every question is listed
    var before = history.state && history.state.drawn;
    function show(which) {
      leaveDraw();
      root.setAttribute("data-qb-showing", which);
      shows.forEach(function (b) { b.setAttribute("aria-pressed", String(b.getAttribute("data-qb-show") === which)); });
      if (!select) return;
      var key = select.value;
      var total = 0;
      var hasAnswer = false;
      var hasPrompt = false;
      rows.forEach(function (row) {
        var matches = inScope(row, key) && (tier === "all" || row.dataset.tier === tier);
        if (matches && row.tagName === "DETAILS") hasAnswer = true;
        else if (matches) hasPrompt = true;
        row.hidden = !matches || (which === "ask" && row.tagName === "DETAILS") || (which === "answered" && row.tagName !== "DETAILS");
        if (!row.hidden) total++;
      });
      shows.forEach(function (button) {
        button.disabled = (button.dataset.qbShow === "ask" && !hasPrompt) ||
          (button.dataset.qbShow === "answered" && !hasAnswer);
      });
      $$("[data-qb=open], [data-qb=close]", bar).forEach(function (button) {
        button.disabled = !hasAnswer || which === "ask";
      });
      sets.forEach(function (set) {
        $$(".qa-list, .qa-ask", set).forEach(function (group) { group.hidden = !group.querySelector("[data-practice-note]:not([hidden])"); });
        set.hidden = !set.querySelector("[data-practice-note]:not([hidden])");
      });
      root.classList.toggle("practice-focused", Boolean(key) || tier !== "all");
      root.classList.toggle("practice-one-note", key.startsWith("note-"));
      $(".practice-status", picker).textContent = total ? (LANG === "zh" ? total + " 道题" : total + (total === 1 ? " question" : " questions"))
        : (LANG === "zh" ? "没有这一类题，试试「全部」。" : "No questions of this kind. Try All.");
      $(".qb-random", bar).disabled = !total;
    }
    /* One question at a time, right under the buttons: the others step aside until the reader goes back to the list.
       Questions answered on this page come first, each once, in a new order; the ones a note answers only when the
       reader asked for them or nothing else is left in view. */
    var deck = [], drawn = 0, decked = 0, parts = null;
    function make(tag, css, text) {
      var node = document.createElement(tag);
      node.className = css;
      if (text) node.textContent = text;
      if (tag === "button") node.type = "button";
      return node;
    }
    function remember(index) {
      try {
        var state = Object.assign({}, history.state);
        if (index === null) delete state.drawn; else state.drawn = index;
        history.replaceState(state, "");
      } catch (error) {}
    }
    function clearDrawn() {
      if (!parts) return;
      parts.row.classList.remove("is-picked");
      parts.row.removeEventListener("toggle", parts.update);
      parts.head.remove();
      parts.acts.remove();
      parts = null;
    }
    function leaveDraw() {
      if (!parts) return false;
      clearDrawn();
      deck = [];
      root.classList.remove("qb-drawing");
      remember(null);
      return true;
    }
    function draw(again) {
      if (!parts || !deck.length) {
        var which = root.getAttribute("data-qb-showing") || "all";
        var inView = function (row) { return !row.hidden; };
        deck = which === "ask" || (again && again.tagName !== "DETAILS") ? [] : cards.filter(inView);
        if (!deck.length) deck = asks.filter(inView);
        for (var i = deck.length - 1; i > 0; i--) {
          var j = Math.floor(Math.random() * (i + 1)), held = deck[i];
          deck[i] = deck[j];
          deck[j] = held;
        }
        // a new round doesn't open with the question that closed the last one
        if (parts && deck.length > 1 && deck[deck.length - 1] === parts.row) deck.unshift(deck.pop());
        decked = deck.length;
        drawn = 0;
      }
      if (again && deck.indexOf(again) >= 0) deck.push(deck.splice(deck.indexOf(again), 1)[0]);
      var pick = deck.pop();
      if (!pick) return;
      drawn++;
      clearDrawn();
      var folded = pick.tagName === "DETAILS";
      if (folded) pick.open = false;                // answer in your head first
      var quick = folded && pick.querySelector(".quick-exercise");
      var from = pick.querySelector(".qa-from");
      var source = pick.querySelector(".qa-open") || pick.querySelector("a[href]");
      var tag = pick.parentNode.tagName === "UL" ? "li" : "div";
      var head = make(tag, "qb-drawn-head"), acts = make(tag, "qb-drawn-acts");
      var back = make("button", "qb-text", LANG === "zh" ? "回到题目列表" : "Back to the list");
      head.append(make("span", "qb-drawn-count", (LANG === "zh" ? "第 " + drawn + " / " + decked + " 题" : "Question " + drawn + " of " + decked) +
        (from ? " · " + from.textContent.replace("↗", "").trim() : "")), back);
      var reveal = make("button", "lab-btn", quick ? (LANG === "zh" ? "作答" : "Answer it") : (LANG === "zh" ? "看答案" : "Show the answer"));
      var next = make("button", "lab-btn", LANG === "zh" ? "换一题" : "Another question");
      if (folded) acts.append(reveal);
      if (decked > 1) acts.append(next);
      if (source) {
        var link = make("a", "qb-text", LANG === "zh" ? "打开笔记 →" : "Open the note →");
        link.href = source.href;
        acts.append(link);
      }
      var update = function () {
        reveal.hidden = folded && pick.open;
        reveal.classList.toggle("is-primary", !reveal.hidden);
        next.classList.toggle("is-primary", reveal.hidden || !folded);
      };
      reveal.addEventListener("click", function () {
        pick.open = true;
        update();                                   // at once: the toggle event comes a moment later
        pick.querySelector("summary").focus({ preventScroll: true });
      });
      next.addEventListener("click", function () { draw(); });
      back.addEventListener("click", function () {
        leaveDraw();
        $(".qb-random", bar).focus({ preventScroll: true });
        bar.scrollIntoView({ block: "nearest", behavior: "instant" });
      });
      pick.addEventListener("toggle", update);
      parts = { row: pick, head: head, acts: acts, update: update };
      update();
      pick.before(head);
      pick.after(acts);
      pick.classList.add("is-picked");
      root.classList.add("qb-drawing");
      remember(rows.indexOf(pick));
      // the question is under the buttons already, unless the reader came from the end of a long answer
      var top = head.getBoundingClientRect().top;
      if (top < 64 || top > innerHeight * .8) (top < 64 ? head : bar).scrollIntoView({ block: "start", behavior: "instant" });
      var focus = pick.querySelector("summary, a");
      if (focus) focus.focus({ preventScroll: true });
    }
    bar.addEventListener("click", function (e) {
      var target = e.target.closest ? e.target.closest("button") : null;
      if (!target) return;
      if (target.hasAttribute("data-qb-show")) return show(target.getAttribute("data-qb-show"));
      var action = target.getAttribute("data-qb");
      if (action === "random") return draw();
      leaveDraw();
      if (action === "open" || action === "close") cards.forEach(function (c) { if (!c.hidden) c.open = action === "open"; });
    });
    if (select) {
      var anchors = $("[data-practice-anchors]", picker);
      $$(".practice-anchor, .review-anchor", root).forEach(function (marker) { anchors.appendChild(marker); });
      var head = document.querySelector(".article-head");
      if (head) head.prepend(anchors);
      picker.hidden = false;
      var practiceNav = $(".check-nav");
      var modes = $(".review-modes", root);
      var modeLinks = $$("[data-review]", modes);
      var originalParents = new Map(rows.map(function (row) { return [row, row.parentNode]; }));
      var units = new Map($$("[data-review-unit]", root).map(function (section) {
        return [section.dataset.reviewUnit, section];
      }));
      var layout = "";
      function groupQuestions(next) {
        if (layout === next) return;
        if (layout) originalParents.forEach(function (parent, row) { parent.appendChild(row); });
        layout = next;
        if (!layout) return;
        rows.filter(function (row) { return row.dataset.tier === layout; })
          .sort(function (left, right) { return left.dataset.order - right.dataset.order; })
          .forEach(function (row) {
            var group = units.get(row.dataset.unit);
            $(row.tagName === "DETAILS" ? ".qa-list" : ".qa-ask ul", group).appendChild(row);
          });
      }
      function syncReview(key, requested) {
        var unit = key.startsWith("set-");
        var topic = unit ? "" : key;
        var counts = {core: 0, quick: 0, focus: 0, extra: 0, all: 0};
        rows.forEach(function (row) {
          if (!inScope(row, topic)) return;
          counts[row.dataset.tier]++;
          counts.all++;
        });
        tier = unit ? select.selectedOptions[0].dataset.tier : counts[requested] ? requested : "all";
        modeLinks.forEach(function (link) {
          var name = link.dataset.review;
          link.hidden = !counts[name];
          link.hash = "practice-" + (topic ? topic + (name === "all" ? "" : "--" + name) : name);
          if (!unit && name === tier) link.setAttribute("aria-current", "true");
          else link.removeAttribute("aria-current");
        });
        modes.hidden = unit || modeLinks.filter(function (link) { return !link.hidden; }).length <= 2;
        var route = !topic && (tier === "core" || tier === "focus") ? tier : "";
        groupQuestions(route);
        var subjects = new Map();
        rows.forEach(function (row) {
          if (tier !== "all" && row.dataset.tier !== tier) return;
          var id = row.dataset.practiceTopic;
          subjects.set(id, (subjects.get(id) || 0) + 1);
        });
        $$("option[data-subject]", select).forEach(function (option) {
          var count = subjects.get(option.value);
          option.disabled = option.hidden = !count;
          option.textContent = option.dataset.subject + (count ? " (" + count + ")" : "");
        });
        $$("optgroup", select).forEach(function (group) {
          group.hidden = (group.dataset.tier || "") !== route || !group.querySelector("option:not([disabled])");
          group.disabled = group.hidden;
        });
        select.querySelector('option[value=""]').textContent = route ? (LANG === "zh" ? "全部题组" : "All sets") :
          (LANG === "zh" ? "全部专题" : "All topics");
      }
      function syncPracticeNav(key) {
        if (!practiceNav) return;
        var fragment = location.hash.startsWith("#q-") ? location.hash : "#practice-" + (key || tier);
        var active = null;
        $$("a", practiceNav).forEach(function (link) {
          if (link.hash === fragment) {
            link.setAttribute("aria-current", "location");
            active = link;
          } else link.removeAttribute("aria-current");
        });
        if (!active) return;
        var group = active.closest("details");
        if (group) group.open = true;
        requestAnimationFrame(function () {
          var bounds = practiceNav.getBoundingClientRect();
          var item = active.getBoundingClientRect();
          if (item.top < bounds.top || item.bottom > bounds.bottom) {
            practiceNav.scrollTop += item.top - bounds.top - bounds.height / 3;
          }
        });
      }
      function syncScope() {
        var previous = root.classList.contains("practice-focused");
        var parts = location.hash.startsWith("#practice-") ? location.hash.slice(10).split("--") : [];
        var globalTier = modeLinks.some(function (link) { return link.dataset.review === parts[0]; });
        var requested = !location.hash ? "core" : globalTier ? parts[0] : parts[1];
        var key = globalTier ? "" : parts[0] || "";
        var current = rows.find(function (row) { return row.dataset.practiceNote === key; });
        var source = $(".practice-source", picker);
        source.hidden = !current;
        if (current) source.href = (current.querySelector(".qa-open") || current.querySelector("a[href]")).href;
        else source.removeAttribute("href");
        var oldOption = select.querySelector("[data-current-note]");
        if (oldOption) oldOption.remove();
        if (current) {
          var title = document.getElementById("practice-" + key).dataset.practiceName;
          var shortTitle = title.split(/[:：]/, 1)[0].trim();
          var option = new Option((LANG === "zh" ? "本篇：" : "This note: ") + (shortTitle.length >= 3 ? shortTitle : title), key);
          option.title = title;
          option.dataset.currentNote = "";
          select.add(option, 0);
        }
        select.value = key && rows.some(function (row) { return inScope(row, key); }) ? key : "";
        syncReview(select.value, requested);
        syncPracticeNav(select.value.startsWith("set-") ? "" : select.value);
        show("all");
        if (previous && location.hash.startsWith("#q-")) {
          var track = document.getElementById(location.hash.slice(1));
          if (track) requestAnimationFrame(function () { track.scrollIntoView({block: "start"}); });
        }
      }
      select.addEventListener("change", function () {
        var key = select.value;
        if (key && !key.startsWith("set-") && tier !== "all" && rows.some(function (row) {
          return inScope(row, key) && row.dataset.tier === tier;
        })) key += "--" + tier;
        location.hash = "practice-" + (key || tier);
      });
      window.addEventListener("hashchange", syncScope);
      syncScope();
    } else show("all");
    // links to self-check.html#random land on a drawn question; Back from its note, on the same one
    if (Number.isInteger(before) && rows[before] && !rows[before].hidden) draw(rows[before]);
    else if (location.hash === "#random") draw();
  });

  /* ---- block tabs: on a narrow screen the strip scrolls, so bring the current block into view ---- */
  $$(".topbar-tabs").forEach(function (strip) {
    var current = $("a.active", strip);
    if (!current) return;
    function centerCurrentTab() {
      if (strip.scrollWidth <= strip.clientWidth) return;
      var stripBounds = strip.getBoundingClientRect();
      var currentBounds = current.getBoundingClientRect();
      strip.scrollLeft += currentBounds.left - stripBounds.left - (strip.clientWidth - currentBounds.width) / 2;
    }
    requestAnimationFrame(centerCurrentTab);
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(centerCurrentTab).observe(strip);
    } else {
      addEventListener("resize", centerCurrentTab, { passive: true });
    }
  });

  /* ---- Transformer lab -----------------------------------------------------
     Eight SVG figures (static/tx-lab.js + tx-lab.css). Only pages that embed a
     tx-* widget pay for them. */
  if ($('[data-widget^="tx-"]')) {
    var txBase = ((window.SITE && window.SITE.prefix) || "") + "static/tx-lab";
    var txVer = "?v=" + ((window.SITE && (window.SITE.assets || window.SITE.built)) || "");
    var txCss = document.createElement("link");
    txCss.rel = "stylesheet"; txCss.href = txBase + ".css" + txVer;
    document.head.appendChild(txCss);
    var txJs = document.createElement("script");
    txJs.src = txBase + ".js" + txVer;
    document.body.appendChild(txJs);
  }

  /* ---- Chapter figures ---------------------------------------------------------
     The stepper (static/algo-lab.js) and the figures drawn with it (static/figure-lab.js).
     They use the Transformer lab's readouts and colour roles, so tx-lab.css comes along. */
  if ($('[data-widget^="step-"]')) {
    var algoBase = ((window.SITE && window.SITE.prefix) || "") + "static/";
    var algoVer = "?v=" + ((window.SITE && (window.SITE.assets || window.SITE.built)) || "");
    ["tx-lab.css", "algo-lab.css"].forEach(function (file) {
      if (document.querySelector('link[href^="' + algoBase + file + '"]')) return;
      var link = document.createElement("link");
      link.rel = "stylesheet"; link.href = algoBase + file + algoVer;
      document.head.appendChild(link);
    });
    // the figures draw with algo-lab's stepper, so keep the two scripts in order
    ["algo-lab.js", "figure-lab.js"].forEach(function (file) {
      var script = document.createElement("script");
      script.src = algoBase + file + algoVer;
      script.async = false;
      document.body.appendChild(script);
    });
  }

  $$('[data-widget="xor"]').forEach(function (root) {
    var cv = $(".xor-canvas", root), ctx = cv.getContext("2d");
    var actBox = $(".xor-act", root), hidRange = $(".xor-hidden", root);
    var hidOut = $(".xor-hidden-out", root), reset = $(".xor-reset", root);
    var elStep = $(".xor-step", root), elLoss = $(".xor-loss", root), elAcc = $(".xor-acc", root);

    var data = makeData(30), net, hist, raf = null;
    var LIM = 3, CELL = 6;

    function init() {
      net = new Net(parseInt(hidRange.value, 10), actBox.checked);
      hist = [];
      hidOut.textContent = hidRange.value;
    }

    function palette() {
      return {
        ink: css("--ink", "#1b1e23"), rule: css("--rule", "#dee1e5"),
        muted: css("--muted", "#6c727b"), panel: css("--panel", "#fff"),
        c0: css("--link", "#2f5d7c"), c1: css("--ember", "#c8501e")
      };
    }

    function draw() {
      var P = palette(), W = cv.width, H = cv.height, S = H, pad = 0;
      ctx.clearRect(0, 0, W, H);

      /* -- left: decision surface ------------------------------------- */
      var px = function (x) { return pad + (x + LIM) / (2 * LIM) * S; };
      var py = function (y) { return pad + (LIM - y) / (2 * LIM) * S; };
      for (var gx = 0; gx < S; gx += CELL) {
        for (var gy = 0; gy < S; gy += CELL) {
          var x = (gx + CELL / 2) / S * 2 * LIM - LIM;
          var y = LIM - (gy + CELL / 2) / S * 2 * LIM;
          var z = net.forward(x, y).z2;
          var a = Math.min(0.30, 0.06 + Math.abs(Math.tanh(z * 0.8)) * 0.24);
          ctx.fillStyle = (z > 0 ? P.c1 : P.c0);
          ctx.globalAlpha = a;
          ctx.fillRect(pad + gx, pad + gy, CELL, CELL);
        }
      }
      ctx.globalAlpha = 1;
      data.forEach(function (p) {
        ctx.beginPath();
        ctx.arc(px(p.x), py(p.y), 3, 0, 7);
        ctx.fillStyle = p.t ? P.c1 : P.c0;
        ctx.fill();
        ctx.lineWidth = 1; ctx.strokeStyle = P.panel; ctx.stroke();
      });
      ctx.strokeStyle = P.rule; ctx.lineWidth = 1;
      ctx.strokeRect(pad + 0.5, pad + 0.5, S - 1, S - 1);

      /* -- right: loss curve ------------------------------------------ */
      var x0 = S + 26, w = W - x0 - 6, h = S - 34, y0 = 24;
      ctx.strokeStyle = P.rule;
      ctx.strokeRect(x0 + 0.5, y0 + 0.5, w - 1, h - 1);
      ctx.fillStyle = P.muted;
      ctx.font = '11px ui-sans-serif, -apple-system, system-ui, sans-serif';
      ctx.fillText(LANG === "en" ? "training loss" : "训练 loss", x0, y0 - 8);
      var LN2 = Math.log(2);
      ctx.setLineDash([3, 4]);
      ctx.beginPath();
      ctx.moveTo(x0, y0 + h - (LN2 / 0.8) * h); ctx.lineTo(x0 + w, y0 + h - (LN2 / 0.8) * h);
      ctx.strokeStyle = P.rule; ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = P.muted;
      ctx.fillText("ln 2", x0 + w - 26, y0 + h - (LN2 / 0.8) * h - 4);

      if (hist.length > 1) {
        ctx.beginPath();
        hist.forEach(function (l, i) {
          var X = x0 + (i / Math.max(hist.length - 1, 1)) * w;
          var Y = y0 + h - Math.min(l / 0.8, 1) * h;
          i ? ctx.lineTo(X, Y) : ctx.moveTo(X, Y);
        });
        ctx.strokeStyle = P.c1; ctx.lineWidth = 1.8; ctx.stroke();
      }
      if (!net.act) {
        ctx.fillStyle = P.muted;
        ctx.font = 'italic 12px Charter, Georgia, serif';
        var msg = LANG === "en" ? "no activation → stuck at ln 2" : "没有激活函数 → 卡在 ln 2";
        ctx.fillText(msg, x0 + 8, y0 + h - 12);
      }
    }

    function loop() {
      var r;
      for (var i = 0; i < 5; i++) r = net.step(data, 0.06);
      hist.push(r.loss);
      if (hist.length > 260) hist.shift();
      elStep.textContent = net.t;
      elLoss.textContent = r.loss.toFixed(3);
      elAcc.textContent = (r.acc * 100).toFixed(1) + "%";
      draw();
      raf = requestAnimationFrame(loop);
    }

    function restart() {
      if (raf) cancelAnimationFrame(raf);
      init(); draw();
      raf = requestAnimationFrame(loop);
    }

    actBox.addEventListener("change", restart);
    hidRange.addEventListener("input", function () { hidOut.textContent = hidRange.value; });
    hidRange.addEventListener("change", restart);
    reset.addEventListener("click", restart);
    addEventListener("themechange", draw);

    /* only run while on screen */
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting && !raf) raf = requestAnimationFrame(loop);
        else if (!e.isIntersecting && raf) { cancelAnimationFrame(raf); raf = null; }
      });
    }, { rootMargin: "120px" });
    init(); draw(); io.observe(root);
  });
})();
