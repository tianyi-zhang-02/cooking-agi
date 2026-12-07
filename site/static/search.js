(function () {
  "use strict";

  function normalize(value) {
    return String(value || "").normalize("NFKC").toLowerCase().trim();
  }

  function safePath(value) {
    return value === "index.zh.html" || (typeof value === "string" && /^(?:[a-zA-Z0-9_-]+\/)*[a-zA-Z0-9_-]+(?:\.en)?\.html$/.test(value));
  }

  // the form a query and the notes are compared in: hyphens, slashes and underscores read as
  // spaces ("kv-cache" finds "KV cache"), and a Latin word glued to Chinese stands apart ("kv缓存")
  function fold(value) {
    return normalize(value).replace(/[-_/·・]+/g, " ")
      .replace(/([a-z0-9])(?=[㐀-鿿])|([㐀-鿿])(?=[a-z0-9])/g, "$1$2 ")
      .replace(/\s+/g, " ").trim();
  }

  // the next place term occurs in text from position from; a Latin term only where a word
  // starts, so "lora" is not found inside "exploration" or "rope" inside "property"
  function find(text, term, from) {
    var latin = /^[a-z0-9]/.test(term), at = text.indexOf(term, from);
    while (latin && at > 0 && /[a-z0-9]/.test(text[at - 1])) at = text.indexOf(term, at + 1);
    return at;
  }

  function has(text, term) { return find(text, term, 0) >= 0; }

  // the same text with its spaces taken out, so "flash attention" meets "FlashAttention" and "kvcache" meets "KV cache"
  function tight(value) { return value.replace(/\s+/g, ""); }

  function count(text, term, cap) {
    var found = 0, at = find(text, term, 0);
    while (at >= 0 && found < cap) { found++; at = find(text, term, at + term.length); }
    return found;
  }

  function isSection(section) {
    return Array.isArray(section) && section.length === 4 &&
      section.every(function (value) { return typeof value === "string"; });
  }

  // Each note arrives cut at its headings: [anchor, heading, prose, code].
  function prepareIndex(items) {
    if (!Array.isArray(items)) throw new Error("Invalid search index");
    return items.filter(function (item) {
      return item && safePath(item.u) && ["zh", "en"].includes(item.l) &&
        [item.t, item.s].every(function (value) { return typeof value === "string"; }) &&
        Array.isArray(item.h);
    }).map(function (item) {
      var title = fold(item.t + " " + (typeof item.a === "string" ? item.a : ""));
      return { u: item.u, t: item.t, s: item.s, l: item.l, d: typeof item.d === "string" ? item.d : "",
        // where the note sits in reading order, and whether it is a deep dive under a core note
        o: typeof item.o === "number" ? item.o : 10000, x: item.x === 1,
        // the other language's title too, so an English term finds the Chinese note
        title: title, name: fold(item.t), section: fold(item.s),
        sections: item.h.filter(isSection).map(function (section) {
          return { anchor: section[0], heading: section[1], text: section[2],
            head: fold(section[1]), body: fold(section[2] + " " + section[3]) };
        }) };
    });
  }

  function rankNotes(items, query, language, allLanguages) {
    var phrase = fold(query);
    if (!phrase) return [];
    var terms = [...new Set(phrase.split(" "))];
    var close = tight(phrase);
    var compact = /^[a-z0-9㐀-鿿]{3,64}$/.test(close) ? new RegExp(
      (/^[a-z0-9]/.test(close) ? "(?:^|[^a-z0-9])" : "") + [...close].join(" *") +
      (/[a-z0-9]$/.test(close) ? "(?![a-z0-9])" : "")) : null;
    var named = function (item) { return compact && compact.test(item.title); };
    return items.filter(function (item) {
      return (allLanguages || item.l === language) && (named(item) || terms.every(function (term) {
        return has(item.title, term) || has(item.section, term) || item.sections.some(function (section) {
          return has(section.head, term) || has(section.body, term);
        });
      }));
    }).map(function (item) {
      var inTitle = has(item.title, phrase) || named(item);
      var aboutIt = inTitle || terms.every(function (term) { return has(item.title, term); });
      var score = inTitle ? 80 : 0;
      if (item.name === phrase) score += 80;
      // a note named for the query ("KV cache：…", "LoRA 与 QLoRA") comes before one that mentions it
      if (item.name.indexOf(phrase) === 0 || (compact && item.name.search(compact) === 0)) score += 16;
      // the title decides; how often the body repeats a word only separates notes that tie on it
      terms.forEach(function (term) {
        score += has(item.title, term) || inTitle ? 24 : has(item.section, term) ? 8 : 1;
        score += item.sections.reduce(function (sum, section) {
          return Math.min(6, sum + count(section.body, term, 6));
        }, 0);
        // a heading about the word counts only when the title is not already about it
        if (!inTitle && item.sections.some(function (section) { return section.anchor && has(section.head, term); })) score += 6;
      });
      // the section that matched best: a heading counts most, then how often the words appear there
      var best = null, bestPoints = 0;
      item.sections.forEach(function (section) {
        var points = 0, every = true;
        terms.forEach(function (term) {
          var inHeading = has(section.head, term), inBody = count(section.body, term, 6);
          points += (inHeading ? 10 : 0) + inBody;
          every = every && (inHeading || inBody > 0);
        });
        if (every) points += 5;
        if (points > bestPoints) { best = section; bestPoints = points; }
      });
      // a note about the query opens at the top; otherwise at the section that matched
      var open = best && best.anchor && !aboutIt ? best : null;
      // a deep dive after the core notes that match as well: a title match (80+) still beats any body mention
      if (item.x) score -= 20;
      var preview = (best && best.text) || (item.sections.find(function (section) { return section.text; }) || { text: "" }).text;
      return { score: score, order: item.o, hit: { u: item.u, t: item.t, s: item.s, l: item.l, d: item.d, deep: item.x, titleMatch: aboutIt,
        anchor: open ? open.anchor : "", heading: open ? open.heading : "", preview: preview } };
    }).sort(function (left, right) {
      return right.score - left.score || (right.hit.l === language) - (left.hit.l === language) ||
        left.order - right.order || left.hit.t.localeCompare(right.hit.t, language);
    }).map(function (ranked) { return ranked.hit; });
  }

  function excerpt(text, query) {
    var clean = text.replace(/\s+/g, " ").trim();
    var terms = fold(query).split(" ").filter(Boolean);
    var positions = terms.map(function (term) { return clean.toLowerCase().indexOf(term); })
      .filter(function (position) { return position >= 0; });
    var start = Math.max(0, (positions.length ? Math.min(...positions) : 0) - 16);
    return (start ? "…" : "") + clean.slice(start, start + 90) + (clean.length > start + 90 ? "…" : "");
  }

  if (typeof module !== "undefined" && module.exports) {
    module.exports = { normalize: normalize, fold: fold, safePath: safePath, prepareIndex: prepareIndex,
      rankNotes: rankNotes, excerpt: excerpt };
  }
  if (typeof document === "undefined") return;
  var dialog = document.querySelector(".note-search");
  if (!dialog || typeof dialog.showModal !== "function") return;
  var language = window.SITE.lang === "en" ? "en" : "zh";
  var batchSize = 6;
  var copy = language === "zh" ? {
    start: "最近看过", hint: "中文概念、英文术语都能搜。试试：",
    loading: "正在查找…", empty: "还没找到这条笔记", emptyHint: "试试更短的关键词，或切换到「中英一起搜」。",
    failed: "搜索暂时没加载出来", failedHint: "笔记还在，可以重试一次，或先从侧栏浏览。",
    retry: "重新加载", count: " 篇笔记", single: " 篇笔记", notes: "标题匹配", sections: "正文与小节"
  } : {
    start: "Recently read", hint: "Search a concept, a model or a term. Try:",
    loading: "Searching…", empty: "No matching notes yet", emptyHint: "Try a shorter term, or search both languages.",
    failed: "Search couldn't load", failedHint: "You can try again, or browse the notes from the sidebar.",
    retry: "Try again", count: " notes", single: " note", notes: "Matching titles", sections: "In the text"
  };
  var SUGGEST = ["Attention", "KV cache", "RLHF", "LoRA"];
  var input = dialog.querySelector("input");
  var results = dialog.querySelector("ol");
  var more = dialog.querySelector(".note-search-more");
  var empty = dialog.querySelector(".note-search-empty");
  var status = dialog.querySelector("[role=status]");
  var scopeButtons = Array.from(dialog.querySelectorAll("[data-search-scope]"));
  var openers = Array.from(document.querySelectorAll("[data-search-open]"));
  var indexes = {}, allLanguages = false, request = 0, timer = null, composing = false, opener = null, active = -1;

  // One file per language, versioned by its content: the other language loads only when asked
  // for, and a reader keeps the cached copy until the notes change.
  function loadIndex(lang) {
    if (!indexes[lang]) {
      var version = (window.SITE.search && window.SITE.search[lang]) || window.SITE.built || "";
      indexes[lang] = fetch((window.SITE.prefix || "") + "search-index." + lang + ".json?v=" + encodeURIComponent(version))
        .then(function (response) {
          if (!response.ok) throw new Error("Search unavailable");
          return response.json();
        }).then(prepareIndex).catch(function (error) {
          delete indexes[lang];
          throw error;
        });
    }
    return indexes[lang];
  }

  function loadIndexes() {
    var languages = allLanguages ? [language, language === "zh" ? "en" : "zh"] : [language];
    return Promise.all(languages.map(loadIndex)).then(function (lists) { return [].concat.apply([], lists); });
  }

  function element(tag, className, text) {
    var node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function highlighted(tag, className, text, query) {
    var node = element(tag, className);
    var words = fold(query).split(" ").filter(Boolean).sort(function (left, right) { return right.length - left.length; });
    if (!words.length) { node.textContent = text; return node; }
    var pattern = new RegExp(words.map(function (word) { return word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"); }).join("|"), "gi");
    var offset = 0;
    for (var match of text.matchAll(pattern)) {
      if (/^[a-z0-9]/i.test(match[0]) && match.index > 0 && /[a-z0-9]/i.test(text[match.index - 1])) continue;
      node.append(document.createTextNode(text.slice(offset, match.index)), element("mark", "", match[0]));
      offset = match.index + match[0].length;
    }
    node.append(document.createTextNode(text.slice(offset)));
    return node;
  }

  function emptyState(title, hint, suggestions, retry) {
    results.hidden = true;
    empty.hidden = false;
    setActive(-1);
    var hintNode = element("p", "", hint);
    empty.replaceChildren(element("h3", "", title), hintNode);
    if (suggestions) {
      var topics = element("div", "note-search-topics");
      SUGGEST.forEach(function (topic) {
        var button = element("button", "", topic);
        button.type = "button";
        button.addEventListener("click", function () { input.value = topic; input.focus(); render(); });
        topics.append(button);
      });
      hintNode.append(topics);
    }
    if (retry) {
      var button = element("button", "note-search-retry", copy.retry);
      button.type = "button";
      button.addEventListener("click", function () { input.focus(); render(); });
      empty.append(button);
    }
  }

  // one row of the list: an option the arrow keys reach with the cursor still in the field
  function option(link) {
    var row = element("li");
    row.setAttribute("role", "option");
    row.id = "note-search-option-" + results.querySelectorAll("[role=option]").length;
    link.tabIndex = -1;
    link.addEventListener("click", function () { dialog.close(); });   // a section on this page only scrolls
    link.addEventListener("pointermove", function () { setActive(options().indexOf(row)); });
    row.append(link);
    results.append(row);
  }

  function options() { return Array.from(results.querySelectorAll("[role=option]")); }

  function setActive(position) {
    var rows = options();
    active = rows.length ? Math.max(-1, Math.min(position, rows.length - 1)) : -1;
    rows.forEach(function (row, index) {
      row.classList.toggle("is-active", index === active);
      row.setAttribute("aria-selected", String(index === active));
    });
    if (active >= 0) {
      input.setAttribute("aria-activedescendant", rows[active].id);
      rows[active].scrollIntoView({ block: "nearest" });
    } else input.removeAttribute("aria-activedescendant");
    input.setAttribute("aria-expanded", String(rows.length > 0 && !results.hidden));
  }

  function label(text) {
    var item = element("li", "note-search-group", text);
    item.setAttribute("role", "presentation");
    results.append(item);
  }

  // nothing typed: the notes this browser read last, then a few words to try
  function recent() {
    var read = Array.from(document.querySelectorAll('#side-directory [data-lib-list="recent"] a.lib-item')).slice(0, 6);
    if (!read.length) { emptyState(language === "zh" ? "从一个词开始" : "Start with a word", copy.hint, true); return; }
    empty.hidden = true;
    results.hidden = false;
    label(copy.start);
    read.forEach(function (item) {
      var link = element("a", "note-search-result");
      link.href = item.getAttribute("href");
      var place = item.querySelector("small");
      link.append(element("strong", "note-search-title", (item.querySelector("strong") || item).textContent.trim()));
      if (place) link.append(element("span", "note-search-context", place.textContent.trim()));
      option(link);
    });
    var tail = element("li", "note-search-tail");
    tail.setAttribute("role", "presentation");
    var tip = element("p", "", copy.hint);
    var topics = element("span", "note-search-topics");
    SUGGEST.forEach(function (topic) {
      var button = element("button", "", topic);
      button.type = "button";
      button.addEventListener("click", function () { input.value = topic; input.focus(); render(); });
      topics.append(button);
    });
    tip.append(topics);
    tail.append(tip);
    results.append(tail);
    setActive(0);
  }

  async function render() {
    clearTimeout(timer);
    var current = ++request;
    var query = input.value.trim();
    more.hidden = true;
    more.onclick = null;
    status.textContent = "";
    results.replaceChildren();
    if (!query) { recent(); return; }
    emptyState(copy.loading, "");
    status.textContent = copy.loading;
    try {
      var index = await loadIndexes();
      if (current !== request || !dialog.open) return;
      var hits = rankNotes(index, query, language, allLanguages);
      var total = hits.length + (hits.length === 1 ? copy.single : copy.count);
      status.textContent = total;
      if (!hits.length) { emptyState(copy.empty, copy.emptyHint); return; }
      empty.hidden = true;
      results.hidden = false;
      // notes named for the query first, then the sections that mention it (round 10)
      var named = hits.filter(function (item) { return item.titleMatch; });
      var inSections = hits.filter(function (item) { return !item.titleMatch; });
      var ordered = named.concat(inSections);
      var shown = 0;
      function appendResult(item, position) {
        if (named.length && inSections.length && (position === 0 || position === named.length)) {
          label(position === 0 ? copy.notes : copy.sections);
        }
        var link = element("a", "note-search-result");
        var explicitLanguage = item.u === "index.html" && item.l === "en" ? "?lang=en" : "";
        link.href = (window.SITE.prefix || "") + item.u + explicitLanguage + (item.anchor ? "#" + encodeURIComponent(item.anchor) : "");
        link.lang = item.l;
        // the title (and the section a hit opens at); on the right, where the note sits ("topic · group"),
        // with a language tag only on a note in the other language; under it, one line of the text
        link.append(highlighted("strong", "note-search-title", item.t, query));
        var context = element("span", "note-search-context");
        if (item.deep) context.append(element("span", "note-search-depth", language === "zh" ? "深读" : "Deep dive"));
        var place = item.deep ? item.s.replace(/ · (?:深入|deep dive)$/i, "") : item.s;
        context.append(highlighted("span", "note-search-category", place, query));
        if (item.l !== language) context.append(element("span", "note-search-language", item.l === "en" ? "EN" : "ZH"));
        link.append(context);
        if (item.heading) link.append(highlighted("span", "note-search-section", item.heading, query));
        // a note found as a whole shows its own one line (site/summaries.toml); a section shows its text
        link.append(highlighted("span", "note-search-excerpt", !item.heading && item.d ? item.d : excerpt(item.preview, query), query));
        option(link);
      }
      function showBatch() {
        if (current !== request || !dialog.open) return;
        var start = shown;
        shown = Math.min(start + batchSize, ordered.length);
        for (var position = start; position < shown; position++) appendResult(ordered[position], position);
        var remaining = ordered.length - shown;
        more.hidden = !remaining;
        more.textContent = language === "zh" ? "再看 " + Math.min(batchSize, remaining) + " 篇" : "Show " + Math.min(batchSize, remaining) + " more";
        status.textContent = total + (remaining ? (language === "zh" ? " · 已显示 " + shown + " 篇" : " · Showing " + shown) : "");
        if (start) { input.focus({preventScroll: true}); setActive(start); }
      }
      more.onclick = showBatch;
      showBatch();
      dialog.querySelector(".note-search-body").scrollTop = 0;
      setActive(0);
    } catch (error) {
      if (current !== request || !dialog.open) return;
      status.textContent = copy.failed;
      emptyState(copy.failed, copy.failedHint, false, true);
    }
  }

  function openSearch(trigger) {
    if (dialog.open) { input.focus(); return; }
    opener = trigger;
    document.dispatchEvent(new Event("notes:search-opening"));
    var menu = document.querySelector(".icon-btn.menu");
    if (menu && menu.getAttribute("aria-expanded") === "true") { menu.click(); opener = menu; }
    place(trigger);
    dialog.showModal();
    document.documentElement.classList.add("search-is-open");
    input.focus();
    input.select();
    render();
  }

  // on a wide screen the dialog opens over the field in the top bar, centred on it; elsewhere near the top
  function place(trigger) {
    if (!dialog.style) return;
    dialog.style.removeProperty("left");
    dialog.style.removeProperty("margin-left");
    var field = trigger && trigger.closest && trigger.closest(".topbar .search-toggle");
    if (!field || window.innerWidth < 900) return;
    var box = field.getBoundingClientRect();
    var width = Math.min(680, window.innerWidth - 32);
    var left = Math.max(16, Math.min(box.left + box.width / 2 - width / 2, window.innerWidth - width - 16));
    dialog.style.marginLeft = "0";
    dialog.style.left = left + "px";
  }

  // start fetching the moment a reader reaches for search, not when the dialog opens
  function warm() { loadIndex(language).catch(function () {}); }
  var platform = typeof navigator === "undefined" ? "" : navigator.platform || navigator.userAgent || "";
  var apple = /Mac|iPhone|iPad/.test(platform);
  openers.forEach(function (button) {
    button.hidden = false;
    var key = button.querySelector && button.querySelector("kbd");   // the cover's box names the shortcut
    if (key && !apple) key.textContent = "Ctrl K";
    button.addEventListener("click", function () { openSearch(button); });
    ["pointerenter", "pointerdown", "focus"].forEach(function (name) { button.addEventListener(name, warm); });
  });
  dialog.querySelector(".note-search-close").addEventListener("click", function () { dialog.close(); });
  dialog.addEventListener("close", function () {
    request++;
    clearTimeout(timer);
    composing = false;
    document.documentElement.classList.remove("search-is-open");
    if (opener && opener.isConnected) opener.focus({ preventScroll: true });
  });
  dialog.addEventListener("click", function (event) {
    if (event.target !== dialog) return;
    var bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  });
  input.addEventListener("compositionstart", function () { composing = true; clearTimeout(timer); request++; });
  input.addEventListener("compositionend", function () { composing = false; render(); });
  input.addEventListener("input", function () {
    request++;
    more.hidden = true;
    clearTimeout(timer);
    results.replaceChildren();
    status.textContent = "";
    if (!input.value.trim()) { render(); return; }     // back to the notes read last
    emptyState(copy.loading, "");
    if (!composing) timer = setTimeout(render, 140);
  });
  scopeButtons.forEach(function (button) {
    button.addEventListener("click", function () {
      allLanguages = button.dataset.searchScope === "all";
      scopeButtons.forEach(function (item) { item.setAttribute("aria-pressed", String(item === button)); });
      render();
    });
  });
  dialog.addEventListener("keydown", function (event) {
    if (event.key === "Tab") {
      var controls = Array.from(dialog.querySelectorAll("button:not([disabled]), input:not([disabled]), a[href]"))
        .filter(function (control) { return !control.closest("[hidden]") && control.tabIndex !== -1; });
      var boundary = event.shiftKey ? controls[0] : controls[controls.length - 1];
      if (controls.length && document.activeElement === boundary) {
        event.preventDefault();
        controls[event.shiftKey ? controls.length - 1 : 0].focus();
      }
      return;
    }
    if (event.isComposing || composing) return;
    if (event.key === "Escape") {
      event.preventDefault();
      dialog.close();
      return;
    }
    var rows = options();
    if (!rows.length || document.activeElement !== input || results.hidden) return;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      setActive((active + (event.key === "ArrowDown" ? 1 : rows.length - 1)) % rows.length);
    } else if (event.key === "Enter" && active >= 0) {
      event.preventDefault();
      var link = rows[active].querySelector("a");
      if (event.metaKey || event.ctrlKey) window.open(link.href, "_blank", "noopener");
      else link.click();
    }
  });
  document.addEventListener("keydown", function (event) {
    var target = event.target;
    if (event.isComposing || composing || event.altKey || event.defaultPrevented) return;
    var command = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k";
    var slash = event.key === "/" && !event.metaKey && !event.ctrlKey && !event.shiftKey &&
      !target.closest("input, textarea, select, [contenteditable]:not([contenteditable=false])");
    if ((command || slash) && !document.querySelector("dialog[open]:not(.note-search)")) {
      event.preventDefault();
      openSearch(target);
    }
  });
}());
