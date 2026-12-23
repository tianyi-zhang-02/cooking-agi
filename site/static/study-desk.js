document.addEventListener("DOMContentLoaded", () => {
  const english = document.documentElement.lang.startsWith("en");
  const words = (zh, en) => english ? en : zh;
  const directory = document.querySelector(".notes-directory");
  if (directory) {
    const entries = [...directory.querySelectorAll(".desk-entry")];
    const lang = document.querySelector(".topbar .lang-btn");
    const languagePath = new URL(lang.href);
    const links = [...directory.querySelectorAll(".directory-jumps a")];
    const headings = links.map(link => document.getElementById(link.hash.slice(1)));
    const paint = () => {
      const hash = location.hash;
      const current = entries.find(entry => "#" + entry.id === hash);
      for (const entry of entries) {
        entry.querySelector(".desk-peek").hidden = entry !== current;
        entry.querySelector("button").setAttribute("aria-expanded", String(entry === current));
      }
      if (current) lang.hash = hash;
    };
    function syncIndicator() {
      const edge = document.querySelector(".topbar").getBoundingClientRect().bottom + 60;
      const index = headings.reduce((last, heading, number) => heading.getBoundingClientRect().top <= edge ? number : last, 0);
      links.forEach((link, number) => number === index ? link.setAttribute("aria-current","location") : link.removeAttribute("aria-current"));
    }
    for (const entry of entries) {
      const button = entry.querySelector("button");
      button.hidden = false;
      button.addEventListener("click", () => {
        const opening = button.getAttribute("aria-expanded") !== "true";
        const hash = opening ? entry.id : entry.closest(".directory-shelf").querySelector("h2").id;
        history.replaceState(history.state, "", "#" + hash);
        lang.href = languagePath.pathname + languagePath.search + "#" + hash;
        paint();
      });
    }
    const preserveTopic = () => {
      if (entries.some(entry => "#" + entry.id === location.hash)) lang.hash = location.hash;
      else if (lang.hash.startsWith("#topic-")) lang.hash = links.some(link => link.hash === location.hash) ? location.hash : "";
    };
    ["focus","pointerenter","click"].forEach(event => lang.addEventListener(event, preserveTopic));
    addEventListener("hashchange", () => { paint(); preserveTopic(); syncIndicator(); });
    addEventListener("pageshow", paint);
    if ("IntersectionObserver" in window) {
      const observer = new IntersectionObserver(syncIndicator, {rootMargin:"-12% 0px -65%"});
      headings.forEach(heading => observer.observe(heading));
    }
    paint();
    syncIndicator();
    return;
  }

  const picker = document.querySelector(".practice-picker");
  if (!picker || picker.hidden) return;
  const select = picker.querySelector("select");
  const title = document.querySelector(".edition-copy h1");
  const kicker = document.querySelector(".edition-kicker");
  const original = {title:title.textContent, kicker:kicker.textContent};
  const change = document.createElement("button");
  change.type = "button";
  change.className = "desk-change";
  change.setAttribute("aria-controls", select.id);
  change.textContent = words("换一组题", "Change set");
  picker.prepend(change);
  const backlink = document.createElement("a");
  backlink.className = "desk-back";
  backlink.textContent = words("回专题目录", "Back to topics");
  picker.querySelector(".practice-foot").append(backlink);
  const root = picker.parentElement;
  const warmup = root.querySelector(".mask-check");
  if (warmup) {
    const choices = [...warmup.querySelectorAll(".mask-choices button")];
    const reason = warmup.querySelector(".mask-reason");
    const result = warmup.querySelector(".mask-result");
    const retry = warmup.querySelector(".mask-actions button");
    warmup.querySelector(".mask-choices").hidden = false;
    result.hidden = true;
    function answer(selected) {
      choices.forEach(button => button.setAttribute("aria-pressed", String(button === selected)));
      reason.textContent = selected ? selected.dataset.reason : "";
      retry.hidden = result.hidden = !selected;
    }
    choices.forEach(button => button.addEventListener("click", () => answer(button)));
    retry.addEventListener("click", () => {
      answer(null);
      choices[0].focus();
    });
  }
  function prepareExercise(row) {
    const exercise = row.querySelector(".quick-exercise");
    if (!exercise || exercise.querySelector(".quick-options")) return;
    const options = JSON.parse(exercise.dataset.options);
    const correct = options[0];
    const position = parseInt(row.dataset.practiceNote.slice(-6), 16) % options.length;
    options.shift();
    options.splice(position, 0, correct);
    const choices = document.createElement("div");
    choices.className = "quick-options";
    if (options.every(text => Array.from(text).length <= 6)) choices.classList.add("quick-short");
    choices.setAttribute("role", "group");
    choices.setAttribute("aria-label", row.querySelector(".qa-q").textContent);
    const result = exercise.querySelector(".quick-solution");
    const feedback = document.createElement("p");
    feedback.className = "quick-feedback";
    feedback.setAttribute("role", "status");
    const retry = document.createElement("button");
    retry.type = "button";
    retry.className = "quick-retry";
    retry.textContent = words("再试一次", "Try again");
    const more = document.createElement("a");
    more.className = "quick-more";
    more.href = "#practice-" + row.dataset.practiceTopic + "--quick";
    more.textContent = words("同专题的随堂题 →", "More checks on this topic →");
    function answer(selected) {
      for (const button of choices.children) {
        button.setAttribute("aria-pressed", String(button === selected));
        button.classList.toggle("right-choice", !!selected && button.textContent === correct);
      }
      feedback.textContent = !selected ? "" : selected.textContent === correct
        ? words("答对了。", "Correct.") : words("正确答案是 " + correct + "。", "The answer is " + correct + ".");
      more.hidden = retry.hidden = result.hidden = !selected;
    }
    for (const text of options) {
      const button = document.createElement("button");
      button.type = "button";
      button.textContent = text;
      button.addEventListener("click", () => answer(button));
      choices.append(button);
    }
    retry.addEventListener("click", () => {
      answer(null);
      choices.firstElementChild.focus();
    });
    result.before(choices, feedback);
    result.after(retry);
    exercise.append(more);
    answer(null);
  }
  const quickSet = root.querySelector("#q-quick")?.closest(".practice-set");
  const originalPlace = document.createTextNode("");
  quickSet?.before(originalPlace);
  let featured;
  function featureNote(key) {
    const active = key.startsWith("note-") && quickSet && quickSet.querySelector('[data-practice-note="' + key + '"]:not([hidden])');
    if (active === featured) return;
    if (featured) {
      featured.open = false;
      featured.classList.remove("quick-current");
      originalPlace.after(quickSet);
    }
    featured = active;
    root.classList.toggle("quick-only", !!active && root.querySelectorAll("[data-practice-note]:not([hidden])").length === 1);
    if (!active) return;
    picker.after(quickSet);
    active.classList.add("quick-current");
    active.open = true;
    prepareExercise(active);
  }
  function sync() {
    const key = select.value;
    const current = key && select.selectedOptions[0];
    const fromNote = key.startsWith("note-");
    const unit = key.startsWith("set-");
    featureNote(key);
    title.textContent = !current ? original.title : fromNote ? (current.title || current.textContent) : current.textContent.replace(/\s*\(\d+\)$/, "");
    kicker.textContent = current ? original.title : original.kicker;
    picker.classList.toggle("desk-scoped", !!current);
    picker.classList.remove("desk-editing");
    change.hidden = !current;
    change.setAttribute("aria-expanded","false");
    const hasTopic = current && !fromNote && !unit;
    backlink.hidden = !(hasTopic || unit);
    backlink.textContent = unit ? words("返回题组", "All sets") : words("回专题目录", "Back to topics");
    if (unit) backlink.href = "#practice-" + current.dataset.tier;
    else if (hasTopic) backlink.href = "../topics/index" + (english ? ".html" : ".zh.html") + "#topic-" + key;
    else backlink.removeAttribute("href");
    document.body.classList.toggle("desk-scoped-page", !!current);
  }
  change.addEventListener("click", () => {
    const open = picker.classList.toggle("desk-editing");
    change.setAttribute("aria-expanded", String(open));
    if (open) select.focus();
  });
  picker.addEventListener("keydown", event => {
    if (event.key === "Escape" && picker.classList.contains("desk-editing")) {
      picker.classList.remove("desk-editing");
      change.setAttribute("aria-expanded","false");
      change.focus();
    }
  });
  select.addEventListener("change", () => requestAnimationFrame(() => { if (!change.hidden) change.focus({preventScroll:true}); }));
  addEventListener("hashchange", sync);
  addEventListener("pageshow", sync);
  sync();
  function nextFor(row) {
    const visible = [...root.querySelectorAll("[data-practice-note]:not([hidden])")].filter(question => question.getClientRects().length);
    const index = visible.indexOf(row);
    return {target:visible[(index + 1) % visible.length], wrap:index === visible.length - 1};
  }
  root.addEventListener("toggle", event => {
    const row = event.target;
    if (!row.matches("details.qa[open]")) return;
    if (row.dataset.tier === "quick") prepareExercise(row);
    const answer = row.querySelector(".qa-answer");
    if (!answer) return;
    let next = answer.querySelector(".desk-next");
    if (!next) {
      next = document.createElement("button");
      next.type = "button";
      next.className = "desk-next";
      next.addEventListener("click", () => {
        const {target} = nextFor(row);
        if (!target || target === row) return;
        row.open = false;
        const nextControl = target.querySelector("summary,a");
        nextControl.focus({preventScroll:true});
        nextControl.scrollIntoView({block:"center"});
      });
      answer.append(next);
    }
    const {target,wrap} = nextFor(row);
    next.hidden = !target || target === row;
    next.textContent = wrap ? words("回到第一题 ↑","First question ↑") : words("看下一题 →","Next question →");
  }, true);
});
