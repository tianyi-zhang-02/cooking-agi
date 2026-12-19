(() => {
  const browserChrome=document.querySelector('meta[name=theme-color]');
  function syncChrome() {
    const sheet=getComputedStyle(document.documentElement).getPropertyValue('--sheet').trim();
    if(browserChrome) browserChrome.content=sheet || getComputedStyle(document.body).backgroundColor;
  }
  syncChrome();
  new MutationObserver(syncChrome).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme','data-palette']});

  const paths = document.querySelector(".home-paths");
  if (!paths) return;
  const links = Array.from(paths.querySelectorAll(".route-choices a"));
  const panels = links.map(link => document.getElementById(link.hash.slice(1)).closest("section"));
  let selected = 0;
  function showPath() {
    const target = document.getElementById(location.hash.slice(1));
    const index = target ? panels.findIndex(panel => panel.contains(target)) : 0;
    if (index >= 0) selected = index;
    panels.forEach((panel, position) => {
      panel.hidden = position !== selected;
      if (position === selected) links[position].setAttribute("aria-current", "location");
      else links[position].removeAttribute("aria-current");
    });
    if (target?.matches(".shelf-group")) target.open = true;
    const demo = target?.closest(".home-demo");
    if (demo) demo.open = true;
  }
  links.forEach(link => link.addEventListener("click", event => {
    if (event.button || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    if (location.hash !== link.hash) history.pushState(history.state, "", link.hash);
    showPath();
  }));
  paths.classList.add("is-ready");
  showPath();
  window.addEventListener("hashchange", showPath);
  window.addEventListener("pageshow", showPath);
})();
