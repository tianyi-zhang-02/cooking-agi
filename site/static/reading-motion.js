(() => {
  const browserChrome=document.querySelector('meta[name=theme-color]');
  function syncChrome() {
    const sheet=getComputedStyle(document.documentElement).getPropertyValue('--sheet').trim();
    if(browserChrome) browserChrome.content=sheet || getComputedStyle(document.body).backgroundColor;
  }
  syncChrome();
  new MutationObserver(syncChrome).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme','data-palette']});

  // The home's worked example sits in a closed <details>; a link to it (#first-calculation from the
  // start-small guide) opens it.
  if (!document.querySelector(".home-demo")) return;
  function openDemo() {
    const target = location.hash ? document.getElementById(location.hash.slice(1)) : null;
    const demo = target?.closest(".home-demo");
    if (demo) demo.open = true;
  }
  openDemo();
  window.addEventListener("hashchange", openDemo);
  window.addEventListener("pageshow", openDemo);
})();
