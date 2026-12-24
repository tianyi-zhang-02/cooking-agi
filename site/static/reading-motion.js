(() => {
  const browserChrome=document.querySelector('meta[name=theme-color]');
  function syncChrome() {
    const sheet=getComputedStyle(document.documentElement).getPropertyValue('--sheet').trim();
    if(browserChrome) browserChrome.content=sheet || getComputedStyle(document.body).backgroundColor;
  }
  syncChrome();
  new MutationObserver(syncChrome).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme','data-palette']});
})();
