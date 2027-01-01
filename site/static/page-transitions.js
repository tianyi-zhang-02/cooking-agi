/* Page switches: what kind of move each one is, for page-transitions.css, and the title of a list row that
   grows into the title of the note it opens. Loaded in <head>, so it hears the new page's first pagereveal.
   The old page names the kind on pageswap; the new page reads it on pagereveal and tells Back from Forward
   itself. Browsers without cross-document view transitions never fire either event. */
(() => {
  'use strict';
  const key = 'cooking-agi:page-switch';

  // A switch the browser drops (Chrome drops one when the pointer moves right after the click) rejects promises
  // the page is never handed. The reader just gets the plain switch, so it is not an error.
  addEventListener('unhandledrejection', event => {
    const reason = event.reason;
    if (reason && reason.name === 'InvalidStateError' && /^Transition was aborted/.test(reason.message)) event.preventDefault();
  });
  const quiet = transition => {
    for (const promise of [transition.ready, transition.finished, transition.updateCallbackDone]) promise.catch(() => {});
  };

  let named = [];
  const name = (element, value) => { element.style.viewTransitionName = value; named.push(element); };
  const unname = () => { named.forEach(element => { element.style.viewTransitionName = ''; }); named = []; };

  let clicked = null;
  addEventListener('click', event => {
    clicked = event.target instanceof Element ? event.target.closest('a[href]') : null;
  }, true);

  function kindOf(link) {
    if (!link) return 'deeper';
    if (link.closest('#side')) return 'side';
    if (link.matches('[data-plan-step="next"], .page-turn-next')) return 'next';
    if (link.matches('[data-plan-step="prev"], .page-turn-prev')) return 'prev';
    if (link.closest('.topbar')) return 'top';
    return 'deeper';
  }

  // On Back or a reload the browser returns the reader to their place, more than once while the page loads. That
  // is not a move to watch: with the site's smooth scrolling (style.css) a slow page would glide there, from the
  // top or from near by. So nothing glides until the reader's first click; a jump inside the page starts with one.
  try {
    if (performance.getEntriesByType('navigation')[0].type !== 'navigate') {
      const root = document.documentElement;
      root.style.scrollBehavior = 'auto';
      addEventListener('click', () => { root.style.scrollBehavior = ''; }, {capture: true, once: true});
    }
  } catch (error) {}

  addEventListener('pageswap', event => {
    unname();
    const transition = event.viewTransition;
    const url = event.activation && event.activation.entry && event.activation.entry.url;
    if (!transition || !url) return;
    quiet(transition);
    const link = clicked && clicked.href === url ? clicked : null;
    const kind = event.activation.navigationType === 'traverse' ? 'traverse' : kindOf(link);
    // a row in a list of notes (a study plan, All notes, a topic page)
    const title = kind === 'deeper' && link && link.matches('.plan-row, .nl-link, .topic-link') &&
      link.querySelector('.plan-title, .nl-name, :scope > strong');
    if (title) name(title, 'note-title');
    try { sessionStorage.setItem(key, JSON.stringify({url, kind, title: Boolean(title)})); } catch (error) {}
  });

  addEventListener('pagereveal', event => {
    let saved = null;
    try {
      saved = JSON.parse(sessionStorage.getItem(key));
      sessionStorage.removeItem(key);
    } catch (error) {}
    // a page back from the back/forward cache still carries the names it left with
    unname();
    const transition = event.viewTransition;
    if (!transition) return;
    quiet(transition);
    const activation = window.navigation && navigation.activation;
    const type = activation && activation.navigationType;
    if (type === 'reload') {
      transition.skipTransition();
      return;
    }
    if (!saved || saved.url !== location.href) saved = null;
    let kind = saved ? saved.kind : 'deeper';
    if (type === 'traverse') kind = activation.from && activation.entry.index < activation.from.index ? 'back' : 'forward';
    if (transition.types) transition.types.add(kind);
    const heading = kind === 'deeper' && saved && saved.title && document.querySelector('.article-head h1');
    if (heading) name(heading, 'note-title');
    transition.finished.then(unname, unname);
  });
})();
