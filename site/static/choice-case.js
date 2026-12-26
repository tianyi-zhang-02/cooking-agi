/* Design 04's "Which fix" case (site/choice_case.py): pick a failure from the log, then the fix you would try first.
   Every case and verdict is already in the page; this only shows the picked case and, once a fix is picked, its
   verdict. Picking another failure clears the fix, so each verdict is a choice the reader made. */
(() => {
  'use strict';
  for (const root of document.querySelectorAll('[data-choice-case]')) {
    const work = root.querySelector('.choice-work');
    const cases = [...root.querySelectorAll('[data-case-pick]')];
    const fixes = [...root.querySelectorAll('[data-fix-pick]')];
    const parts = [...root.querySelectorAll('[data-for]')];
    const hint = root.querySelector('.choice-hint');
    let current = cases[0].dataset.casePick;
    let chosen = '';
    function show() {
      for (const button of cases) button.setAttribute('aria-pressed', String(button.dataset.casePick === current));
      for (const button of fixes) button.setAttribute('aria-pressed', String(button.dataset.fixPick === chosen));
      for (const part of parts) part.hidden = part.dataset.for !== current && part.dataset.for !== `${current}-${chosen}`;
      hint.hidden = Boolean(chosen);
      root.dataset.fix = chosen;
    }
    for (const button of cases) button.addEventListener('click', () => {
      current = button.dataset.casePick;
      chosen = '';
      show();
    });
    for (const button of fixes) button.addEventListener('click', () => {
      chosen = button.dataset.fixPick;
      show();
    });
    show();
    work.hidden = false;
  }
})();
