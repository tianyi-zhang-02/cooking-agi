(() => {
  'use strict';

  function receipt(lesson, step, chinese) {
    const say = (zh, en) => chinese ? zh : en;
    const words = chinese ? ['两杯', '冰', '拿铁', '外带'] : ['two', 'iced', 'lattes', 'to go'];
    const reset = say('再来一次', 'Start over');

    if (lesson === 'from-linear-to-neural') {
      const actual = 5;
      const gradient = 2 * (6 - actual);
      const weight = step ? -0.25 * gradient : 0;
      const minutes = [1, 2, 3].map(cups => 2 * cups + weight * Math.max(0, cups - 2));
      return {
        title: say('只改第三单的预测，怎么做？', 'Can we change just the third estimate?'),
        cells: minutes.map((time, index) => [
          say((index + 1) + ' 杯', index ? (index + 1) + ' cups' : '1 cup'),
          time + say(' 分钟', ' min'), index === 2 ? 'focus' : ''
        ]),
        math: '6 ' + (weight ? '− ' + Math.abs(weight) : '+ 0') + ' × 1 = ' + minutes[2] + say(' 分钟', ' min'),
        hint: step ? say('w 调到 −0.5。前两单都没超过两杯，只有第三单的预计时间缩短了半分钟。',
          'At w = −0.5, only the third estimate drops. It’s now half a minute closer.')
          : say('第三单只等了 5 分钟。把超过两杯的那 1 杯单独算，先让它的修正量 w 为 0。',
            'Three cups took 5 minutes. Start with a correction of zero per extra cup.'),
        action: step ? reset : say('调一次权重', 'Update once')
      };
    }

    if (lesson === 'tokenization') {
      const ids = [12, step ? 8 : 7, 31];
      const vectors = ['[1, 0]', step ? '[0, −1]' : '[0, 1]', '[1, 1]'];
      if (step) words[1] = say('热', 'hot');
      return {
        title: say('换个温度，哪一行变了？', 'Which row changes with the temperature?'),
        cells: ids.map((id, index) => [words[index], 'ID ' + id, index === 1 ? 'focus' : '', vectors[index]]),
        math: '[' + ids.join(', ') + ']',
        hint: step ? say('7 换成了 8，只有中间的向量变了。下一步仍用原单里的「冰」。',
          'Only the middle vector changes. We’ll go back to “iced” for attention.')
          : say('这次读小票上的字。每一段都有个编号，用它查到下面那对数。',
            'Now read the words. Each ID picks out the pair of numbers below it.'),
        action: step ? say('换回冰的', 'Back to iced') : say('换成热的', 'Make it hot')
      };
    }

    if (lesson === 'multi-head-attention') {
      const share = step ? 0.25 : 0.75;
      const other = 1 - share;
      const result = share * 2 + other * 4;
      return {
        title: say('头 ', 'Head ') + (step ? 'B' : 'A') + say(' 读到「冰」时', ' at “iced”'),
        cells: [[words[0], 100 * share + '%', 'first'], [words[1], 100 * other + '%', 'second'],
          [say('遮住', 'Masked'), '0%', 'muted']],
        share,
        math: share + ' × 2 + ' + other + ' × 4 = ' + result,
        hint: step ? say('这次更看重「冰」。75% 是给「冰」的权重，不是下一个词是「拿铁」的概率。',
          'Now “iced” gets 75% of the weight. That’s not the chance of “lattes”.')
          : say('沿用上一步的向量。第一项乘 2，第二项乘 4，再把两个数相加。',
            'For each vector, take twice the first entry plus four times the second.'),
        action: step ? say('换回头 A', 'Use head A') : say('换成头 B', 'Use head B')
      };
    }

    if (lesson === 'training-step') {
      const probabilities = [0.5, 0.25];
      const losses = probabilities.map(probability => -Math.log(probability));
      const mean = (losses[0] + losses[1]) / 2;
      const average = step === 2;
      const reading = step + 1;
      const target = step + 2;
      return {
        title: [say('读到「冰」，猜下一个词', 'Predict “lattes” after “iced”'),
          say('读到「拿铁」，再猜一次', 'Predict “to go” after “lattes”'),
          say('两次预测，平均扣多少分？', 'What’s the average loss?')][step],
        cells: words.map((word, index) => {
          if (average && index >= 2) return [word, losses[index - 2].toFixed(3), 'focus'];
          if (index > target) return ['···', say('遮住', 'Hidden'), 'muted'];
          if (index === target) return [word, probabilities[step].toFixed(2), 'focus'];
          if (!average && index === reading) return [word, say('读到', 'Here'), 'first'];
          return [word, say('前文', 'Given'), ''];
        }),
        math: average ? '−ln(0.50 × 0.25) ÷ 2 ≈ ' + mean.toFixed(3)
          : '−ln(' + probabilities[step].toFixed(2) + ') ≈ ' + losses[step].toFixed(3),
        hint: [say('模型给「拿铁」的概率是 0.50。下一步，读入小票上真正写的词。',
          'The model gave “lattes” a 0.50 chance. Now reveal the actual word.'),
          say('「外带」只分到 0.25，猜得没那么准，这一次损失更大。',
            'Only 0.25 went to “to go”. Lower probability means a bigger loss.'),
          say('只给后两个词打分，所以除以 2。格子里现在是损失，不是概率。',
            'Only two words count. Their boxes now show losses, not probabilities.')][step],
        action: [say('读入「拿铁」', 'Read “lattes”'), say('算平均损失', 'Average loss'), reset][step]
      };
    }

    if (lesson === 'kv-cache-and-inference') {
      const cached = step ? 4 : 3;
      return {
        title: step ? say('这时才存下「外带」的 K 和 V', 'Now “to go” enters the cache')
          : say('屏幕上有四段，缓存里有几段？', 'Is “to go” in the cache yet?'),
        cells: words.map((word, index) => index < 3 ? [word, 'K/V', 'first']
          : step ? [word, 'K/V', 'focus'] : [word, say('刚选出', 'New'), 'muted']),
        math: (step ? '3 + 1' : '3 + 0') + ' = ' + cached + say(' 个缓存位置', ' cached positions'),
        hint: step ? say('只给「外带」算 K 和 V。两轮处理了 4 个位置，每次都重算则要 7 个。',
          'Only “to go” needs new keys and values. That’s 4 positions instead of 7.')
          : say('读完「拿铁」就能选出「外带」，但模型还没读过自己选的词。',
            'Reading “lattes” was enough to suggest “to go”. The model hasn’t read its suggestion yet.'),
        action: step ? reset : say('读入「外带」', 'Read “to go”')
      };
    }
    throw new RangeError('Unknown café lesson');
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {receipt};
  if (typeof document === 'undefined') return;
  const slip = document.querySelector('[data-coffee]');
  if (!slip) return;
  const lesson = slip.dataset.coffee;
  const chinese = document.documentElement.lang.startsWith('zh');
  const motion = matchMedia('(prefers-reduced-motion: no-preference)');
  const row = slip.querySelector('.coffee-parts');
  const ratio = slip.querySelector('.coffee-ratio');
  const action = slip.querySelector('button');
  const steps = lesson === 'training-step' ? 3 : 2;
  const saved = history.state?.coffeeStep;
  let step = Number.isInteger(saved) && saved >= 0 && saved < steps ? saved : 0;

  function update(element, text, delay = 0) {
    if (element.textContent === text) return;
    element.textContent = text;
    if (slip.hidden || !motion.matches || !element.animate) return;
    element.getAnimations().forEach(animation => animation.cancel());
    element.animate([{opacity: 0.45, transform: 'translateY(3px)'}, {opacity: 1, transform: 'none'}],
      {duration: 160, delay, easing: 'ease-out', fill: 'backwards'});
  }

  function render() {
    const state = receipt(lesson, step, chinese);
    update(slip.querySelector('.coffee-title'), state.title);
    state.cells.forEach(([word, value, tone, vector], index) => {
      const cell = row.children[index] || row.appendChild(document.createElement('div'));
      cell.className = tone;
      const fields = vector ? [word, value, vector] : [word, value];
      fields.forEach((text, part) => {
        const field = cell.children[part] || cell.appendChild(document.createElement('span'));
        update(field, text, part * 30);
      });
    });
    if (state.share !== undefined) {
      ratio.hidden = false;
      ratio.style.setProperty('--share', state.share * 100 + '%');
    }
    update(slip.querySelector('.coffee-math'), state.math, 60);
    update(slip.querySelector('.coffee-hint'), state.hint, 90);
    action.textContent = state.action;
  }

  action.addEventListener('click', () => {
    step = (step + 1) % steps;
    render();
    history.replaceState({...history.state, coffeeStep: step}, '');
  });
  render();
  slip.hidden = false;

  // The slip carries over to the next note's slip only on that move. On any other switch it goes with the page
  // (page-transitions.css), so it gives up its names on both sides and takes them back once the switch is done.
  const head = slip.querySelector('.coffee-head');
  const names = value => { slip.style.viewTransitionName = head.style.viewTransitionName = value; };
  window.addEventListener('pagereveal', event => {
    const transition = event.viewTransition;
    names('');
    if (!transition) return;
    const type = window.navigation?.activation?.navigationType;
    if (location.hash === '#coffee-receipt' && (type === 'push' || type === 'replace')) {
      document.getElementById('coffee-receipt').scrollIntoView({block: 'start', behavior: 'instant'});
      transition.types?.add('coffee-receipt');
      return;
    }
    names('none');
    transition.finished.then(() => names(''), () => names(''));
  });

  window.addEventListener('pageswap', event => {
    const transition = event.viewTransition;
    if (!transition) return;
    transition.ready.catch(() => {});
    const target = event.activation?.entry.url;
    const bounds = slip.getBoundingClientRect();
    if (!motion.matches || !target?.endsWith('#coffee-receipt') || target !== slip.querySelector('a').href ||
        bounds.bottom <= 0 || bounds.top >= innerHeight) {
      names('none');
    }
  });
})();
