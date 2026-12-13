(() => {
  const name = decodeURIComponent(document.currentScript.dataset.recipient);
  if (!window.SITE) return;
  window.SITE.noteAnswer = {
    name,
    async generate(payload, {signal}) {
      const response = await fetch('/_notes/answer', {
        method: 'POST', signal, credentials: 'omit', redirect: 'error',
        headers: {'Content-Type': 'application/json', 'X-Cooking-Notes': 'synthesize'},
        body: JSON.stringify(payload)
      });
      if (!response.ok) throw new Error('No verified response format');
      return response.json();
    }
  };
})();
