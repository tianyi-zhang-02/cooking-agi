const assert = require('node:assert/strict');
const {once} = require('node:events');
const {createServer} = require('node:http');
const {chromium, devices} = require('playwright');

async function main() {
  const {notesServer} = await import('../serve.mjs');
  const {modelProvider} = await import('../model.mjs');
  const calls = [];
  const fixture = createServer(async (request, response) => {
    let body = '';
    for await (const chunk of request) body += chunk;
    calls.push(JSON.parse(JSON.parse(body).messages[1].content));
    const content = JSON.stringify({paragraphs: [{text: 'Test response', citations: [1, 2]}]});
    response.end(JSON.stringify({choices: [{message: {content}}]}));
  });
  const browser = await chromium.launch({channel: process.env.CHROME_CHANNEL});
  let server;
  try {
    fixture.listen(0, '127.0.0.1');
    await once(fixture, 'listening');
    const model = 'http://127.0.0.1:' + fixture.address().port;
    server = await notesServer(modelProvider({COOKING_MODEL_URL: model + '/v1/chat/completions', COOKING_MODEL: 'fixture'}));
    server.listen(0, '127.0.0.1');
    await once(server, 'listening');
    const origin = 'http://127.0.0.1:' + server.address().port;
    for (const language of ['zh', 'en']) {
      for (const mobile of [false, true]) {
        const page = await browser.newPage(mobile ? devices['Pixel 5'] : {viewport: {width: 1280, height: 820}});
        page.setDefaultTimeout(6000);
        const errors = [];
        const posts = [];
        page.on('pageerror', error => errors.push(error.message));
        await page.route('**/*', route => {
          const request = route.request();
          if (request.method() === 'POST') posts.push(request.url());
          return new URL(request.url()).origin === origin ? route.continue() : route.abort();
        });
        const chinese = language === 'zh';
        const before = calls.length;
        await page.goto(origin + (chinese ? '/index.zh.html' : '/index.html?lang=en'));
        if (mobile) await page.locator('.topbar [data-search-open]').tap();
        else await page.keyboard.press('Control+k');
        const question = chinese ? 'CLIP 和 SigLIP 的损失函数有什么区别？' : 'What is the difference between CLIP and SigLIP loss?';
        await page.locator('#note-search-query').fill(question);
        await page.locator('#note-search-query').press('Enter');
        const panel = page.locator('.model-request');
        const start = panel.getByRole('button', {name: chinese ? '用模型整理' : 'Synthesize with a model'});
        await start.click();
        assert.ok((await panel.innerText()).includes(model));
        await panel.getByRole('button', {name: chinese ? '取消' : 'Cancel'}).click();
        assert.deepEqual(posts, []);
        assert.equal(calls.length, before);
        await start.click();
        await panel.locator('summary').click();
        const shown = JSON.parse(await panel.locator('pre').innerText());
        assert.ok(await page.locator('#note-search').evaluate(node => node.scrollWidth <= node.clientWidth));
        await panel.getByRole('button', {name: chinese ? '仅发送这一次' : 'Send once'}).click();
        await panel.getByText('Test response', {exact: false}).waitFor();
        assert.deepEqual(posts, [origin + '/_notes/answer']);
        assert.equal(calls.length, before + 1);
        assert.deepEqual(calls[before], shown);
        assert.equal(calls[before].language, language);
        assert.equal(calls[before].question, question);
        const links = [];
        for (const citation of await panel.locator('.model-text .cite').all()) {
          await citation.click();
          const original = page.locator('.paper-bottom a');
          links.push(await original.evaluate(node => node.pathname + node.hash));
          await page.keyboard.press('Escape');
        }
        assert.ok(links.some(url => url.includes('/clip.')) && links.some(url => url.includes('/siglip.')));
        assert.ok(await page.locator('#note-search').evaluate(node => node.scrollWidth <= node.clientWidth));
        assert.deepEqual(errors, []);
        console.log(language, mobile ? 'mobile' : 'desktop', 'cancel: 0, opt-in: 1, citations:', links);
        await page.close();
      }
    }
  } finally {
    server?.close();
    fixture.close();
    await browser.close();
  }
}

main().catch(error => {
  console.error(error);
  process.exitCode = 1;
});
