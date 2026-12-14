import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {once} from 'node:events';
import {mkdtempSync, readFileSync, rmSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {createServer} from 'node:http';
import {test} from 'node:test';
import {fileURLToPath} from 'node:url';
import {Client} from '@modelcontextprotocol/client';
import {StdioClientTransport} from '@modelcontextprotocol/client/stdio';
import {searchNotes, readSection, site} from '../library.mjs';
import {askNotes, modelProvider} from '../model.mjs';
import {notesServer} from '../serve.mjs';
import {downloadIndexes} from '../index-source.mjs';

const cliPath = fileURLToPath(new URL('../cli.mjs', import.meta.url));
const config = JSON.parse(execFileSync(process.execPath, [cliPath, 'config'])).mcpServers['cooking-agi'];

async function listen(context, server) {
  server.listen(0, '127.0.0.1');
  await once(server, 'listening');
  context.after(() => server.close());
  return 'http://127.0.0.1:' + server.address().port;
}

async function clientFor(context, env = {}, options = []) {
  const client = new Client({name: 'test', version: '1'});
  const transport = new StdioClientTransport({command: config.command, args: [...config.args, ...options], env, cwd: site});
  await client.connect(transport);
  context.after(() => client.close());
  return client;
}

test('setup fetches just public indexes and validates both languages before updating either', async context => {
  const directory = mkdtempSync(join(tmpdir(), 'cooking-index-'));
  context.after(() => rmSync(directory, {recursive: true, force: true}));
  const calls = [];
  const index = lang => JSON.stringify([{l: lang, u: 'intro.html', t: 'A', s: 'B', h: [['intro', 'Heading', 'Text', '']]}]);
  let bad = false;
  context.mock.method(globalThis, 'fetch', async url => {
    calls.push(url);
    if (bad) return new Response(url.includes('.zh.') ? index('zh').replace('Text', 'New') : index('zh'));
    return new Response(index(url.includes('.zh.') ? 'zh' : 'en'));
  });
  await downloadIndexes(directory);
  assert.deepEqual(calls, ['zh', 'en'].map(lang =>
    'https://tianyi-zhang-02.github.io/cooking-agi/search-index.' + lang + '.json'));
  bad = true;
  await assert.rejects(downloadIndexes(directory), /Invalid public index/);
  for (const lang of ['zh', 'en']) {
    assert.equal(readFileSync(join(directory, 'search-index.' + lang + '.json'), 'utf8'), index(lang));
  }
});

test('CLI and MCP use the same index and only expose local tools by default', async context => {
  const client = await clientFor(context, {COOKING_MODEL_URL: 'invalid', COOKING_MODEL: 'unused'});
  assert.deepEqual((await client.listTools()).tools.map(tool => tool.name), ['search_notes', 'read_section']);
  const cli = JSON.parse(execFileSync(config.command, [config.args[0], 'search', 'GQA', '--lang', 'zh', '--json']));
  const response = await client.callTool({name: 'search_notes', arguments: {query: 'GQA', language: 'zh'}});
  assert.deepEqual(JSON.parse(response.content[0].text), cli);
  assert.ok(new Set(cli.results.map(item => item.title)).size > 1);
  const id = cli.results[0].id;
  const read = await client.callTool({name: 'read_section', arguments: {id}});
  assert.match(JSON.parse(read.content[0].text).text, /GQA/);
  const bad = await client.callTool({name: 'read_section', arguments: {id: '../../README.md'}});
  assert.equal(bad.isError, true);
});

test('a self-hosted site base changes links, not the ids or local source text', () => {
  const item = searchNotes({query: 'GQA'}).results[0];
  const local = JSON.parse(execFileSync(config.command, [config.args[0], 'read', item.id, '--json'], {
    env: {COOKING_NOTES_BASE_URL: 'http://127.0.0.1:8780/notes'}
  }));
  assert.equal(local.url, 'http://127.0.0.1:8780/notes/' + item.id);
  assert.equal(local.text, readSection({id: item.id}).text);
});

test('a follow-up can reuse the exact worked example instead of switching to another model', () => {
  for (const [first, follow] of [
    ['GQA 和 MHA 差在哪？', '沿用这个例子，能算一下省多少显存吗？'],
    ['GQA vs MHA?', 'Using that same example, how much memory does it save?']
  ]) {
    const {results} = searchNotes({query: follow, history: [first]});
    assert.match(results[0].id, /multi-head-attention.*#compare-heads/);
    assert.match(results[0].excerpt, /1,024.*256/s);
    const section = readSection({id: results[0].id});
    for (const line of results[0].excerpt.split('\n')) assert.ok(section.text.includes(line));
  }
});

test('former and latter retain the order of the original comparison', () => {
  const history = ['What is the difference between BERT and GPT?'];
  const query = 'Why can’t the latter see the right side?';
  assert.match(searchNotes({query, history}).results[0].excerpt, /GPT.*causal/i);
  assert.match(searchNotes({query: 'And the former?', history: [...history, query]}).results[0].excerpt, /BERT/i);
});

test('a follow-up asks for an example about the same topic; a new question switches topics', () => {
  const history = ['GQA vs MHA?', 'How much KV cache can I save?'];
  const example = searchNotes({query: 'Can you give an example?', history});
  assert.match(example.results[0].excerpt, /4 GiB.*1 GiB/);
  assert.ok(example.results.every(item => /llama|attention|kv-cache/.test(item.id)));
  const separate = searchNotes({query: 'How does RoPE encode relative position?', history});
  assert.match(separate.results[0].excerpt, /RoPE/);
  const chinese = searchNotes({query: '那显存能省多少？', history: ['GQA 和 MHA 有什么区别？']});
  assert.equal(chinese.language, 'zh');
  assert.match(chinese.results[0].excerpt, /GiB/);
});

test('every result, adjacent section and related note opens at an indexed anchor', () => {
  for (const query of ['GQA', 'KV cache', '如何比较 PPO、GRPO 和 DPO？', 'BM25 vs vector search?', '融合排序']) {
    const {results} = searchNotes({query});
    assert.ok(results.length, query);
    if (query === '融合排序') assert.match(results[0].excerpt, /RRF/);
    for (const item of results) {
      const source = readSection({id: item.id});
      for (const entry of [source, source.previous, source.next, ...source.related].filter(Boolean)) {
        const [file, anchor] = entry.id.split('#');
        const note = readSection({id: entry.id});
        assert.ok(note.text || note.code);
        assert.ok(note.url.endsWith('/' + entry.id));
        assert.ok(readFileSync(site + file, 'utf8').includes('id="' + anchor + '"'));
      }
    }
  }
});

test('the explicit model tool sends only the evidence payload and returns locally resolved citations', async context => {
  const requests = [];
  const origin = await listen(context, createServer(async (request, response) => {
    let body = '';
    for await (const chunk of request) body += chunk;
    requests.push({body: JSON.parse(body), auth: request.headers.authorization});
    const content = JSON.stringify({paragraphs: [{text: 'Fixture answer', citations: [1]}]});
    response.end(JSON.stringify({choices: [{message: {content}}]}));
  }));
  const env = {COOKING_MODEL_URL: origin + '/v1/chat/completions', COOKING_MODEL: 'fixture', COOKING_MODEL_KEY: 'test-only'};
  const client = await clientFor(context, env, ['--model']);
  const input = {query: '那显存能省多少？', history: ['GQA 和 MHA 有什么区别？']};
  await client.callTool({name: 'search_notes', arguments: input});
  await askNotes({query: 'unmatchedterm123456789'}, modelProvider(env));
  assert.equal(requests.length, 0);
  const response = await client.callTool({name: 'ask_notes', arguments: input});
  assert.ok(!response.isError, response.content[0].text);
  const result = JSON.parse(response.content[0].text);
  assert.deepEqual(result.paragraphs[0].citations, [1]);
  assert.equal(result.sources[0].url, searchNotes(input).results[0].url);
  assert.equal(requests.length, 1);
  assert.equal(requests[0].auth, 'Bearer test-only');
  const payload = JSON.parse(requests[0].body.messages[1].content);
  assert.deepEqual(Object.keys(payload).sort(), ['history', 'language', 'question', 'sources']);
  assert.deepEqual(payload.history, input.history);
  assert.equal(payload.sources[0].text, result.sources[0].excerpt);
});

test('invalid destinations and bad citation IDs fail closed', async context => {
  for (const url of ['', 'http://example.org', 'https://user:secret@example.org', 'https://example.org/?key=foo']) {
    assert.throws(() => modelProvider({COOKING_MODEL_URL: url, COOKING_MODEL: 'fixture'}));
  }
  const origin = await listen(context, createServer((request, response) => {
    const content = JSON.stringify({paragraphs: [{text: 'Not supported', citations: [999]}]});
    response.end(JSON.stringify({choices: [{message: {content}}]}));
  }));
  const provider = modelProvider({COOKING_MODEL_URL: origin, COOKING_MODEL: 'fixture'});
  await assert.rejects(askNotes({query: 'GQA'}, provider), /invalid citations/);
  await assert.rejects(provider.generate({url: origin}), /Invalid question/);
});

test('only opt-in pages get the bridge; reject foreign origins and malformed requests', async context => {
  const local = await listen(context, await notesServer(null));
  assert.doesNotMatch(await (await fetch(local)).text(), /_notes\/provider.js/);
  assert.equal((await fetch(local + '/_notes/answer', {method: 'POST'})).status, 405);
  const calls = [];
  const origin = await listen(context, await notesServer({
    origin: 'http://127.0.0.1:1234',
    async generate(input) {
      calls.push(input);
      return {paragraphs: [{text: 'Fixture', citations: [1]}]};
    }
  }));
  assert.match(await (await fetch(origin + '/index.zh.html')).text(), /_notes\/provider.js/);
  assert.equal((await fetch(origin + '/..%2fservices%2fnotes%2fprovider.js')).status, 404);
  const headers = {'content-type': 'application/json', 'X-Cooking-Notes': 'synthesize', origin};
  const send = (headers, body) => fetch(origin + '/_notes/answer', {method: 'POST', headers, body});
  assert.equal((await send({...headers, origin: 'https://example.org'}, '{}')).status, 403);
  assert.equal((await send({origin}, '{}')).status, 403);
  assert.equal((await send(headers, '{')).status, 400);
  assert.equal((await send(headers, 'x'.repeat(140000))).status, 413);
  assert.equal(calls.length, 0);
  assert.equal((await send(headers, '{"question":"test"}')).status, 200);
  assert.deepEqual(calls, [{question: 'test'}]);
});
