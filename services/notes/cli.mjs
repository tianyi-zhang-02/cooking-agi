import {parseArgs} from 'node:util';
import {fileURLToPath} from 'node:url';
import {readSection, searchNotes} from './library.mjs';
import {askNotes, modelProvider} from './model.mjs';

const usage = [
  'node services/notes/cli.mjs search "GQA" [--lang zh|en] [--limit 5] [--previous "..."] [--json]',
  'node services/notes/cli.mjs read "section-id" [--json]',
  'node services/notes/cli.mjs config',
  'node services/notes/cli.mjs mcp [--model]',
  'node services/notes/cli.mjs serve [--port 8780] [--model]',
  'node services/notes/cli.mjs ask "question" [same options as search]',
  'Only ask and --model use COOKING_MODEL_URL and COOKING_MODEL. See services/notes/README.md.'
].join('\n');

function display(data) {
  if (data.id) return console.log([data.title + ' · ' + data.section, data.url, data.text, data.code].filter(Boolean).join('\n'));
  const results = data.results || data.sources;
  if (results.length === 0) return console.log(data.language === 'zh' ? '没找到相关小节。' : 'No matching sections.');
  for (const line of data.paragraphs || []) console.log(line.text + ' [' + line.citations.join(', ') + ']\n');
  results.forEach((item, index) => {
    console.log('[' + (index + 1) + '] ' + item.title + (item.title !== item.section ? ' · ' + item.section : ''));
    if (!data.paragraphs) console.log(item.excerpt + '\n' + item.id);
    console.log(item.url + '\n');
  });
}

async function main([command, ...args]) {
  if (!command || command === '--help') return console.log(usage);
  const options = {json: {type: 'boolean'}};
  const query = {...options, lang: {type: 'string'}, limit: {type: 'string'}, previous: {type: 'string', multiple: true}};
  const model = {type: 'boolean'};
  const commands = {config: {}, read: options, search: query, ask: query, mcp: {model}, serve: {model, port: {type: 'string'}}};
  if (!Object.hasOwn(commands, command)) throw new Error(usage);
  const {values, positionals} = parseArgs({args, options: commands[command], allowPositionals: true});
  if (positionals.length !== (['read', 'search', 'ask'].includes(command) ? 1 : 0)) throw new Error(usage);
  if (command === 'config') {
    const config = {command: process.execPath, args: [fileURLToPath(import.meta.url), 'mcp']};
    return console.log(JSON.stringify({mcpServers: {'cooking-agi': config}}, null, 2));
  }
  const provider = command === 'ask' || values.model ? modelProvider() : null;
  if (command === 'mcp') {
    const {connect} = await import('./mcp.mjs');
    return connect(provider);
  }
  if (command === 'serve') {
    const {notesServer} = await import('./serve.mjs');
    const port = Number(values.port ?? 8780);
    if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Invalid port');
    const server = await notesServer(provider);
    server.on('error', error => {
      console.error('Cannot start local server:', error.code);
      process.exitCode = 1;
    });
    server.listen(port, '127.0.0.1', () => {
      console.log('http://127.0.0.1:' + port + (provider ? ' · opt-in model: ' + provider.origin : ' · local search only'));
    });
    return;
  }
  const input = {query: positionals[0], history: values.previous, language: values.lang,
    limit: values.limit === undefined ? undefined : Number(values.limit)};
  const data = command === 'read' ? readSection({id: positionals[0]}) :
    command === 'ask' ? await askNotes(input, provider) : searchNotes(input);
  if (values.json) console.log(JSON.stringify(data));
  else display(data);
}

main(process.argv.slice(2)).catch(error => {
  console.error(error.name === 'ZodError' ? usage : error.message);
  process.exitCode = 1;
});
