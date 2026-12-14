import {spawnSync} from 'node:child_process';
import {existsSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {downloadIndexes, indexDirectory, site} from './index-source.mjs';

const directory = fileURLToPath(new URL('./', import.meta.url));
const cli = fileURLToPath(new URL('cli.mjs', import.meta.url));
const usage = 'node services/notes/setup.mjs claude|codex|prepare [--refresh]';
const name = 'cooking-agi';

function run(command, args, options = {}) {
  const result = spawnSync(command, args, {encoding: 'utf8', stdio: 'inherit', ...options});
  if (result.error?.code === 'ENOENT') throw new Error('Not found on PATH: ' + command);
  if (result.error) throw result.error;
  if (result.status !== 0 && !options.stdio) throw new Error(command + ' failed.');
  return result;
}

async function main([client, flag, ...extra]) {
  if (!client || client === '--help') return console.log(usage);
  if (!['prepare', 'claude', 'codex'].includes(client) || (flag && flag !== '--refresh') || extra.length) {
    throw new Error(usage);
  }
  if (Number(process.versions.node.split('.')[0]) < 22) throw new Error('Use Node.js 22 or newer.');
  if (client !== 'prepare') run(client, ['--version']);
  if (indexDirectory() === site) {
    console.log('Using _site. To refresh local notes, rerun python3 site/build.py.');
  } else if (flag || !indexDirectory()) {
    console.log('Downloading the two public Cooking AGI search indexes…');
    await downloadIndexes();
  }
  if (!['zod', '@modelcontextprotocol/server'].every(pkg => existsSync(directory + 'node_modules/' + pkg + '/package.json'))) {
    run('npm', ['ci', '--ignore-scripts', '--no-audit', '--no-fund'], {cwd: directory});
  }
  const {searchNotes, readSection} = await import('./library.mjs');
  for (const language of ['en', 'zh']) {
    const [hit] = searchNotes({query: 'GQA', language, limit: 1}).results;
    if (!hit || !readSection({id: hit.id}).text) throw new Error('Index check failed: ' + language);
  }
  console.log('English and Chinese search ready.');
  if (client === 'prepare') return;
  const existing = run(client, ['mcp', 'get', name], {stdio: 'pipe'});
  if (existing.status === 0) {
    console.log('Already registered. Nothing overwritten. Check with: ' + client + ' mcp get ' + name);
    return;
  }
  if (!/no mcp server named/i.test(existing.stderr + existing.stdout)) {
    throw new Error('Could not check existing settings. Run ' + client + ' mcp get ' + name);
  }
  const scope = client === 'claude' ? ['--transport', 'stdio', '--scope', 'user'] : [];
  run(client, ['mcp', 'add', ...scope, name, '--', process.execPath, cli, 'mcp']);
  console.log('Open a new session and ask: Using Cooking AGI, compare GQA and MHA and cite the sections.');
}

main(process.argv.slice(2)).catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
