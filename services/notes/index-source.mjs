import {existsSync, readFileSync} from 'node:fs';
import {mkdir, rename, writeFile} from 'node:fs/promises';
import {join} from 'node:path';
import {fileURLToPath} from 'node:url';
import engine from '../../site/static/search.js';

export const site = fileURLToPath(new URL('../../_site/', import.meta.url));
const cache = fileURLToPath(new URL('./.indexes/', import.meta.url));
const languages = ['zh', 'en'];
const filename = language => 'search-index.' + language + '.json';
const complete = directory => languages.every(lang => existsSync(join(directory, filename(lang))));

export function indexDirectory() {
  if (complete(site)) return site;
  if (complete(cache)) return cache;
  return null;
}

export function readIndex(language) {
  const directory = indexDirectory();
  if (!directory) throw new Error('Run node services/notes/setup.mjs prepare or build the site locally.');
  return JSON.parse(readFileSync(join(directory, filename(language)), 'utf8'));
}

export async function downloadIndexes(destination = cache) {
  const files = await Promise.all(languages.map(async language => {
    const name = filename(language);
    const response = await fetch('https://tianyi-zhang-02.github.io/cooking-agi/' + name, {
      redirect: 'error', signal: AbortSignal.timeout(30000)
    });
    if (!response.ok) throw new Error(name + ': HTTP ' + response.status);
    const contents = await response.text();
    const rows = JSON.parse(contents);
    const notes = engine.prepareIndex(rows);
    if (!notes.length || notes.length !== rows.length || notes.some(note => note.l !== language) ||
        !notes.some(note => note.sections.some(section => section.text))) {
      throw new Error('Invalid public index: ' + name);
    }
    return {name, contents};
  }));
  await mkdir(destination, {recursive: true});
  for (const {name, contents} of files) {
    const target = join(destination, name);
    const part = target + '.' + process.pid + '.tmp';
    await writeFile(part, contents, {flag: 'wx'});
    await rename(part, target);
  }
}
