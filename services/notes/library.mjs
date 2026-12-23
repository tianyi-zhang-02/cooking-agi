import {readIndex} from './index-source.mjs';
import {z} from 'zod';
import engine from '../../site/static/search.js';
import guide from '../../site/static/search-weave.js';

export {site} from './index-source.mjs';
const published = URL.parse(process.env.COOKING_NOTES_BASE_URL || 'https://tianyi-zhang-02.github.io/cooking-agi/');
if (!published || !['http:', 'https:'].includes(published.protocol) || published.username || published.password ||
    published.search || published.hash) {
  throw new Error('COOKING_NOTES_BASE_URL must be an HTTP(S) site root, without credentials, query or fragment.');
}
if (!published.pathname.endsWith('/')) published.pathname += '/';
const question = z.string().trim().min(1).max(1000);
export const searchInput = z.strictObject({
  query: question,
  language: z.enum(['auto', 'en', 'zh']).optional().describe('Index to search. Auto detects Chinese or English.'),
  limit: z.number().int().min(1).max(8).optional(),
  history: z.array(question).max(3).optional().describe('Optional previous questions, oldest first. Omit for a new topic.')
});
export const readInput = z.strictObject({
  id: z.string().max(500).describe('Exact id returned by search_notes or read_section, not a URL or filesystem path.')
});

function reference(note, anchor = '') {
  const id = note.u + '#' + (anchor || 'content');
  const heading = note.sections.find(section => section.anchor === anchor)?.heading;
  return {id, url: new URL(id, published).href, title: note.t, section: heading || note.t};
}

function loadIndex(language) {
  const rows = readIndex(language);
  const notes = engine.prepareIndex(rows).filter(note => note.l === language);
  const byPath = new Map(notes.map(note => [note.u, note]));
  const sections = new Map();
  for (const row of rows) {
    const note = byPath.get(row.u);
    if (!note) continue;
    for (const [anchor, heading, text, code] of row.h) {
      const ref = reference(note, anchor);
      sections.set(ref.id, {ref, note, text, code});
    }
    for (const part of note.connections) {
      const ref = reference(note, part.anchor);
      if (!sections.has(ref.id) && part.anchorText) {
        sections.set(ref.id, {ref: {...ref, section: part.label}, note, text: part.anchorText});
      }
    }
  }
  return {notes, byPath, sections};
}

const indexes = new Map();
function indexFor(language) {
  if (!indexes.has(language)) indexes.set(language, loadIndex(language));
  return indexes.get(language);
}

function segmentedHits(notes, query) {
  if (!/^\p{Script=Han}{4,16}$/u.test(query)) return [];
  const words = [...new Intl.Segmenter('zh', {granularity: 'word'}).segment(query)].map(item => item.segment);
  if (words.length < 2 || words.some(word => word.length < 2)) return [];
  return engine.rankNotes(notes, words.join(' '), 'zh', false)
    .filter(hit => words.every(word => (hit.heading + hit.preview).includes(word)));
}

export function readSection(input) {
  const asked = readInput.parse(input).id;
  // X.html is English and X.zh.html Chinese; an X.en.html id from before English took the plain address still reads
  const id = asked.replace(/^([^#]*)\.en\.html(?=#|$)/, '$1.html');
  const {sections, byPath} = indexFor(id.split('#')[0].endsWith('.zh.html') ? 'zh' : 'en');
  const source = sections.get(id);
  if (!source) throw new Error('Unknown section. Use an exact id from search_notes.');
  const {ref, note, text, code} = source;
  const outline = note.sections.map(section => reference(note, section.anchor)).filter(item => {
    const entry = sections.get(item.id);
    return entry?.text || entry?.code;
  });
  const position = outline.findIndex(item => item.id === id);
  const related = note.links.map(path => byPath.get(path)).filter(Boolean).flatMap(target => {
    const first = target.sections.find(section => section.text);
    return first ? [reference(target, first.anchor)] : [];
  });
  return {...ref, text, code: code || undefined,
    previous: position > 0 ? outline[position - 1] : undefined,
    next: position >= 0 ? outline[position + 1] : undefined,
    related: related.slice(0, 4)};
}

export function searchNotes(input) {
  const {query, history = [], limit = 5, language = 'auto'} = searchInput.parse(input);
  const lang = language === 'auto' ? (/\p{Script=Han}/u.test(query) ? 'zh' : 'en') : language;
  const {notes, sections, byPath} = indexFor(lang);
  let answer;
  let found;
  for (const turn of [...history, query]) {
    const focus = guide.focusQuestion(turn, {answer});
    if (focus.invalid) {
      found = {hits: []};
      answer = null;
      continue;
    }
    found = engine.searchNotes(notes, focus.query, lang, false);
    answer = guide.resolve(engine, {items: notes, query: focus.query, language: lang,
      both: false, found, context: focus.step?.context || answer});
  }
  const matches = new Map();
  function include(note, anchor, excerpt) {
    const id = reference(note, anchor).id;
    const entry = sections.get(id);
    if (!entry || (!entry.text && !entry.code) || !excerpt) return;
    const existing = matches.get(id);
    if (existing && !existing.excerpt.includes(excerpt)) {
      existing.excerpt = (existing.excerpt + '\n' + excerpt).slice(0, 1100);
    } else if (!existing && matches.size < limit) {
      matches.set(id, {...entry.ref, excerpt: excerpt.slice(0, 1100)});
    }
  }
  for (const part of answer?.parts || []) {
    for (const excerpt of part.passages || [part.text]) include(part.note, part.anchor, excerpt);
  }
  if (history.length && matches.size) return {language: lang, results: [...matches.values()]};
  const hits = lang === 'zh' && !matches.size && !found.hits.length ? segmentedHits(notes, query) : found.hits;
  for (const hit of hits) {
    if (matches.size >= limit) break;
    const note = byPath.get(hit.u);
    const section = note.sections.find(item => hit.preview && item.text === hit.preview)
      || note.sections.find(item => item.anchor === hit.anchor && (item.text || item.body))
      || note.sections.find(item => item.text || item.body);
    if (!section || matches.has(reference(note, section.anchor).id)) continue;
    const entry = sections.get(reference(note, section.anchor).id);
    include(note, section.anchor, entry.text || entry.code);
  }
  return {language: lang, results: [...matches.values()]};
}
