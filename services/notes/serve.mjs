import {createServer} from 'node:http';
import {readFile, realpath} from 'node:fs/promises';
import {extname, resolve, sep} from 'node:path';
import {site} from './library.mjs';

const types = {
  '.html': 'text/html; charset=utf-8', '.css': 'text/css', '.js': 'text/javascript',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.webp': 'image/webp', '.zip': 'application/zip', '.md': 'text/plain',
  '.txt': 'text/plain', '.py': 'text/plain'
};

async function answer(request, response, provider) {
  if (request.headers.origin !== 'http://' + request.headers.host ||
      request.headers['x-cooking-notes'] !== 'synthesize' ||
      request.headers['content-type'] !== 'application/json') {
    return response.writeHead(403).end();
  }
  const controller = new AbortController();
  response.once('close', () => controller.abort());
  const chunks = [];
  let length = 0;
  for await (const chunk of request) {
    length += chunk.length;
    if (length > 128 * 1024) return response.writeHead(413).end();
    chunks.push(chunk);
  }
  let input;
  try {
    input = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    return response.writeHead(400).end();
  }
  try {
    const result = await provider.generate(input, controller.signal);
    response.writeHead(200, {'Content-Type': 'application/json'}).end(JSON.stringify(result));
  } catch {
    response.writeHead(502).end();
  }
}

export async function notesServer(provider) {
  const root = await realpath(site);
  const server = createServer(async (request, response) => {
    response.setHeader('Cache-Control', 'no-store');
    response.setHeader('X-Content-Type-Options', 'nosniff');
    response.setHeader('X-Frame-Options', 'DENY');
    if (request.headers.host !== '127.0.0.1:' + server.address().port) return response.writeHead(403).end();
    try {
      if (provider && request.url === '/_notes/answer' && request.method === 'POST') {
        return await answer(request, response, provider);
      }
      if (!['GET', 'HEAD'].includes(request.method)) return response.writeHead(405).end();
      const path = decodeURIComponent(request.url.split('?')[0]);
      if (provider && path === '/_notes/provider.js') {
        const script = await readFile(new URL('./provider.js', import.meta.url));
        return response.writeHead(200, {'Content-Type': types['.js']}).end(script);
      }
      const file = await realpath(resolve(root, '.' + path + (path.endsWith('/') ? 'index.html' : '')));
      const extension = extname(file);
      if (!file.startsWith(root + sep) || !types[extension]) return response.writeHead(404).end();
      let body = await readFile(file);
      if (provider && extension === '.html') {
        const tag = '<script defer src="/_notes/provider.js" data-recipient="' + encodeURIComponent(provider.origin) + '"></script>';
        body = body.toString('utf8').replace('</body>', tag + '</body>');
      }
      response.writeHead(200, {'Content-Type': types[extension]}).end(body);
    } catch {
      response.writeHead(404).end();
    }
  });
  return server;
}
