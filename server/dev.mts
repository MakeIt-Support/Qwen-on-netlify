/**
 * Local adapter: serves the built SPA and mounts the exact Netlify function
 * handlers. This is the only way to exercise the functions without
 * `netlify dev`, and it is what the Cloud preview uses.
 *
 *   npm run build && npm run preview
 */
import { createReadStream } from 'node:fs';
import { readFile, stat } from 'node:fs/promises';
import { createServer, type IncomingMessage, type ServerResponse } from 'node:http';
import { extname, join, normalize } from 'node:path';
import { Readable } from 'node:stream';
import status from '../netlify/functions/status.mts';
import diagnostics from '../netlify/functions/diagnostics.mts';
import chat from '../netlify/functions/chat.mts';

const PORT = Number(process.env.PORT ?? 3000);
const HOST = process.env.HOST ?? '0.0.0.0';
const ROOT = new URL('../dist', import.meta.url).pathname;

const routes: Record<string, (request: Request) => Promise<Response>> = {
  '/api/status': status,
  '/api/diagnostics': diagnostics,
  '/api/chat': chat,
};

const MIME: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.woff2': 'font/woff2',
  '.map': 'application/json',
};

async function toRequest(req: IncomingMessage, url: string): Promise<Request> {
  const headers = new Headers();
  for (const [key, value] of Object.entries(req.headers)) {
    if (value === undefined) continue;
    headers.set(key, Array.isArray(value) ? value.join(', ') : value);
  }
  let body: Buffer | undefined;
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    body = Buffer.concat(chunks);
  }
  return new Request(url, {
    method: req.method,
    headers,
    body: body ? new Uint8Array(body) : undefined,
  });
}

async function serveStatic(pathname: string, res: ServerResponse): Promise<boolean> {
  const safe = normalize(pathname).replace(/^(\.\.[/\\])+/, '');
  let file = join(ROOT, safe === '/' ? 'index.html' : safe);
  try {
    const info = await stat(file);
    if (info.isDirectory()) file = join(file, 'index.html');
  } catch {
    file = join(ROOT, 'index.html');
  }
  try {
    const info = await stat(file);
    if (!info.isFile()) return false;
  } catch {
    return false;
  }
  res.writeHead(200, {
    'content-type': MIME[extname(file)] ?? 'application/octet-stream',
    'cache-control': file.endsWith('index.html') ? 'no-cache' : 'public, max-age=31536000, immutable',
  });
  createReadStream(file).pipe(res);
  return true;
}

const server = createServer(async (req, res) => {
  const url = `http://${req.headers.host ?? `localhost:${PORT}`}${req.url ?? '/'}`;
  const { pathname } = new URL(url);

  try {
    const handler = routes[pathname];
    if (handler) {
      const request = await toRequest(req, url);
      const response = await handler(request);
      const headers: Record<string, string> = {};
      response.headers.forEach((value, key) => {
        headers[key] = value;
      });
      res.writeHead(response.status, headers);
      if (response.body) {
        Readable.fromWeb(response.body as never).pipe(res);
      } else {
        res.end(await response.text());
      }
      return;
    }

    if (pathname === '/healthz') {
      res.writeHead(200, { 'content-type': 'text/plain' });
      res.end('ok');
      return;
    }

    if (await serveStatic(pathname, res)) return;
    res.writeHead(404, { 'content-type': 'text/plain' });
    res.end('Not found. Run `npm run build` before `npm run preview`.');
  } catch (error) {
    console.error('[dev-server]', error);
    if (!res.headersSent) {
      res.writeHead(500, { 'content-type': 'application/json' });
    }
    res.end(JSON.stringify({ error: 'DEV_SERVER_ERROR', message: (error as Error).message }));
  }
});

server.listen(PORT, HOST, () => {
  console.log(`[dev-server] http://${HOST}:${PORT} (static root ${ROOT})`);
});
