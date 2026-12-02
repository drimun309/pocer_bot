import { once } from 'node:events';
import { readFile } from 'node:fs/promises';
import { createServer } from 'node:http';
import { ControlError } from './turns.mjs';

const assets = [
  ['/', 'index.html', 'text/html; charset=utf-8'],
  ['/panel.css', 'panel.css', 'text/css; charset=utf-8'],
  ['/panel.js', 'panel.js', 'text/javascript; charset=utf-8'],
];

export function controlSettings(env) {
  const mode = env.BOT_CONTROL_MODE ?? 'automatic';
  if (mode !== 'automatic' && mode !== 'manual') {
    throw new Error('BOT_CONTROL_MODE must be automatic or manual');
  }
  if (!env.BOT_CONTROL_PORT) {
    if (mode === 'manual') throw new Error('Manual mode requires BOT_CONTROL_PORT');
    return { mode };
  }
  const port = Number(env.BOT_CONTROL_PORT);
  if (!/^\d+$/.test(env.BOT_CONTROL_PORT) || !Number.isInteger(port) || port < 1 || port > 65535) {
    throw new Error('BOT_CONTROL_PORT must be between 1 and 65535');
  }
  return { mode, port };
}

async function readCommand(request) {
  if (request.headers['content-type']?.split(';', 1)[0].trim() !== 'application/json') {
    throw new ControlError(415, 'Ожидается JSON.');
  }
  const chunks = [];
  let size = 0;
  for await (const chunk of request.iterator({ destroyOnReturn: false })) {
    size += chunk.length;
    if (size > 1024) throw new ControlError(413, 'Команда слишком большая.');
    chunks.push(chunk);
  }
  let body;
  try {
    body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
  } catch {
    throw new ControlError(400, 'Некорректный JSON.');
  }
  if (!body || typeof body !== 'object' || Array.isArray(body)) {
    throw new ControlError(400, 'Некорректная команда.');
  }
  return body;
}

export async function startControlPanel({ port, getStatus, turns, onError }) {
  const host = '127.0.0.1';
  const origin = `http://${host}:${port}`;
  const allowedHosts = new Set([`${host}:${port}`, `localhost:${port}`]);
  const files = new Map(await Promise.all(assets.map(async ([route, name, type]) => [
    route, { data: await readFile(new URL(name, import.meta.url)), type },
  ])));
  const streams = new Set();
  const stateEvent = () => `data: ${JSON.stringify({ ...getStatus(), ...turns.snapshot(), now: Date.now() })}\n\n`;

  function publish() {
    if (!streams.size) return;
    const event = stateEvent();
    for (const stream of streams) {
      if (stream.writableNeedDrain) stream.end();
      else stream.write(event);
    }
  }

  const server = createServer({ headersTimeout: 10000, requestTimeout: 10000 }, async (request, response) => {
    response.setHeader('Cache-Control', 'no-store');
    response.setHeader('X-Content-Type-Options', 'nosniff');
    response.setHeader('Referrer-Policy', 'no-referrer');
    response.setHeader('Content-Security-Policy', "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'");
    const reply = (status, data) => {
      response.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8' });
      response.end(JSON.stringify(data));
    };

    try {
      if (!allowedHosts.has(request.headers.host)) {
        throw new ControlError(403, 'Откройте панель по её локальному адресу.');
      }
      const file = files.get(request.url);
      if (request.method === 'GET' && file) {
        response.writeHead(200, { 'Content-Type': file.type });
        response.end(file.data);
      } else if (request.method === 'GET' && request.url === '/events') {
        const site = request.headers['sec-fetch-site'];
        if (site && site !== 'same-origin' && site !== 'none') {
          throw new ControlError(403, 'Состояние доступно из локальной панели.');
        }
        response.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8' });
        response.write(stateEvent());
        streams.add(response);
        response.on('close', () => streams.delete(response));
      } else if (request.method === 'POST' && ['/mode', '/action'].includes(request.url)) {
        if (request.headers.origin !== `http://${request.headers.host}`) {
          throw new ControlError(403, 'Команды доступны из локальной панели.');
        }
        const body = await readCommand(request);
        if (request.url === '/mode') turns.setMode(body.mode);
        else turns.playManually(body.turnId, body.action);
        reply(200, { ok: true });
      } else {
        throw new ControlError(404, 'Страница не найдена.');
      }
    } catch (error) {
      if (error instanceof ControlError) {
        reply(error.status, { error: error.message });
      } else {
        reply(500, { error: 'Ошибка управления ботом.' });
        onError(error);
      }
    }
  });
  server.listen(port, host);
  await once(server, 'listening');
  server.on('error', onError);
  return {
    origin,
    publish,
    close() {
      for (const stream of streams) stream.end();
      server.close();
    },
  };
}
