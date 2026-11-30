import http from 'node:http';
import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
import os from 'node:os';
import { WebSocketServer, WebSocket } from 'ws';
import { Room } from './room.js';
import { Store, problem } from './store.js';
import { createRateLimiter } from './rate-limit.js';
import { connectBot } from '../bots/client.js';

const ROOT = fileURLToPath(new URL('../', import.meta.url));
const cookieToken = req => (req.headers.cookie ?? '').split(';').map(c => c.trim()).find(c => c.startsWith('arena_session='))?.slice(14);
async function body(req) {
  if (!req.headers['content-type']?.startsWith('application/json')) throw problem(415, 'Ожидается application/json.');
  let raw = '';
  for await (const chunk of req) { raw += chunk; if (Buffer.byteLength(raw) > 8192) throw problem(413, 'Слишком большой запрос.'); }
  try { const value = JSON.parse(raw); if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error(); return value; }
  catch { throw problem(400, 'Некорректный JSON.'); }
}

export async function createArena({ port = 3000, host = '127.0.0.1', demo = true, persist = true, gameOptions = {}, database = {}, publicOrigin = process.env.PUBLIC_ORIGIN || null } = {}) {
  if (!['127.0.0.1', 'localhost', '0.0.0.0'].includes(host)) throw new Error('Use loopback or explicit LAN mode (0.0.0.0)');
  if (publicOrigin) { const value = new URL(publicOrigin); if (!['http:', 'https:'].includes(value.protocol) || value.username || value.password || value.pathname !== '/' || value.search || value.hash) throw new Error('PUBLIC_ORIGIN must be an http(s) origin'); publicOrigin = value.origin; }
  const store = await Store.open(database);
  const limiter = createRateLimiter();
  const houseBots = await store.seedHouseBots();
  const rooms = new Map(), clients = new Map(), viewers = new Map(), tableViewers = new Map(), sessionViewers = new Map();
  let catalogTimer;
  const changedTables = new Set();
  let actualPort, closed = false, demoBots = [];
  const allowedOrigins = new Set();
  let mutationQueue = Promise.resolve();
  const exclusive = fn => { const next = mutationQueue.then(fn); mutationQueue = next.catch(() => {}); return next; };
  const assignmentFor = botId => { for (const room of rooms.values()) { const seat = room.players.findIndex(p => p.botId === botId); if (seat >= 0) return { tableId: room.id, seat }; } return null; };
  store.onLeaseLost = () => { for (const room of rooms.values()) void room.pause({ persist: false }).catch(() => {}); for (const ws of wsServer.clients) ws.close(1011, 'Database connection lost'); };
  const wsServer = new WebSocketServer({ noServer: true, maxPayload: 8192, perMessageDeflate: false });
  const sendRaw = (ws, message) => {
    if (ws.readyState !== WebSocket.OPEN) return;
    if (ws.bufferedAmount > 1024 * 1024) { ws.close(1013, 'Slow client'); return; }
    ws.send(message);
  };
  const send = (ws, message) => sendRaw(ws, JSON.stringify(message));
  const viewerIdentity = entry => entry?.expiresAt > Date.now() ? entry.userId : null;
  const historyKey = (room, owner) => JSON.stringify([room.matchId, room.completed, owner]);
  function viewerState(ws) {
    const entry = viewers.get(ws); if (!entry) return;
    const room = rooms.get(entry.tableId), owner = viewerIdentity(entry);
    entry.historyKey = room ? historyKey(room, owner) : null;
    send(ws, { type: 'state', room: room?.view(owner) ?? null });
  }
  function subscribe(ws, tableId) {
    const entry = viewers.get(ws); tableViewers.get(entry.tableId)?.delete(ws); entry.tableId = tableId;
    if (!tableViewers.has(tableId)) tableViewers.set(tableId, new Set()); tableViewers.get(tableId).add(ws);
  }
  function revokeViewer(ws) {
    const entry = viewers.get(ws); if (!entry) return;
    sessionViewers.get(entry.key)?.delete(ws); clearTimeout(entry.expiryTimer);
    if (!sessionViewers.get(entry.key)?.size) sessionViewers.delete(entry.key);
    entry.userId = null; entry.key = null; entry.expiresAt = 0; viewerState(ws);
  }
  store.onSessionRevoked = key => { for (const ws of [...(sessionViewers.get(key) ?? [])]) revokeViewer(ws); sessionViewers.delete(key); };
  const json = (res, status, value) => { res.writeHead(status, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' }); res.end(JSON.stringify(value)); };
  const roomFor = id => { const room = rooms.get(id); if (!room) throw problem(404, 'Стол не найден.', 'table_not_found'); return room; };
  const summaries = () => [...rooms.values()].map(room => { return { ...room.metadata, status: room.status, completed: room.completed, result: room.result, series: room.seriesView(), players: room.players.map(p => ({ ...p })) }; });
  const broadcastTables = () => { clearTimeout(catalogTimer); catalogTimer = null; changedTables.clear(); const encoded = JSON.stringify({ type: 'tables', tables: summaries() }); for (const ws of viewers.keys()) sendRaw(ws, encoded); };
  const scheduleCatalog = tableId => {
    if (!tableId) return;
    changedTables.add(tableId);
    if (!catalogTimer) catalogTimer = setTimeout(() => {
      catalogTimer = null;
      const encoded = JSON.stringify({ type: 'tables.update', tables: summaries().filter(table => changedTables.has(table.id)) });
      changedTables.clear(); for (const ws of viewers.keys()) sendRaw(ws, encoded);
    }, 200);
  };
  const validHost = req => { try { const value = new URL(`http://${req.headers.host}`); return [...allowedOrigins].some(origin => new URL(origin).host === value.host); } catch { return false; } };
  const validOrigin = req => !req.headers.origin || allowedOrigins.has(req.headers.origin);
  const originFor = req => publicOrigin || `http://${req.headers.host}`;
  const networkInfo = req => ({ websocketUrl: originFor(req).replace(/^http/, 'ws') + '/ws/bot', lanUrls: host === '0.0.0.0' && !publicOrigin ? [...allowedOrigins].filter(o => !o.includes('127.0.0.1') && !o.includes('localhost')) : [], lanEnabled: host === '0.0.0.0' });
  const setSessionCookie = (req, res, token, maxAge = 604800) => res.setHeader('Set-Cookie', `arena_session=${token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=${maxAge}${publicOrigin?.startsWith('https:') || req.socket.encrypted ? '; Secure' : ''}`);
  const authenticate = async (req, mutate = false) => {
    const session = await store.session(cookieToken(req));
    if (!session) throw problem(401, 'Войдите в аккаунт.', 'authentication_required');
    if (mutate && req.headers['x-csrf-token'] !== session.csrf) throw problem(403, 'Обновите страницу и повторите действие.', 'csrf');
    return session;
  };
  async function synchronizeSeats(tableId, reset = true) {
    const room = roomFor(tableId);
    const rows = await store.occupants(tableId);
    for (const seat of [0, 1]) {
      const row = rows.find(r => r.seat === seat), ready = row && clients.get(row.id)?.ready;
      Object.assign(room.players[seat], row ? {
        botId: row.id, ownerId: row.owner_id, ownerName: row.owner_name, system: Boolean(row.is_system), occupied: true,
        name: row.name, strategy: row.strategy, samples: houseBots.find(b => b.id === row.id)?.samples ?? (row.strategy === 'monte-carlo' ? 256 : null), connected: Boolean(ready),
      } : { botId: null, ownerId: null, ownerName: null, system: false, occupied: false, name: 'Свободное место', strategy: 'external', samples: null, connected: false });
    }
    if (reset) { await room.reset({ resetSeries: true }); room.log('Состав стола изменён. Счёт пары обнулён; новый матч начнётся со стартовыми стеками.'); }
    room.publish();
  }
  function disconnectBot(botId) {
    const entry = clients.get(botId);
    if (entry) { clients.delete(botId); entry.ready = false; entry.ws.close(1008, 'Token revoked'); }
    const assignment = assignmentFor(botId);
    if (assignment) roomFor(assignment.tableId).setConnection(assignment.seat, false);
  }
  async function botList(userId) { return (await store.bots(userId)).map(bot => ({ ...bot, connected: Boolean(clients.get(bot.id)?.ready) })); }

  async function addRoom(table) {
    const room = new Room({ ...table.settings, ...gameOptions, id: table.id, name: table.name,
      onCheckpoint: snapshot => persist && !store.leaseLost ? store.saveRuntime(table.id, snapshot) : Promise.resolve(),
      onHand: (record, snapshot) => {
        if (store.leaseLost) throw problem(503, 'Database lease lost', 'dependency_unavailable');
        return persist ? store.finishHand(table.id, record, snapshot) : Promise.resolve();
      },
    });
    room.metadata = table;
    rooms.set(table.id, room);
    let catalogStamp;
    room.on('update', state => {
      const stamp = JSON.stringify([room.matchId, room.status, room.completed, room.series.completed, room.players.map(p => [p.botId,p.connected])]);
      if (stamp !== catalogStamp) { catalogStamp = stamp; scheduleCatalog(room.id); }
      const encoded = new Map();
      for (const ws of tableViewers.get(state.id) ?? []) {
        const entry = viewers.get(ws), identity = viewerIdentity(entry), owner = room.players.some(p => !p.system && p.ownerId === identity) ? identity : null;
        const key = historyKey(room, owner), includeHistory = entry.historyKey !== key, group = JSON.stringify([owner, includeHistory]);
        if (!encoded.has(group)) {
          const view = owner ? room.view(owner) : state;
          if (includeHistory) encoded.set(group, JSON.stringify({ type: 'state', room: view }));
          else { const { history, ...current } = view; encoded.set(group, JSON.stringify({ type: 'state', room: current })); }
        }
        entry.historyKey = key; sendRaw(ws, encoded.get(group));
      }
    });
    room.on('request', (seat, message) => {
      const entry = clients.get(room.players[seat].botId);
      if (entry?.ready && !store.leaseLost) send(entry.ws, { ...message, tableId: table.id });
    });
    await synchronizeSeats(table.id, false);
    room.restore(await store.runtime(table.id));
  }
  for (const table of await store.tables()) await addRoom(table);
  const admin = async (req, mutate = false) => { const session = await authenticate(req, mutate); if (session.user.role !== 'admin') throw problem(403, 'Доступ только администратору.', 'admin_required'); return session; };

  const server = http.createServer(async (req, res) => {
    res.setHeader('X-Content-Type-Options', 'nosniff'); res.setHeader('Referrer-Policy', 'no-referrer');
    res.setHeader('Content-Security-Policy', "default-src 'self'; connect-src 'self'; style-src 'self'; script-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'");
    try {
      if (!validHost(req) || !validOrigin(req)) throw problem(403, 'Недопустимый адрес запроса.', 'origin');
      const url = new URL(req.url, `http://127.0.0.1:${actualPort}`), route = url.pathname;
      if (route === '/api/health') { try { await store.health(); return json(res, 200, { ok: true, protocol: 'lab-v1', tables: rooms.size, database: 'postgresql' }); } catch { return json(res, 503, { ok: false }); } }
      if (store.leaseLost) throw problem(503, 'Arena requires restart', 'dependency_unavailable');
      if (route === '/api/me' && req.method === 'GET') {
        const session = await store.session(cookieToken(req));
        return json(res, 200, { user: session?.user ?? null, csrf: session?.csrf ?? null, network: networkInfo(req) });
      }
      if (['/api/auth/register', '/api/auth/login'].includes(route) && req.method === 'POST') {
        if (req.headers['x-arena-client'] !== 'web') throw problem(403, 'Недопустимый запрос.');
        await limiter.limit(req);
        const data = await body(req), user = route.endsWith('register') ? await store.register(data) : await store.login(data);
        await store.logout(cookieToken(req));
        const session = await store.createSession(user.id); setSessionCookie(req, res, session.token);
        return json(res, route.endsWith('register') ? 201 : 200, { user, csrf: session.csrf });
      }
      if (route === '/api/auth/logout' && req.method === 'POST') {
        await authenticate(req, true); await store.logout(cookieToken(req)); setSessionCookie(req, res, '', 0); return json(res, 200, { ok: true });
      }
      if (route === '/api/bots' && req.method === 'GET') return json(res, 200, { bots: await botList((await authenticate(req)).user.id) });
      if (route === '/api/bots' && req.method === 'POST') return json(res, 201, await store.createBot((await authenticate(req, true)).user.id, await body(req)));
      const tokenRoute = route.match(/^\/api\/bots\/([^/]+)\/token$/);
      if (tokenRoute && req.method === 'POST') {
        return await exclusive(async () => { const result = await store.rotateToken((await authenticate(req, true)).user.id, tokenRoute[1]); disconnectBot(tokenRoute[1]); return json(res, 200, result); });
      }
      if (route === '/api/admin/overview' && req.method === 'GET') {
        await admin(req);
        return json(res, 200, { tables: await store.tables(true), bots: (await store.adminBots()).map(bot => ({ ...bot, connected: Boolean(clients.get(bot.id)?.ready) })) });
      }
      if (route === '/api/admin/tables' && req.method === 'POST') {
        const data = await body(req);
        return await exclusive(async () => {
          const session = await admin(req, true), table = await store.createTable(session.user.id, data);
          await addRoom(table); broadcastTables(); return json(res, 201, { table });
        });
      }
      const adminTableRoute = route.match(/^\/api\/admin\/tables\/([^/]+)(?:\/(restore|seats|lineup)(?:\/([01]))?)?$/);
      if (adminTableRoute) {
        const [, tableId, action, seatString] = adminTableRoute;
        const data = ['POST', 'PATCH'].includes(req.method) ? await body(req) : null;
        return await exclusive(async () => {
          const session = await admin(req, true);
          if (!action && req.method === 'PATCH') {
            const room = roomFor(tableId); room.assertSeatsEditable();
            const table = await store.updateContinuous(session.user.id, tableId, data);
            room.continuous = table.settings.continuous; room.metadata = table; room.publish(); broadcastTables();
            return json(res, 200, { table });
          }
          if (!action && req.method === 'DELETE') {
            const room = roomFor(tableId); await room.stop(); await room.close();
            const botIds = await store.deleteTable(session.user.id, tableId);
            room.removeAllListeners(); rooms.delete(tableId);
            for (const botId of botIds) { const entry = clients.get(botId); if (entry?.ready) send(entry.ws, { type: 'seat.released' }); }
            const fallback = rooms.keys().next().value ?? null;
            for (const [ws, entry] of viewers) if (entry.tableId === tableId) { subscribe(ws, fallback); send(ws, { type: 'table.removed', tableId, fallbackTableId: fallback }); viewerState(ws); }
            tableViewers.delete(tableId);
            broadcastTables(); return json(res, 200, { ok: true });
          }
          if (action === 'restore' && req.method === 'POST') {
            const table = await store.restoreTable(session.user.id, tableId); await addRoom(table); broadcastTables(); return json(res, 200, { table });
          }
          if (action === 'lineup' && req.method === 'POST' && seatString === undefined) {
            roomFor(tableId).assertSeatsEditable();
            if (Array.isArray(data.botIds)) for (const botId of data.botIds.filter(Boolean)) { const old = assignmentFor(botId); if (old) roomFor(old.tableId).assertSeatsEditable(); }
            const result = await store.assignLineup(session.user.id, tableId, data.botIds);
            for (const affected of result.tableIds) await synchronizeSeats(affected);
            for (const botId of result.botIds) { const entry = clients.get(botId), assignment = assignmentFor(botId); if (entry?.ready) send(entry.ws, assignment ? { type: 'seat.assigned', ...assignment } : { type: 'seat.released' }); }
            return json(res, 200, { ok: true });
          }
          if (action === 'seats' && req.method === 'POST' && seatString === undefined) {
            roomFor(tableId).assertSeatsEditable();
            const old = await store.assignment(data.botId);
            const assignment = await store.seatSystemBot(session.user.id, tableId, data.botId, data.seat);
            if (!old) await synchronizeSeats(tableId);
            const entry = clients.get(data.botId); if (entry?.ready) send(entry.ws, { type: 'seat.assigned', ...assignment });
            return json(res, 200, { assignment });
          }
          if (action === 'seats' && req.method === 'DELETE' && seatString !== undefined) {
            roomFor(tableId).assertSeatsEditable();
            const botId = await store.adminRelease(session.user.id, tableId, Number(seatString)); await synchronizeSeats(tableId);
            const entry = clients.get(botId); if (entry?.ready) send(entry.ws, { type: 'seat.released' });
            return json(res, 200, { ok: true });
          }
          throw problem(404, 'Маршрут не найден.');
        });
      }
      if (route === '/api/tables' && req.method === 'GET') return json(res, 200, { tables: summaries() });
      const seatRoute = route.match(/^\/api\/tables\/([^/]+)\/seats(?:\/([01]))?$/);
      if (seatRoute && req.method === 'POST' && seatRoute[2] === undefined) {
        const data = await body(req);
        return await exclusive(async () => {
        const session = await authenticate(req, true), old = await store.assignment(data.botId);
        roomFor(seatRoute[1]).assertSeatsEditable();
        const result = await store.reserve(session.user.id, seatRoute[1], data.botId, data.seat);
        if (!old) await synchronizeSeats(seatRoute[1]);
        const entry = clients.get(data.botId); if (entry?.ready) send(entry.ws, { type: 'seat.assigned', ...result });
        return json(res, 200, { ok: true, assignment: result });
        });
      }
      if (seatRoute && req.method === 'DELETE' && seatRoute[2] !== undefined) {
        return await exclusive(async () => {
        const session = await authenticate(req, true);
        roomFor(seatRoute[1]).assertSeatsEditable();
        const botId = await store.release(session.user.id, seatRoute[1], Number(seatRoute[2]));
        await synchronizeSeats(seatRoute[1]);
        const entry = clients.get(botId); if (entry?.ready) send(entry.ws, { type: 'seat.released' });
        return json(res, 200, { ok: true });
        });
      }
      const controlRoute = route.match(/^\/api\/tables\/([^/]+)\/control$/);
      if (controlRoute && req.method === 'POST') {
        const command = await body(req);
        return await exclusive(async () => {
        const session = await authenticate(req, true), room = roomFor(controlRoute[1]);
        if (session.user.role !== 'admin' && !await store.participant(session.user.id, room.id)) throw problem(403, 'Управлять матчем могут участники этого стола.', 'not_participant');
        if (store.leaseLost) throw problem(503, 'Arena requires restart', 'dependency_unavailable');
        if (command.type === 'start') await room.start();
        else if (command.type === 'pause') await room.pause();
        else if (command.type === 'stop') await room.stop();
        else if (command.type === 'reset') await room.reset();
        else throw problem(400, 'Неизвестная команда.');
        return json(res, 200, { ok: true });
        });
      }
      if (route === '/api/state' && req.method === 'GET') return json(res, 200, roomFor(url.searchParams.get('table') || rooms.keys().next().value).view((await store.session(cookieToken(req)))?.user.id));
      if (route === '/api/benchmark' && req.method === 'GET') {
        try { return json(res, 200, JSON.parse(await readFile(path.join(ROOT, 'reports/bot-comparison.json'), 'utf8'))); }
        catch (error) { if (error.code === 'ENOENT') return json(res, 200, { available: false }); throw error; }
      }
      if (!['GET', 'HEAD'].includes(req.method)) throw problem(404, 'Маршрут не найден.');
      const assets = {
        '/': ['public/index.html', 'text/html; charset=utf-8'], '/app.js': ['public/app.js', 'text/javascript; charset=utf-8'], '/admin.js': ['public/admin.js', 'text/javascript; charset=utf-8'], '/styles.css': ['public/styles.css', 'text/css; charset=utf-8'], '/favicon.svg': ['public/favicon.svg', 'image/svg+xml'],
        '/downloads/bot-contract.json': ['contracts/bot-contract.json', 'application/schema+json', 'bot-contract.json'],
        '/downloads/bot-contract.md': ['docs/BOT_CONTRACT_RU.md', 'text/markdown; charset=utf-8', 'bot-contract.md'],
        '/downloads/bot-starter.zip': ['public/downloads/bot-starter.zip', 'application/zip', 'pokerroom-bot-starter.zip'],
      };
      const asset = assets[route]; if (!asset) throw problem(404, 'Не найдено.');
      const bytes = await readFile(path.join(ROOT, asset[0]));
      const headers = { 'Content-Type': asset[1], 'Cache-Control': 'no-store' };
      if (asset[2]) headers['Content-Disposition'] = `attachment; filename="${asset[2]}"`;
      res.writeHead(200, headers); res.end(req.method === 'HEAD' ? undefined : bytes);
    } catch (error) {
      if (!res.headersSent) json(res, error.status ?? 500, { error: error.status ? error.message : 'Не удалось выполнить запрос.', code: error.code ?? 'invalid_request' }); else res.end();
    }
  });

  function track(ws) { ws.alive = true; ws.on('pong', () => { ws.alive = true; }); ws.on('error', () => {}); }
  server.on('upgrade', (req, socket, head) => {
    if (closed || store.leaseLost) { socket.destroy(); return; }
    if (!validHost(req) || !validOrigin(req)) { socket.destroy(); return; }
    const url = new URL(req.url, `http://127.0.0.1:${actualPort}`);
    if (url.pathname === '/ws/viewer') {
      socket.setTimeout(10000, () => socket.destroy());
      void (async () => {
      const session = await store.session(cookieToken(req));
      if (socket.destroyed || closed || store.leaseLost) { socket.destroy(); return; }
      socket.setTimeout(0);
      const tableId = rooms.has(url.searchParams.get('table')) ? url.searchParams.get('table') : rooms.keys().next().value ?? null;
      wsServer.handleUpgrade(req, socket, head, ws => {
        track(ws); const entry = { tableId: null, userId: null, key: session?.key, expiresAt: session?.expiresAt };
        viewers.set(ws, entry); subscribe(ws, tableId);
        if (session) {
          if (!sessionViewers.has(session.key)) sessionViewers.set(session.key, new Set()); sessionViewers.get(session.key).add(ws);
          entry.expiryTimer = setTimeout(() => revokeViewer(ws), Math.max(1, session.expiresAt - Date.now()));
        }
        send(ws, { type: 'tables', tables: summaries() }); viewerState(ws);
        if (session) void store.session(cookieToken(req)).then(current => { if (!current || current.key !== entry.key) revokeViewer(ws); else if (viewers.has(ws)) { entry.userId = current.user.id; viewerState(ws); } }).catch(() => revokeViewer(ws));
        let subscriptions = 0, windowStart = Date.now();
        ws.on('message', raw => { try {
          if (Date.now() - windowStart > 1000) { subscriptions = 0; windowStart = Date.now(); }
          if (++subscriptions > 10) { ws.close(1008, 'Rate limit'); return; }
          const message = JSON.parse(raw.toString()); if (message.type === 'subscribe' && rooms.has(message.tableId)) { subscribe(ws, message.tableId); viewerState(ws); }
        } catch {} });
        ws.on('close', () => { clearTimeout(entry.expiryTimer); sessionViewers.get(entry.key)?.delete(ws); if (!sessionViewers.get(entry.key)?.size) sessionViewers.delete(entry.key); tableViewers.get(entry.tableId)?.delete(ws); viewers.delete(ws); });
      });
      })().catch(() => socket.destroy());
    } else if (url.pathname === '/ws/bot') {
      socket.setTimeout(10000, () => socket.destroy());
      exclusive(async () => {
        const token = (req.headers.authorization ?? '').replace(/^Bearer /, ''), bot = await store.botByToken(token);
        if (socket.destroyed || closed || store.leaseLost) { socket.destroy(); return; }
        if (!bot || clients.has(bot.id)) { socket.end('HTTP/1.1 401 Unauthorized\r\nConnection: close\r\n\r\n'); return; }
        socket.setTimeout(0);
        wsServer.handleUpgrade(req, socket, head, ws => attachBot(ws, bot));
      }).catch(() => socket.destroy());
    } else socket.destroy();
  });
  function attachBot(ws, bot) {
    track(ws);
    const entry = { ws, ready: false }; clients.set(bot.id, entry);
    let count = 0, windowStart = Date.now();
    const timeout = setTimeout(() => { if (!entry.ready) ws.close(1008, 'Handshake timeout'); }, 5000);
    ws.on('message', raw => {
      if (store.leaseLost || clients.get(bot.id) !== entry) return;
      try {
        if (Date.now() - windowStart > 1000) { count = 0; windowStart = Date.now(); }
        if (++count > 500) { ws.close(1008, 'Rate limit'); return; }
        const message = JSON.parse(raw.toString());
        if (message.type === 'hello' && !entry.ready) {
          if (message.protocol && message.protocol !== 'lab-v1') { ws.close(1008, 'Unsupported protocol'); return; }
          entry.ready = true; clearTimeout(timeout);
          const assignment = assignmentFor(bot.id);
          send(ws, { type: 'session.accepted', protocol: 'lab-v1', botId: bot.id, tableId: assignment?.tableId ?? null, seat: assignment?.seat ?? null });
          if (assignment) roomFor(assignment.tableId).setConnection(assignment.seat, true, bot.name, bot.strategy, houseBots.find(b => b.id === bot.id)?.samples ?? (bot.strategy === 'monte-carlo' ? 256 : null));
        } else if (entry.ready && message.type === 'action.submit') {
          const assignment = assignmentFor(bot.id);
          if (!assignment) send(ws, { type: 'action.rejected', requestId: message.requestId, reason: 'bot_not_seated' });
          else send(ws, roomFor(assignment.tableId).submit(assignment.seat, message));
        } else send(ws, { type: 'error', reason: 'unsupported_message' });
      } catch { send(ws, { type: 'error', reason: 'invalid_message' }); }
    });
    ws.on('close', () => {
      clearTimeout(timeout);
      if (store.leaseLost || clients.get(bot.id) !== entry) return;
      clients.delete(bot.id);
      const assignment = assignmentFor(bot.id);
      if (assignment) roomFor(assignment.tableId).setConnection(assignment.seat, false);
    });
  }
  server.requestTimeout = 15000; server.headersTimeout = 10000;
  const heartbeat = setInterval(() => { for (const ws of wsServer.clients) { if (!ws.alive) ws.terminate(); else { ws.alive = false; ws.ping(); } } }, 15000);
  heartbeat.unref();
  try { await new Promise((resolve, reject) => { server.once('error', reject); server.listen(port, host, resolve); }); }
  catch (error) { clearInterval(heartbeat); await Promise.all([...rooms.values()].map(room => room.close())); await store.close(); throw error; }
  actualPort = server.address().port;
  for (const name of ['127.0.0.1', 'localhost']) allowedOrigins.add(`http://${name}:${actualPort}`);
  if (host === '0.0.0.0') for (const addresses of Object.values(os.networkInterfaces())) for (const address of addresses ?? []) if (address.family === 'IPv4' && !address.internal) allowedOrigins.add(`http://${address.address}:${actualPort}`);
  if (publicOrigin) allowedOrigins.add(publicOrigin);
  if (demo) demoBots = houseBots.map(bot => connectBot({ url: `ws://127.0.0.1:${actualPort}/ws/bot`, token: bot.token, name: bot.name, strategy: bot.strategy, samples: bot.samples ?? 256 }));
  return { server, store, rooms, port: actualPort, lanUrls: [...allowedOrigins].filter(o => !o.includes('localhost') && !o.includes('127.0.0.1')),
    async close() {
      if (closed) return; closed = true;
      await Promise.all([...rooms.values()].map(room => room.close())); clearInterval(heartbeat); clearTimeout(catalogTimer);
      for (const bot of demoBots) bot.close(); for (const ws of wsServer.clients) ws.terminate();
      await new Promise(resolve => wsServer.close(resolve)); await new Promise(resolve => server.close(resolve)); await mutationQueue; await store.close();
    },
  };
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const app = await createArena({ port: Number(process.env.PORT || 3000), host: process.argv.includes('--lan') ? '0.0.0.0' : process.env.HOST || '127.0.0.1', demo: process.env.DEMO_BOTS !== '0' });
  console.log(`Pokerroom · http://127.0.0.1:${app.port}`);
  for (const url of app.lanUrls) console.log(`Network · ${url}`);
  console.log('Managed tables · accounts · personal bot tokens · test chips only');
  for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, async () => { await app.close(); process.exit(0); });
}
