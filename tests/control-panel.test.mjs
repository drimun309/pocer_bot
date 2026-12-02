import assert from 'node:assert/strict';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { mkdir, mkdtemp, rm } from 'node:fs/promises';
import { WebSocketServer } from 'ws';
import { test } from 'node:test';
import { Hand } from '../.reference/room/src/poker.js';
import { legalAction } from '../live-policy.mjs';
import { createTurnController } from '../control-panel/turns.mjs';

const root = new URL('../', import.meta.url);

test('switching to manual while the strategy is thinking leaves the turn to the operator', async () => {
  const state = new Hand().observation(0);
  const connection = {};
  const actions = [];
  let resolveDecision;
  const decision = new Promise(resolve => { resolveDecision = resolve; });
  const turns = createTurnController({
    initialMode: 'automatic',
    canAct: () => true,
    legalAction,
    decide: () => decision,
    send: (_message, _connection, result) => actions.push(result),
    changed() {},
    reportError: assert.fail,
  });
  const message = { requestId: 'turn', expiresAt: Date.now() + 10000, state };
  turns.request(message, connection);
  await Promise.resolve();
  turns.setMode('manual');
  resolveDecision({ action: { kind: 'fold' }, mode: 'strategy' });
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(actions, []);
  turns.playManually(turns.snapshot().turn.id, { kind: 'call' });
  turns.setMode('automatic');
  await new Promise(resolve => setImmediate(resolve));
  assert.deepEqual(actions, [{ action: { kind: 'call' }, mode: 'manual' }]);
  turns.clear();
});

test('the panel submits a legal manual move, rejects expired moves and switches back to strategy', { timeout: 15000 }, async t => {
  const portReservation = createServer().listen(0, '127.0.0.1');
  await once(portReservation, 'listening');
  const port = portReservation.address().port;
  await new Promise(resolve => portReservation.close(resolve));
  const origin = `http://127.0.0.1:${port}`;
  const room = new WebSocketServer({ host: '127.0.0.1', port: 0 });
  await once(room, 'listening');
  await mkdir(new URL('.runtime/', root), { recursive: true });
  const runtime = await mkdtemp(new URL('.runtime/control-test-', root));
  const bot = spawn(process.execPath, ['live-bot.mjs'], {
    cwd: root,
    env: {
      ...process.env,
      BOT_URL: `ws://127.0.0.1:${room.address().port}/ws/bot`,
      BOT_TOKEN: 'bot_offline_control_test',
      BOT_POLICY: 'v5',
      BOT_CONTROL_PORT: String(port),
      BOT_CONTROL_MODE: 'manual',
      BOT_RECORD_TRAINING: '0',
      BOT_RUNTIME_NAME: runtime.split(/[\\/]/).at(-1),
    },
    stdio: ['ignore', 'ignore', 'pipe'],
  });
  let stderr = '';
  bot.stderr.on('data', data => { stderr += data; });
  const disconnect = new AbortController();
  t.after(async () => {
    disconnect.abort();
    if (bot.exitCode === null && bot.signalCode === null) {
      bot.kill();
      await once(bot, 'exit');
    }
    for (const socket of room.clients) socket.terminate();
    await new Promise(resolve => room.close(resolve));
    await rm(runtime, { recursive: true, force: true });
  });

  const connected = await Promise.race([
    once(room, 'connection'),
    once(bot, 'exit').then(() => assert.fail(stderr)),
  ]);
  const [socket] = connected;
  const inbox = [];
  socket.on('message', data => {
    const message = JSON.parse(data);
    if (message.type === 'hello') {
      socket.send(JSON.stringify({ type: 'session.accepted', protocol: 'lab-v1', botId: 'control-test', tableId: 'table', seat: 0 }));
    } else if (message.type === 'action.submit') {
      inbox.push(message);
      socket.send(JSON.stringify({ type: 'action.received', requestId: message.requestId }));
    }
  });

  const page = await fetch(origin);
  assert.equal(page.status, 200);
  assert.match(await page.text(), /Ручной/);
  const stream = await fetch(`${origin}/events`, { signal: disconnect.signal });
  assert.equal(stream.status, 200);
  const reader = stream.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  async function until(predicate) {
    for (;;) {
      const end = buffer.indexOf('\n\n');
      if (end === -1) {
        const { done, value } = await reader.read();
        assert.ok(!done, 'The control panel closed its event stream');
        buffer += value;
      } else {
        const state = JSON.parse(buffer.slice(6, end));
        buffer = buffer.slice(end + 2);
        if (predicate(state)) return state;
      }
    }
  }
  const post = (route, body, requestOrigin = origin) => fetch(origin + route, {
    method: 'POST',
    headers: { origin: requestOrigin, 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
  const state = new Hand().observation(0);
  const ask = (requestId, budget = 10000) => {
    const request = { type: 'action.request', protocol: 'lab-v1', tableId: 'table', matchId: 'match', requestId, expiresAt: Date.now() + budget, state };
    socket.send(JSON.stringify(request));
    return request;
  };
  await until(view => view.connected && view.mode === 'manual');
  const manual = ask('manual-turn');
  socket.send(JSON.stringify(manual));
  const { turn } = await until(view => view.turn?.phase === 'pending');
  assert.equal(turn.state.opponent.cards, undefined);
  assert.equal(inbox.length, 0);
  assert.equal((await post('/mode', { mode: 'automatic' }, 'https://other.invalid')).status, 403);
  assert.equal((await post('/action', { turnId: turn.id, action: { kind: 'raise_to', amount: state.legal.raiseTo.min - 1 } })).status, 400);
  const action = { kind: 'raise_to', amount: state.legal.raiseTo.min };
  assert.equal((await post('/action', { turnId: turn.id, action })).status, 200);
  await until(view => view.turn?.phase === 'received');
  assert.deepEqual(inbox, [{ type: 'action.submit', requestId: 'manual-turn', action }]);
  assert.equal((await post('/action', { turnId: turn.id, action })).status, 409);

  ask('expired-turn', 30);
  const expired = await until(view => view.turn?.phase === 'expired');
  assert.equal((await post('/action', { turnId: expired.turn.id, action })).status, 409);
  assert.equal(inbox.length, 1);

  ask('automatic-turn');
  await until(view => view.turn?.phase === 'pending' && view.turn.id !== turn.id);
  assert.equal((await post('/mode', { mode: 'automatic' })).status, 200);
  await until(view => view.mode === 'automatic' && view.turn?.phase === 'received');
  assert.deepEqual(inbox.map(reply => reply.requestId), ['manual-turn', 'automatic-turn']);
  assert.ok(legalAction(inbox[1].action, state.legal));
});
