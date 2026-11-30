import { EventEmitter } from 'node:events';
import { randomUUID, randomInt } from 'node:crypto';
import { Hand } from './poker.js';

const conflict = message => Object.assign(new Error(message), { status: 409, code: 'match_state' });
const HISTORY_LIMIT = 100;

export class Room extends EventEmitter {
  constructor({ onHand = async () => {}, onCheckpoint = async () => {}, startingStack = 10000, smallBlind = 50, bigBlind = 100, continuous = false, handGapMs = 1000, actionTimeoutMs = 10000, initialButton, handFactory = options => new Hand(options), id = 'room-01', name = 'Комната 01' } = {}) {
    super();
    if (![startingStack, smallBlind, bigBlind].every(Number.isSafeInteger) || startingStack <= bigBlind || smallBlind < 1 || bigBlind < smallBlind) throw new Error('Invalid match rules');
    Object.assign(this, { onHand, onCheckpoint, startingStack, smallBlind, bigBlind, continuous, handGapMs, actionTimeoutMs, initialButton, handFactory, id, name });
    this.players = [0, 1].map(seat => ({ seat, name: 'Свободное место', occupied: false, botId: null, strategy: 'external', samples: null, connected: false, stack: startingStack, score: 0, wins: 0, actions: 0, timeouts: 0 }));
    this.committed = null; this.saveQueue = Promise.resolve(); this.generation = 0; this.closed = false;
    this.initialize();
  }

  initialize({ preserveSeries = false } = {}) {
    this.clearTimers(); this.generation++;
    if (!preserveSeries) this.series = { id: randomUUID(), completed: 0, wins: [0, 0], lastResult: null };
    this.matchId = randomUUID(); this.firstButton = this.initialButton ?? randomInt(2);
    this.status = 'idle'; this.hand = null; this.lastHand = null; this.history = []; this.privateHands = []; this.completed = 0; this.logs = [];
    this.startedAt = null; this.finishedAt = null; this.result = null; this.error = null;
    this.pending = null; this.next = null; this.timer = null; this.resumeOnConnect = false; this.settling = false;
    for (const p of this.players) Object.assign(p, { stack: this.startingStack, score: 0, wins: 0, actions: 0, timeouts: 0 });
  }

  get active() { return ['running', 'waiting', 'paused'].includes(this.status); }
  get betweenMatches() { return this.continuous && this.result?.reason === 'bust'; }
  seriesView() { return { ...this.series, wins: [...this.series.wins], matchNumber: this.series.completed + (this.series.lastResult?.matchId === this.matchId ? 0 : 1), nextMatch: this.betweenMatches && this.active }; }
  assertSeatsEditable() { if (this.active || this.settling) throw conflict('Сначала остановите текущий матч. Смена состава во время игры запрещена.'); }
  log(message, kind = 'info', seat = null) {
    this.logs.unshift({ id: randomUUID(), at: new Date().toISOString(), message, kind, seat }); this.logs = this.logs.slice(0, 100);
  }
  view(userId = null) {
    const viewerSeat = userId ? this.players.findIndex(p => p.ownerId === userId && !p.system) : -1;
    const privateHands = viewerSeat < 0 ? null : new Map(this.privateHands.map(hand => [hand.number,hand]));
    const project = hand => {
      if (!hand || viewerSeat < 0) return hand;
      const saved = privateHands.get(hand.number);
      const live = this.hand?.number === hand.number;
      const cards = live ? this.hand.players[viewerSeat].cards : saved?.owners[viewerSeat] === userId ? saved.cards[viewerSeat] : null;
      return cards ? { ...hand, players: hand.players.map(p => p.seat === viewerSeat ? { ...p, cards: [...cards] } : p) } : hand;
    };
    return { id: this.id, name: this.name, matchId: this.matchId, status: this.status,
      settings: { mode: 'heads-up-elimination', maxPlayers: 2, actionTimeoutMs: this.actionTimeoutMs, startingStack: this.startingStack, stack: this.startingStack, smallBlind: this.smallBlind, bigBlind: this.bigBlind, continuous: this.continuous }, viewerSeat: viewerSeat < 0 ? null : viewerSeat, series: this.seriesView(),
      players: this.players.map(p => ({ ...p })), hand: project(this.hand?.publicState() ?? this.lastHand),
      completed: this.completed, history: this.history.map(project), logs: this.logs.slice(0, 35),
      startedAt: this.startedAt, finishedAt: this.finishedAt, result: this.result, error: this.error };
  }
  publish() { this.emit('update', this.view()); }
  snapshot() {
    return structuredClone({ version: 1, mode: 'heads-up-elimination', matchId: this.matchId, firstButton: this.firstButton,
      seats: this.players.map(p => p.botId), bankrolls: this.players.map(p => p.stack), series: this.series,
      stats: this.players.map(p => ({ wins: p.wins, actions: p.actions, timeouts: p.timeouts })),
      completed: this.completed, history: this.history, lastHand: this.lastHand, privateHands: this.privateHands,
      startedAt: this.startedAt, finishedAt: this.finishedAt, result: this.result, status: this.status });
  }
  restore(snapshot) {
    if (!snapshot || snapshot.version !== 1 || snapshot.mode !== 'heads-up-elimination' || JSON.stringify(snapshot.seats) !== JSON.stringify(this.players.map(p => p.botId))) return false;
    if (!Array.isArray(snapshot.bankrolls) || snapshot.bankrolls.length !== 2 || snapshot.bankrolls.some(n => !Number.isSafeInteger(n) || n < 0) || snapshot.bankrolls[0] + snapshot.bankrolls[1] !== this.startingStack * 2 || !Number.isSafeInteger(snapshot.completed) || snapshot.completed < 0) throw new Error('Invalid saved match');
    this.initialize(); Object.assign(this, { matchId: snapshot.matchId, firstButton: snapshot.firstButton, completed: snapshot.completed, startedAt: snapshot.startedAt, finishedAt: snapshot.finishedAt, result: snapshot.result, lastHand: snapshot.lastHand, history: (snapshot.history ?? []).slice(-HISTORY_LIMIT) });
    if (snapshot.series) {
      const { completed, wins } = snapshot.series;
      if (!Number.isSafeInteger(completed) || completed < 0 || !Array.isArray(wins) || wins.length !== 2 || wins.some(n => !Number.isSafeInteger(n) || n < 0) || wins[0] + wins[1] !== completed) throw new Error('Invalid saved series');
      this.series = structuredClone(snapshot.series);
    }
    this.status = ['idle', 'finished', 'stopped'].includes(snapshot.status) ? snapshot.status : 'paused';
    this.privateHands = (snapshot.privateHands ?? []).slice(-HISTORY_LIMIT);
    for (const p of this.players) Object.assign(p, snapshot.stats?.[p.seat], { stack: snapshot.bankrolls[p.seat], score: snapshot.bankrolls[p.seat] - this.startingStack });
    if (this.status === 'paused') this.log('Восстановлены стеки после последней завершённой раздачи. Незавершённая раздача отменена; нажмите «Продолжить».', 'warning');
    this.committed = structuredClone(snapshot); this.publish(); return true;
  }
  enqueue(save) { const next = this.saveQueue.then(save); this.saveQueue = next.catch(() => {}); return next; }
  persist() { const snapshot = this.snapshot(); return this.enqueue(async () => { await this.onCheckpoint(snapshot); this.committed = snapshot; }); }

  setConnection(seat, connected, name, strategy = 'external', samples = null) {
    if (this.closed) return;
    const p = this.players[seat]; p.connected = connected;
    if (name) p.name = name;
    if (connected) Object.assign(p, { strategy, samples });
    this.log(`${p.name} ${connected ? 'подключился' : 'отключился'}`, connected ? 'connection' : 'warning', seat);
    if (!connected && this.status === 'running') {
      this.suspend(); this.status = 'waiting'; this.resumeOnConnect = true;
      this.log('Связь потеряна. Стеки и раздача сохранены в памяти; ждём переподключения.', 'warning');
      const generation = this.generation;
      void this.saveQueue.then(() => { if (!this.closed && generation === this.generation && this.status === 'waiting') return this.persist(); }).catch(error => this.fail(error));
    }
    if (connected && this.status === 'waiting' && this.resumeOnConnect && this.players.every(player => player.connected)) void this.resume().catch(error => this.fail(error));
    this.publish();
  }

  async start() {
    if (this.closed) throw conflict('Стол закрыт.');
    if (this.status === 'running') return;
    if (!this.players.every(p => p.occupied && p.connected)) throw conflict('Посадите и подключите обоих ботов.');
    if (['paused', 'waiting'].includes(this.status)) return this.resume();
    if (this.status !== 'idle') throw conflict('Матч завершён. Создайте новый матч, чтобы снова выдать стартовые стеки.');
    this.status = 'running'; this.startedAt = Date.now(); const generation = this.generation;
    this.log('Матч начался. Стеки переходят между раздачами; играем до победы одного бота.', 'match');
    await this.persist();
    if (!this.closed && this.generation === generation && this.status === 'running') this.newHand();
  }
  async reset({ resetSeries = false } = {}) { this.assertSeatsEditable(); this.initialize({ preserveSeries: !resetSeries }); await this.persist(); this.publish(); }
  async restartMatch() {
    if (this.closed || this.status !== 'running' || !this.betweenMatches) return;
    const previousGeneration = this.generation;
    await this.saveQueue;
    if (this.closed || this.status !== 'running' || this.generation !== previousGeneration) return;
    this.initialize({ preserveSeries: true }); this.status = 'running'; this.startedAt = Date.now();
    const generation = this.generation;
    this.log(`Новый матч #${this.series.completed + 1} · счёт ${this.series.wins.join(' : ')} · стартовые стеки ${this.startingStack}.`, 'match');
    try { await this.persist(); }
    catch (error) { if (this.committed) this.restore(this.committed); this.fail(error); return; }
    if (!this.closed && this.generation === generation && this.status === 'running') this.newHand();
  }
  suspend() {
    clearTimeout(this.timer); this.timer = null;
    if (this.pending?.timeout) { clearTimeout(this.pending.timeout); this.pending.timeout = null; this.pending.remaining = Math.max(1, this.pending.deadline - Date.now()); }
  }
  async pause({ persist = true } = {}) {
    if (!['running', 'waiting'].includes(this.status)) return;
    this.suspend(); this.status = 'paused'; this.resumeOnConnect = false; this.log('Матч приостановлен. Стеки не меняются.'); this.publish();
    await this.saveQueue; if (persist) await this.persist();
  }
  async stop() {
    if (!this.active && this.status !== 'error') return;
    this.clearTimers(); this.generation++; this.pending = null; this.next = null; this.resumeOnConnect = false;
    const cancelled = this.hand && this.hand.status !== 'finished'; this.status = 'stopped';
    await this.saveQueue;
    this.hand = null; this.status = 'stopped'; this.finishedAt = Date.now(); this.result = { reason: 'admin_stop', winnerSeat: null, stacks: this.players.map(p => p.stack) };
    this.log(cancelled ? 'Матч остановлен. Незавершённая раздача отменена, ставки возвращены; результаты завершённых раздач сохранены.' : 'Матч остановлен. Итоговые стеки сохранены.', 'match');
    await this.persist(); this.publish();
  }
  async resume() {
    if (!this.players.every(p => p.connected)) throw conflict('Подключите обоих ботов.');
    if (!['paused', 'waiting'].includes(this.status)) return;
    this.status = 'running'; this.resumeOnConnect = false; const generation = this.generation; this.log('Матч продолжается с текущими стеками.');
    await this.saveQueue;
    if (this.closed || this.generation !== generation || this.status !== 'running') return;
    await this.persist();
    if (this.closed || this.generation !== generation || this.status !== 'running') return;
    if (this.betweenMatches) this.schedule(() => this.restartMatch(), this.handGapMs);
    else if (!this.hand) this.newHand();
    else if (this.hand.status === 'finished' && this.hand.number <= this.completed) this.schedule(() => this.newHand(), this.handGapMs);
    else if (this.next) this.schedule(this.next);
    else if (this.pending?.buffered) this.schedule(() => this.applyBuffered());
    else if (this.pending) this.deliverPending();
    else this.schedule(() => this.advance());
    this.publish();
  }
  clearTimers() { clearTimeout(this.timer); clearTimeout(this.pending?.timeout); this.timer = null; }
  schedule(fn, delay = 0) {
    clearTimeout(this.timer); this.next = fn;
    if (this.status !== 'running' || this.closed) return;
    this.timer = setTimeout(() => { this.timer = null; this.next = null; Promise.resolve().then(fn).catch(error => this.fail(error)); }, delay);
  }
  fail(error) {
    if (this.closed) return;
    this.clearTimers(); this.pending = null; this.next = null; this.status = 'error'; this.error = error.message;
    this.log(`Матч остановлен: ${error.message}`, 'warning'); this.publish();
  }
  newHand() {
    if (this.status !== 'running' || this.closed || this.settling) return;
    this.hand = this.handFactory({ number: this.completed + 1, button: (this.firstButton + this.completed) % 2, stacks: this.players.map(p => p.stack), smallBlind: this.smallBlind, bigBlind: this.bigBlind });
    this.log(`Раздача #${this.hand.number} · стеки ${this.players.map(p => p.stack).join(' / ')}`, 'hand');
    for (const event of this.hand.events.filter(e => e.kind === 'refund')) this.log(`${this.players[event.seat].name}: возврат непокрытой ставки ${event.amount}`, 'action', event.seat);
    this.publish(); this.schedule(() => this.advance());
  }
  advance() {
    if (this.status !== 'running' || !this.hand) return;
    if (this.hand.status === 'runout') { this.hand.advanceRunout(); if (this.hand.status === 'finished') return this.completeHand(); this.publish(); this.schedule(() => this.advance()); }
    else if (this.hand.status === 'finished') return this.completeHand();
    else this.requestAction();
  }
  requestAction() {
    if (this.status !== 'running') return;
    this.pending = { id: randomUUID(), seat: this.hand.actor, remaining: this.actionTimeoutMs, buffered: null, timeout: null }; this.deliverPending(); this.publish();
  }
  deliverPending() {
    const pending = this.pending; clearTimeout(pending.timeout); pending.deadline = Date.now() + pending.remaining;
    pending.timeout = setTimeout(() => {
      if (this.pending !== pending || this.status !== 'running') return;
      this.players[pending.seat].timeouts++; pending.buffered = { kind: this.hand.legal().check ? 'check' : 'fold' };
      this.log(`${this.players[pending.seat].name}: таймаут`, 'warning', pending.seat); this.schedule(() => this.applyBuffered());
    }, pending.remaining);
    this.emit('request', pending.seat, { type: 'action.request', protocol: 'lab-v1', matchId: this.matchId, requestId: pending.id, expiresAt: pending.deadline, state: this.hand.observation(pending.seat) });
  }
  submit(seat, message) {
    const p = this.pending;
    if (!p || p.seat !== seat || p.id !== message.requestId) return { type: 'action.rejected', reason: 'request_closed', requestId: message.requestId };
    if (p.buffered) return { type: 'action.received', requestId: p.id };
    if (this.status === 'running' && Date.now() > p.deadline) return { type: 'action.rejected', reason: 'deadline_exceeded', requestId: p.id };
    const action = message.action, legal = this.hand.legal();
    const valid = action && ((action.kind === 'fold' && legal.fold) || (action.kind === 'check' && legal.check) || (action.kind === 'call' && legal.call !== null) || (action.kind === 'raise_to' && legal.raiseTo && Number.isSafeInteger(action.amount) && action.amount >= legal.raiseTo.min && action.amount <= legal.raiseTo.max));
    if (!valid) return { type: 'action.rejected', reason: 'illegal_action', requestId: p.id };
    clearTimeout(p.timeout); p.timeout = null; p.buffered = action; this.schedule(() => this.applyBuffered()); return { type: 'action.received', requestId: p.id };
  }
  applyBuffered() {
    if (!this.pending?.buffered || this.status !== 'running') return;
    const { seat, buffered } = this.pending, eventCount = this.hand.events.length; this.pending = null; this.hand.act(seat, buffered); this.hand.assertInvariant(); this.players[seat].actions++;
    const names = { fold: 'фолд', check: 'чек', call: 'колл', raise_to: 'рейз до' };
    this.log(`${this.players[seat].name}: ${names[buffered.kind]}${buffered.amount ? ` ${buffered.amount}` : ''}`, 'action', seat);
    for (const event of this.hand.events.slice(eventCount).filter(e => e.kind === 'refund')) this.log(`${this.players[event.seat].name}: возврат непокрытой ставки ${event.amount}`, 'action', event.seat);
    if (this.hand.status === 'finished') return this.completeHand();
    this.publish(); this.schedule(() => this.advance());
  }
  async completeHand() {
    if (this.settling || this.hand.number <= this.completed) return;
    this.settling = true; const generation = this.generation, result = this.hand.result;
    for (const p of this.players) { p.stack = this.hand.players[p.seat].stack; p.score = p.stack - this.startingStack; if (result.winners.length === 1 && result.winners[0] === p.seat) p.wins++; }
    this.completed++;
    this.privateHands.push({ number: this.hand.number, owners: this.players.map(p => p.ownerId), cards: this.hand.players.map(p => [...p.cards]) }); this.privateHands = this.privateHands.slice(-HISTORY_LIMIT);
    const record = { ...this.hand.publicState(), scores: this.players.map(p => p.score), finishedAt: new Date().toISOString() };
    this.lastHand = record; this.history.push(record); this.history = this.history.slice(-HISTORY_LIMIT);
    this.log(result.winners.length === 2 ? 'Банк разделён' : `${this.players[result.winners[0]].name} забирает ${result.pot}`, 'result', result.winners.length === 1 ? result.winners[0] : null);
    if (this.players.some(p => p.stack === 0)) {
      const winnerSeat = this.players.find(p => p.stack > 0).seat; this.status = this.continuous ? 'running' : 'finished'; this.finishedAt = Date.now();
      this.result = { winnerSeat, reason: 'bust', stacks: this.players.map(p => p.stack) }; this.log(`${this.players[winnerSeat].name} выиграл матч и все фишки.`, 'match');
      this.series.completed++; this.series.wins[winnerSeat]++;
      this.series.lastResult = { matchId: this.matchId, winnerSeat, finishedAt: this.finishedAt };
    }
    const snapshot = this.snapshot(), archived = { matchId: this.matchId, ...record, events: this.hand.events, participants: this.players.map(p => ({ botId: p.botId, name: p.name, ownerName: p.ownerName })) };
    try { await this.enqueue(async () => { await this.onHand(archived, snapshot); this.committed = snapshot; }); }
    catch (error) { if (this.committed?.matchId === this.matchId) this.restore(this.committed); this.fail(error); return; }
    finally { this.settling = false; }
    if (this.closed || this.generation !== generation) return;
    this.publish(); if (this.status === 'running') this.schedule(() => this.betweenMatches ? this.restartMatch() : this.newHand(), this.handGapMs);
  }
  async close() {
    if (this.closed) return;
    this.closed = true; this.clearTimers(); this.generation++; this.pending = null; this.next = null;
    await this.saveQueue;
    if (this.active) this.status = 'paused';
    await this.persist(); await this.saveQueue;
  }
}
