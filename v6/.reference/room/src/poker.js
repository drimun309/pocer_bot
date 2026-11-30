import { randomInt } from 'node:crypto';

export const RANKS = '23456789TJQKA';
export const SUITS = 'cdhs';
export const STREETS = ['preflop', 'flop', 'turn', 'river'];
export const COMBINATIONS = ['Старшая карта', 'Пара', 'Две пары', 'Тройка', 'Стрит', 'Флеш', 'Фулл-хаус', 'Каре', 'Стрит-флеш'];

export function shuffledDeck() {
  const deck = [...RANKS].flatMap(rank => [...SUITS].map(suit => rank + suit));
  for (let i = deck.length - 1; i > 0; i--) {
    const j = randomInt(i + 1);
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }
  return deck;
}

function five(cards) {
  const ranks = cards.map(card => RANKS.indexOf(card[0]) + 2).sort((a, b) => b - a);
  const counts = new Map();
  for (const rank of ranks) counts.set(rank, (counts.get(rank) ?? 0) + 1);
  const groups = [...counts].sort((a, b) => b[1] - a[1] || b[0] - a[0]);
  const unique = [...counts.keys()].sort((a, b) => b - a);
  const flush = cards.every(card => card[1] === cards[0][1]);
  const straight = unique.length === 5 && (unique[0] - unique[4] === 4 ? unique[0] : unique.join(',') === '14,5,4,3,2' ? 5 : 0);
  let category, kickers;
  if (flush && straight) [category, kickers] = [8, [straight]];
  else if (groups[0][1] === 4) [category, kickers] = [7, groups.map(g => g[0])];
  else if (groups[0][1] === 3 && groups[1][1] === 2) [category, kickers] = [6, groups.map(g => g[0])];
  else if (flush) [category, kickers] = [5, ranks];
  else if (straight) [category, kickers] = [4, [straight]];
  else if (groups[0][1] === 3) [category, kickers] = [3, groups.map(g => g[0])];
  else if (groups[0][1] === 2 && groups[1][1] === 2) [category, kickers] = [2, groups.map(g => g[0])];
  else if (groups[0][1] === 2) [category, kickers] = [1, groups.map(g => g[0])];
  else [category, kickers] = [0, ranks];
  const padded = [...kickers, 0, 0, 0, 0, 0].slice(0, 5);
  return { score: padded.reduce((score, rank) => score * 15 + rank, category), category, name: COMBINATIONS[category], cards };
}

export function evaluate(cards) {
  if (cards.length < 5 || cards.length > 7 || new Set(cards).size !== cards.length || cards.some(c => !/^[2-9TJQKA][cdhs]$/.test(c))) throw new Error('Expected 5–7 unique valid cards');
  let best = null;
  for (let a = 0; a < cards.length - 4; a++)
    for (let b = a + 1; b < cards.length - 3; b++)
      for (let c = b + 1; c < cards.length - 2; c++)
        for (let d = c + 1; d < cards.length - 1; d++)
          for (let e = d + 1; e < cards.length; e++) {
            const result = five([cards[a], cards[b], cards[c], cards[d], cards[e]]);
            if (!best || result.score > best.score) best = result;
          }
  return best;
}

export class Hand {
  constructor({ number = 1, button = 0, stack = 10000, stacks = [stack, stack], smallBlind = 50, bigBlind = 100, deck = shuffledDeck() } = {}) {
    if (deck.length !== 52 || new Set(deck).size !== 52 || deck.some(c => !/^[2-9TJQKA][cdhs]$/.test(c))) throw new Error('Invalid deck');
    if (![number, smallBlind, bigBlind].every(Number.isSafeInteger) || !Array.isArray(stacks) || stacks.length !== 2 || stacks.some(n => !Number.isSafeInteger(n) || n < 1) || !Number.isSafeInteger(stacks[0] + stacks[1]) || number < 1 || smallBlind < 1 || bigBlind < smallBlind || ![0, 1].includes(button)) throw new Error('Invalid rules');
    this.number = number;
    this.button = button;
    this.initialStack = stack;
    this.initialStacks = [...stacks];
    this.totalChips = stacks[0] + stacks[1];
    this.bigBlind = bigBlind;
    this.smallBlind = smallBlind;
    this.deck = [...deck];
    this.players = [0, 1].map(seat => ({ seat, stack: stacks[seat], contribution: 0, total: 0, cards: [], lastAction: null }));
    this.board = [];
    this.street = 'preflop';
    this.status = 'active';
    this.currentBet = bigBlind;
    this.lastRaise = bigBlind;
    this.actor = button;
    this.pending = new Set([0, 1]);
    this.raiseRights = new Set([0, 1]);
    this.events = [];
    this.result = null;
    for (let round = 0; round < 2; round++) for (const seat of [1 - button, button]) this.players[seat].cards.push(this.deck.shift());
    for (const [seat, blind] of [[button, smallBlind], [1 - button, bigBlind]]) {
      const amount = Math.min(this.players[seat].stack, blind);
      this.commit(seat, amount); this.record('blind', seat, amount);
    }
    this.currentBet = Math.max(...this.players.map(p => p.contribution));
    this.closeAllInBetting();
    this.assertInvariant();
  }

  get pot() { return this.players.reduce((sum, p) => sum + p.total, 0); }

  commit(seat, amount) {
    const player = this.players[seat];
    player.stack -= amount;
    player.contribution += amount;
    player.total += amount;
  }

  record(kind, seat = null, amount = null) {
    const event = { index: this.events.length, street: this.street, kind, seat, amount, pot: this.pot };
    this.events.push(event);
    if (seat !== null && kind !== 'refund') this.players[seat].lastAction = { kind, amount };
  }

  legal(seat = this.actor) {
    if (this.status !== 'active' || seat !== this.actor) return null;
    const p = this.players[seat], other = this.players[1 - seat];
    const toCall = Math.min(p.stack, Math.max(0, this.currentBet - p.contribution));
    const max = p.stack + p.contribution;
    const canRaise = this.raiseRights.has(seat) && other.stack > 0 && max > this.currentBet;
    return {
      fold: toCall > 0,
      check: toCall === 0,
      call: toCall > 0 ? toCall : null,
      raiseTo: canRaise ? { min: Math.min(max, this.currentBet + this.lastRaise), max } : null,
    };
  }

  act(seat, action) {
    if (this.status !== 'active' || this.actor !== seat) throw new Error('Not your turn');
    const legal = this.legal(seat), p = this.players[seat], other = 1 - seat;
    if (!action || typeof action !== 'object') throw new Error('Invalid action');
    if (action.kind === 'fold') {
      if (!legal.fold) throw new Error('Cannot fold when check is available');
      this.record('fold', seat);
      this.finish([other], 'fold');
      return;
    }
    if (action.kind === 'check') {
      if (!legal.check) throw new Error('Cannot check');
      this.record('check', seat);
    } else if (action.kind === 'call') {
      if (legal.call === null) throw new Error('Cannot call');
      this.commit(seat, legal.call);
      this.record('call', seat, legal.call);
    } else if (action.kind === 'raise_to') {
      const amount = action.amount;
      if (!legal.raiseTo || !Number.isSafeInteger(amount) || amount < legal.raiseTo.min || amount > legal.raiseTo.max) throw new Error('Illegal raise');
      const increment = amount - this.currentBet;
      const fullRaise = increment >= this.lastRaise;
      const paid = amount - p.contribution;
      this.commit(seat, paid);
      this.currentBet = amount;
      if (fullRaise) {
        this.lastRaise = increment;
        this.raiseRights.add(other);
      }
      this.pending.add(other);
      this.record('raise', seat, amount);
    } else throw new Error('Unknown action');
    this.pending.delete(seat);
    this.raiseRights.delete(seat);
    if (this.closeAllInBetting()) return;
    if (this.pending.size === 0) this.nextStreet();
    else this.actor = other;
  }

  refundUncalled() {
    const difference = this.players[0].total - this.players[1].total;
    if (!difference) return;
    const seat = difference > 0 ? 0 : 1, amount = Math.abs(difference), player = this.players[seat];
    player.stack += amount; player.total -= amount; player.contribution -= amount;
    this.record('refund', seat, amount);
  }

  closeAllInBetting() {
    if (!this.players.some(p => p.stack === 0)) return false;
    const alive = this.players.findIndex(p => p.stack > 0);
    if (alive >= 0 && this.players[alive].contribution < this.players[1 - alive].contribution) {
      this.pending = new Set([alive]); this.actor = alive;
    } else {
      this.refundUncalled(); this.pending.clear(); this.actor = null; this.status = 'runout';
    }
    return true;
  }

  nextStreet() {
    if (this.street === 'river') { this.showdown(); return; }
    this.deck.shift(); // burn card
    this.street = STREETS[STREETS.indexOf(this.street) + 1];
    for (let i = 0; i < (this.street === 'flop' ? 3 : 1); i++) this.board.push(this.deck.shift());
    for (const player of this.players) player.contribution = 0;
    this.currentBet = 0;
    this.lastRaise = this.bigBlind;
    this.pending = new Set([0, 1]);
    this.raiseRights = new Set([0, 1]);
    this.actor = 1 - this.button;
    this.record('street');
  }

  advanceRunout() {
    if (this.status !== 'runout') throw new Error('Not running out');
    if (this.street === 'river') { this.showdown(); return; }
    this.nextStreet();
    this.status = 'runout';
    this.actor = null;
  }

  showdown() {
    const evaluations = this.players.map(p => evaluate([...p.cards, ...this.board]));
    const winners = evaluations[0].score === evaluations[1].score ? [0, 1] : [evaluations[0].score > evaluations[1].score ? 0 : 1];
    this.finish(winners, 'showdown', evaluations);
  }

  finish(winners, reason, evaluations = null) {
    if (this.status === 'finished') throw new Error('Hand already settled');
    this.refundUncalled();
    const pot = this.pot;
    const payouts = [0, 0];
    for (const seat of winners) payouts[seat] = Math.floor(pot / winners.length);
    const remainder = pot - payouts[0] - payouts[1];
    if (remainder) payouts[winners.includes(1 - this.button) ? 1 - this.button : winners[0]] += remainder;
    for (const seat of [0, 1]) this.players[seat].stack += payouts[seat];
    this.result = { winners, reason, pot, payouts, deltas: this.players.map(p => p.stack - this.initialStacks[p.seat]), evaluations };
    this.status = 'finished';
    this.actor = null;
    this.record(reason);
    this.assertInvariant();
  }

  assertInvariant() {
    const inPlay = this.status === 'finished' ? 0 : this.pot;
    if (this.players.some(p => !Number.isSafeInteger(p.stack) || p.stack < 0) || this.players.reduce((s, p) => s + p.stack, 0) + inPlay !== this.totalChips) throw new Error('Chip conservation failed');
    const dealt = [...this.board, ...this.players.flatMap(p => p.cards), ...this.deck];
    if (new Set(dealt).size !== dealt.length) throw new Error('Duplicate cards');
  }

  observation(seat) {
    return {
      hand: this.number, button: this.button, street: this.street, actor: this.actor,
      board: [...this.board], pot: this.pot, bigBlind: this.bigBlind,
      hero: { ...this.players[seat], cards: [...this.players[seat].cards] },
      opponent: { seat: 1 - seat, stack: this.players[1 - seat].stack, contribution: this.players[1 - seat].contribution, total: this.players[1 - seat].total },
      legal: this.legal(seat), history: this.events.map(e => ({ ...e })),
    };
  }

  publicState() {
    const reveal = this.status === 'finished' && this.result.reason === 'showdown';
    return {
      number: this.number, startingStacks: [...this.initialStacks], button: this.button, street: this.street, status: this.status,
      actor: this.actor, board: [...this.board], pot: this.pot,
      players: this.players.map(p => ({ seat: p.seat, stack: p.stack, contribution: p.contribution, total: p.total, cards: reveal ? [...p.cards] : [null, null], lastAction: p.lastAction })),
      result: this.result,
    };
  }
}
