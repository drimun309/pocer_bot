import { cardId, scoreSeven } from './evaluator.js';

export function estimateEquity({ hero, board }, { samples = 256, random = Math.random } = {}) {
  if (!Number.isSafeInteger(samples) || samples < 16 || samples > 4096) throw new Error('Samples must be an integer from 16 to 4096');
  const known = [...hero.cards, ...board];
  if (hero.cards.length !== 2 || ![0, 3, 4, 5].includes(board.length) || new Set(known).size !== known.length || known.some(c => !/^[2-9TJQKA][cdhs]$/.test(c))) throw new Error('Invalid visible cards');
  const own = hero.cards.map(cardId), community = board.map(cardId), excluded = new Set(known.map(cardId));
  const available = Array.from({ length: 52 }, (_, i) => i).filter(c => !excluded.has(c));
  const need = 2 + 5 - community.length;
  let points = 0, ties = 0;
  for (let i = 0; i < samples; i++) {
    const pool = [...available];
    // Partial Fisher–Yates: no replacement and no access to the server's deck.
    for (let j = 0; j < need; j++) {
      const pick = j + Math.floor(random() * (pool.length - j));
      [pool[j], pool[pick]] = [pool[pick], pool[j]];
    }
    const runout = [...community, ...pool.slice(2, need)];
    const a = scoreSeven([...own, ...runout]), b = scoreSeven([pool[0], pool[1], ...runout]);
    if (a > b) points++;
    else if (a === b) { points += 0.5; ties++; }
  }
  return { equity: points / samples, samples, tieRate: ties / samples, model: 'uniform-random-opponent' };
}

export function chooseMonteCarloAction(state, { samples = 256, random = Math.random } = {}) {
  const { equity } = estimateEquity(state, { samples, random });
  const { legal, hero, pot, bigBlind, board } = state;
  const call = legal.call ?? 0;
  const price = call / Math.max(1, pot + call);
  const pressure = call / Math.max(1, hero.stack);
  const margin = (board.length ? 0.045 : 0.065) + Math.min(0.14, pressure * 0.28);
  const valueThreshold = call > 5 * bigBlind ? 0.79 : board.length ? 0.72 : 0.66;
  const roll = random();
  if (legal.raiseTo && (equity > valueThreshold || !call && equity > 0.42 && roll < 0.035)) {
    const increment = Math.max(2 * bigBlind, Math.round((pot + call) * 0.6 / bigBlind) * bigBlind);
    const target = hero.contribution + call + increment;
    // Avoid turning a modest value bet into a large forced commitment.
    if (equity > 0.88 || legal.raiseTo.min - hero.contribution < hero.stack * 0.35) {
      return { kind: 'raise_to', amount: Math.max(legal.raiseTo.min, Math.min(legal.raiseTo.max, target)) };
    }
  }
  if (legal.check) return { kind: 'check' };
  return { kind: equity >= price + margin ? 'call' : 'fold' };
}
