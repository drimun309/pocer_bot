import { RANKS, evaluate } from '../src/poker.js';

// A deliberately small baseline; both demo copies use exactly this strategy.
export function chooseAction(state, random = Math.random) {
  const { hero, board, legal, pot, bigBlind } = state;
  const values = hero.cards.map(c => RANKS.indexOf(c[0]) + 2);
  let strength;
  if (board.length < 3) {
    const [high, low] = [...values].sort((a, b) => b - a);
    strength = (high + low) / 38 + (high === low ? 0.29 : 0) + (hero.cards[0][1] === hero.cards[1][1] ? 0.07 : 0) + (high - low <= 2 ? 0.04 : 0);
  } else {
    const hand = evaluate([...hero.cards, ...board]);
    strength = [0.18, 0.43, 0.63, 0.75, 0.84, 0.89, 0.94, 0.98, 1][hand.category] + Math.max(...values) / 140;
  }
  const roll = random();
  if (legal.raiseTo && (strength > 0.78 || (strength > 0.48 && roll < 0.18) || roll < 0.035)) {
    const target = hero.contribution + (legal.call ?? 0) + Math.max(2 * bigBlind, Math.floor(pot * 0.65 / bigBlind) * bigBlind);
    return { kind: 'raise_to', amount: Math.min(legal.raiseTo.max, Math.max(legal.raiseTo.min, target)) };
  }
  if (legal.check) return { kind: 'check' };
  const price = legal.call / Math.max(1, pot + legal.call);
  if (strength > price + 0.14 || legal.call <= bigBlind && strength > 0.32 || roll < 0.07) return { kind: 'call' };
  return { kind: 'fold' };
}
