import { estimateEquity } from './monte-carlo.js';

const raise = (state, size) => ({ kind: 'raise_to', amount: Math.min(state.legal.raiseTo.max, Math.max(state.legal.raiseTo.min, state.hero.contribution + (state.legal.call ?? 0) + Math.round(Math.max(2 * state.bigBlind, state.pot * size)))) });

// Both use only the observation supplied to a normal remote bot.
export function chooseRockAction(state, { samples = 128, random = Math.random } = {}) {
  const { equity } = estimateEquity(state, { samples, random });
  const { legal, pot, hero } = state, call = legal.call ?? 0;
  const price = call / Math.max(1, pot + call);
  if (legal.raiseTo && equity > 0.80) return raise(state, 0.55);
  if (legal.check) return { kind: 'check' };
  return { kind: equity >= Math.max(0.57, price + 0.20 + (call > hero.stack * 0.25 ? 0.08 : 0)) ? 'call' : 'fold' };
}

export function choosePressureAction(state, { samples = 128, random = Math.random } = {}) {
  const { equity } = estimateEquity(state, { samples, random });
  const { legal, pot, hero } = state, call = legal.call ?? 0;
  const price = call / Math.max(1, pot + call), roll = random();
  const cheap = call <= Math.max(state.bigBlind * 2, pot * 0.2);
  if (legal.raiseTo && (equity > 0.64 || cheap && equity > 0.44 && roll < 0.65 || legal.check && roll < 0.16)) return raise(state, 0.9);
  if (legal.check) return { kind: 'check' };
  return { kind: equity > price + 0.06 + (call > hero.stack * 0.4 ? 0.10 : 0) ? 'call' : 'fold' };
}
