import { choosePreflop } from './preflop-policy.mjs';
import { chooseMonteCarloAction } from './.reference/room/bots/monte-carlo.js';
import { cardId, scoreSeven } from './.reference/room/bots/evaluator.js';

const deck = [...'23456789TJQKA'].flatMap(r => [...'cdhs'].map(s => r+s));
let cachedBoard, cachedFeatures;

export function legalAction(action, legal) {
  if (!action || !legal) return false;
  if (action.kind === 'fold' || action.kind === 'check') return legal[action.kind] === true;
  if (action.kind === 'call') return Number.isSafeInteger(legal.call) && legal.call > 0;
  return action.kind === 'raise_to' && legal.raiseTo && Number.isSafeInteger(action.amount)
    && action.amount >= legal.raiseTo.min && action.amount <= legal.raiseTo.max;
}

export function fallback(state, reason) {
  const action = chooseMonteCarloAction(state, { samples: 512 });
  if (!legalAction(action, state.legal)) throw new Error('Fallback produced an illegal action');
  return { action, mode: 'monte-carlo-fallback', reason };
}

export function preflop(state) {
  try { return { action: choosePreflop(state), mode: 'imported-preflop' }; }
  catch (error) { return fallback(state, error.message); }
}

export function handFeatures(board) {
  const key = [...board].sort().join('');
  if (key === cachedBoard) return cachedFeatures;
  const available = deck.filter(card => !board.includes(card)), entries = [];
  for (let i=0; i<available.length; i++) for (let j=i+1; j<available.length; j++) {
    const cards=[available[i],available[j]];
    entries.push({cards,score:scoreSeven([...cards,...board].map(cardId)),wins:0,count:0});
  }
  for(let i=0;i<entries.length;i++) for(let j=i+1;j<entries.length;j++) {
    const a=entries[i],b=entries[j];
    if(a.cards.some(c=>b.cards.includes(c))) continue;
    a.count++;b.count++;
    if(a.score===b.score){a.wins+=0.5;b.wins+=0.5;}else if(a.score>b.score)a.wins++;else b.wins++;
  }
  const features={};
  for(const entry of entries) {
    let value=entry.score;const kickers=[];
    for(let i=0;i<5;i++){kickers.unshift(value%15/14);value=Math.floor(value/15);}
    features[entry.cards.join('')]=[...Array.from({length:9},(_,c)=>Number(c===value)),...kickers,entry.wins/entry.count];
  }
  cachedBoard=key;cachedFeatures=features;
  return features;
}
