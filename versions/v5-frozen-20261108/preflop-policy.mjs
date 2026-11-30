// Offline, exact-tree adapter for the imported approximate 100-BB HU blueprint.
import fs from 'node:fs';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';

let cached;
const ranks = '23456789TJQKA';
const outside = reason => { throw new RangeError(`Outside imported HU preflop coverage: ${reason}`); };

function load() {
  if (cached) return cached;
  const data = fileURLToPath(new URL('./data/preflop/', import.meta.url));
  const bytes = fs.readFileSync(data + 'policy.json');
  const manifest = JSON.parse(fs.readFileSync(data + 'manifest.json', 'utf8'));
  if (crypto.createHash('sha256').update(bytes).digest('hex') !== manifest.policy_sha256) throw new Error('Policy checksum mismatch');
  const policy = JSON.parse(bytes);
  cached = { policy, nodes: new Map(policy.nodes.map(node => [JSON.stringify(node.history), node])) };
  return cached;
}

export function handClass(cards) {
  if (!Array.isArray(cards) || cards.length !== 2 || cards[0] === cards[1] || cards.some(c => !/^[2-9TJQKA][cdhs]$/.test(c))) {
    outside('invalid hero cards');
  }
  const [a, b] = [...cards].sort((x, y) => ranks.indexOf(y[0]) - ranks.indexOf(x[0]));
  return a[0] === b[0] ? a[0] + b[0] : a[0] + b[0] + (a[1] === b[1] ? 's' : 'o');
}

function legalAction(action, legal) {
  if (action.kind === 'fold' || action.kind === 'check') return legal[action.kind] === true;
  if (action.kind === 'call') return Number.isSafeInteger(legal.call) && legal.call > 0;
  return action.kind === 'raise_to' && legal.raiseTo && Number.isSafeInteger(action.amount)
    && action.amount >= legal.raiseTo.min && action.amount <= legal.raiseTo.max;
}

export function preflopDistribution(state) {
  if (state.street !== 'preflop' || state.board.length !== 0) outside('street');
  if (state.bigBlind !== 100 || state.hero.stack + state.hero.total !== 10000
      || state.opponent.stack + state.opponent.total !== 10000) outside('requires two initial 100-BB stacks and BB=100');
  const { policy, nodes } = load();
  const history = [];
  const normalizedSeat = player => player === 0 ? state.button : 1 - state.button;
  let node = nodes.get('[]');
  const blinds = new Map();
  for (const event of state.history) {
    if (event.street !== 'preflop') outside('inconsistent history street');
    if (event.kind === 'blind') {
      if (blinds.has(event.seat)) outside('duplicate blind');
      blinds.set(event.seat, event.amount);
      continue;
    }
    if (!node || event.seat !== normalizedSeat(node.player)) outside('history actor');
    const action = node.actions.find(candidate => event.kind === 'raise'
      ? candidate.kind === 'raise_to' && candidate.amount === event.amount : candidate.kind === event.kind);
    if (!action) outside(`unknown action/size ${event.kind} ${event.amount}`);
    history.push(action.token);
    node = nodes.get(JSON.stringify(history));
  }
  if (blinds.get(state.button) !== 50 || blinds.get(1 - state.button) !== 100) outside('blind structure');
  if (!node || state.actor !== normalizedSeat(node.player) || state.hero.seat !== state.actor) outside('decision point');
  const players = [state.hero, state.opponent];
  for (const player of players) {
    const role = player.seat === state.button ? 0 : 1;
    if (player.contribution !== node.contributions[role] || player.total !== player.contribution
        || player.stack !== 10000 - node.contributions[role]) outside('chips do not match replayed tree');
  }
  if (state.pot !== node.contributions[0] + node.contributions[1]) outside('bank');
  const bucket = policy.classes.indexOf(handClass(state.hero.cards));
  if (bucket < 0) outside('hand class');
  const options = node.actions.map((candidate, index) => {
    const { token, ...action } = candidate;
    if (!legalAction(action, state.legal)) outside(`illegal imported action ${token}`);
    return { token, action, probability: node.probabilities[bucket][index] };
  });
  if (options.some(o => !Number.isFinite(o.probability) || o.probability < 0)
      || Math.abs(options.reduce((sum, o) => sum + o.probability, 0) - 1) > 1e-8) throw new Error('Invalid policy distribution');
  return { handClass: policy.classes[bucket], history, options, quality: policy.source.quality,
    sourceCommit: policy.source.source_commit, gtoCertified: false, livePlayReady: false };
}

export function choosePreflop(state, random = Math.random) {
  const distribution = preflopDistribution(state);
  const draw = random();
  if (!Number.isFinite(draw) || draw < 0 || draw >= 1) throw new RangeError('Random draw must be in [0,1)');
  let cumulative = 0;
  for (const option of distribution.options) {
    cumulative += option.probability;
    if (draw < cumulative) return { ...option.action };
  }
  return { ...distribution.options.findLast(option => option.probability > 0).action };
}
