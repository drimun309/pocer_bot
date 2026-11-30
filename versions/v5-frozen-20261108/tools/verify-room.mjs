// Replay current-street betting edges against the arena's actual Hand implementation.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { Hand, RANKS, SUITS, evaluate } from '../.reference/room/src/poker.js';
import { cardId, scoreSeven } from '../.reference/room/bots/evaluator.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const config = JSON.parse(fs.readFileSync(process.argv[2] ?? path.join(root, 'configs/river-seed.json'), 'utf8'));
assert.ok(config.dataset_id === undefined || /^[a-z0-9-]+$/.test(config.dataset_id));
const data = path.join(root, 'data/gto', config.dataset_id ?? '');
const clone = hand => Object.assign(Object.create(Hand.prototype), structuredClone(hand));
const deckCards = [...RANKS].flatMap(rank => [...SUITS].map(suit => rank + suit));
const report = { source: 'soadiv/room/src/poker.js', solver_action_semantics: 'paid_chips',
  scenarios: {}, nodes: 0, edges: 0, pot_and_stack_checks: 0, allin_checks: 0, street_boundaries: 0 };

function roomAction(label, state) {
  if (['CHECK', 'CALL', 'FOLD'].includes(label)) return { kind: label.toLowerCase() };
  const match = /^(BET|RAISE) ([\d.]+)$/.exec(label);
  assert.ok(match, `Unsupported action ${label}`);
  const paid = Number(match[2]);
  assert.ok(Number.isSafeInteger(paid), `Fractional chip target: ${label}`);
  return { kind: 'raise_to', amount: state.players[state.actor].contribution + paid };
}

for (const scenario of config.scenarios) {
  const game = config.range_contexts ? { ...config, ...config.range_contexts[scenario.range_context] } : config;
  assert.equal(game.pot % 2, 0, 'Need equal integer preflop contributions');
  const board = scenario.board;
  const street = ({3: 'flop', 4: 'turn', 5: 'river'})[board.length];
  const available = deckCards.filter(card => !board.includes(card));
  const [oop0, ip0, oop1, ip1, burn0, burn1, burn2] = available;
  const completeBoard = [...board, ...available.slice(7, 7 + 5 - board.length)];
  const prefix = [oop0, ip0, oop1, ip1, burn0, ...completeBoard.slice(0, 3), burn1, completeBoard[3], burn2, completeBoard[4]];
  const deck = [...prefix, ...deckCards.filter(card => !prefix.includes(card))];
  const initialStack = game.effective_stack + game.pot / 2;
  const hand = new Hand({ stack: initialStack, stacks: [initialStack, initialStack], button: 0,
    smallBlind: game.big_blind / 2, bigBlind: game.big_blind, deck });
  if (game.range_source) {
    const policy = JSON.parse(fs.readFileSync(path.join(root, 'data/preflop/policy.json'), 'utf8'));
    const history = [];
    for (const token of game.range_source.history) {
      const node = policy.nodes.find(n => JSON.stringify(n.history) === JSON.stringify(history));
      const { token: _, ...action } = node.actions.find(a => a.token === token);
      hand.act(hand.actor, action);
      history.push(token);
    }
  } else {
    hand.act(0, { kind: 'raise_to', amount: game.pot / 2 });
    hand.act(1, { kind: 'call' });
  }
  while (hand.street !== street) hand.act(hand.actor, { kind: 'check' });
  assert.deepEqual(hand.board, board);
  assert.equal(hand.pot, game.pot);
  assert.deepEqual(hand.players.map(p => p.stack), [game.effective_stack, game.effective_stack]);
  const tree = JSON.parse(fs.readFileSync(path.join(data, scenario.id, 'strategy.json'), 'utf8'));
  let nodes = 0, edges = 0;
  function visit(node, state) {
    if (node.node_type === 'chance_node') {
      assert.equal(config.schema, 'gto-postflop-v3');
      assert.ok(state.street !== street || state.status === 'runout');
      assert.equal(node.deal_number, 0);
      assert.ok(!node.dealcards);
      state.assertInvariant();
      report.street_boundaries++;
      return;
    }
    nodes++;
    assert.equal(node.player, state.actor, 'Actor differs between solver and room');
    assert.equal(state.street, street);
    assert.equal(state.observation(state.actor).opponent.cards, undefined);
    for (const label of node.actions) {
      const next = clone(state);
      const action = roomAction(label, state);
      const actor = state.actor;
      next.act(next.actor, action);
      next.assertInvariant();
      edges++;
      if (action.kind === 'raise_to') {
        const paid = Number(label.split(' ')[1]);
        assert.equal(next.pot, state.pot + paid, 'Solver paid-chip amount must increase the bank by exactly that amount');
        assert.equal(next.players[actor].stack, state.players[actor].stack - paid);
        report.pot_and_stack_checks++;
        if (paid === state.players[actor].stack) {
          assert.equal(next.players[actor].stack, 0, 'Solver all-in must empty the actor stack');
          report.allin_checks++;
        } else {
          const toCall = Math.max(...state.players.map(p => p.contribution)) - state.players[actor].contribution;
          const sizes = label.startsWith('BET ') ? game.bet_sizes_pct : game.raise_sizes_pct;
          const expected = sizes.map(percent => toCall + Math.round((state.pot + toCall) * percent / 100));
          assert.ok(expected.includes(paid), `Solver sizing mismatch at ${label}: expected one of ${expected}`);
        }
      }
      const child = node.childrens?.[label];
      if (child) visit(child, next);
      else {
        while (next.status === 'runout') next.advanceRunout();
        assert.equal(next.status, 'finished', `Missing nonterminal child: ${label}`);
        assert.equal(next.players[0].stack + next.players[1].stack, 2 * initialStack, 'Unexpected chip loss / rake');
      }
    }
  }
  visit(tree, hand);
  const availableCards = deckCards.filter(card => !board.includes(card));
  const combinations = [];
  for (let i = 0; i < availableCards.length; i++) for (let j = i + 1; j < availableCards.length; j++) {
    const cards = [availableCards[i], availableCards[j]];
    const score = scoreSeven([...cards, ...board].map(cardId));
    assert.equal(score, evaluate([...cards, ...board]).score, 'Fast evaluator differs from room evaluator');
    combinations.push({ cards, score, wins: 0, count: 0 });
  }
  for (let i = 0; i < combinations.length; i++) for (let j = i + 1; j < combinations.length; j++) {
    const a = combinations[i], b = combinations[j];
    if (a.cards.some(card => b.cards.includes(card))) continue;
    a.count++; b.count++;
    if (a.score === b.score) { a.wins += 0.5; b.wins += 0.5; }
    else if (a.score > b.score) a.wins++; else b.wins++;
  }
  const features = {};
  for (const entry of combinations) {
    assert.equal(entry.count, (availableCards.length - 2) * (availableCards.length - 3) / 2);
    let value = entry.score;
    const kickers = [];
    for (let i = 0; i < 5; i++) { kickers.unshift(value % 15 / 14); value = Math.floor(value / 15); }
    features[entry.cards.join('')] = [...Array.from({ length: 9 }, (_, category) => Number(category === value)),
      ...kickers, entry.wins / entry.count];
  }
  fs.writeFileSync(path.join(data, scenario.id, 'hand-features.json'), JSON.stringify(features));
  report.scenarios[scenario.id] = { nodes, edges, evaluated_combos: combinations.length };
  report.nodes += nodes;
  report.edges += edges;
}
console.log(JSON.stringify(report));
