import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { Hand, RANKS, SUITS } from '../.reference/room/src/poker.js';
import { preflopDistribution, choosePreflop } from '../preflop-policy.mjs';

const cards = [...RANKS].flatMap(rank => [...SUITS].map(suit => rank + suit));
const policy = JSON.parse(fs.readFileSync(new URL('../data/preflop/policy.json', import.meta.url), 'utf8'));

test('adapter reproduces every imported preflop node for both button seats', () => {
  for (const button of [0, 1]) for (const node of policy.nodes) {
    const hand = new Hand({ button, deck: cards });
    let history = [];
    for (const token of node.history) {
      const previous = policy.nodes.find(n => JSON.stringify(n.history) === JSON.stringify(history));
      const { token: ignored, ...action } = previous.actions.find(a => a.token === token);
      hand.act(hand.actor, action);
      history = [...history, token];
    }
    const observation = hand.observation(hand.actor);
    const distribution = preflopDistribution(observation);
    assert.deepEqual(distribution.history, node.history);
    assert.deepEqual(distribution.options.map(o => o.probability), node.probabilities[policy.classes.indexOf(distribution.handClass)]);
    assert.equal(distribution.gtoCertified, false);
    assert.equal(distribution.livePlayReady, false);
    hand.act(hand.actor, choosePreflop(observation, () => 0.5));
    hand.assertInvariant();
  }
});

test('off-tree raises and changed stack depths fail explicitly', () => {
  const hand = new Hand({ deck: cards });
  hand.act(0, { kind: 'raise_to', amount: 250 });
  assert.throws(() => preflopDistribution(hand.observation(1)), /Outside imported HU preflop coverage/);
  const shallow = new Hand({ stack: 5000, deck: cards });
  assert.throws(() => preflopDistribution(shallow.observation(0)), /initial 100-BB/);
});

test('sampling retains mixed frequencies and is independent of match identifiers', () => {
  const prefix = ['2c', 'Ac', '3d', 'Ad'];
  const deck = [...prefix, ...cards.filter(c => !prefix.includes(c))];
  const hand = new Hand({ deck });
  const observation = hand.observation(0);
  const distribution = preflopDistribution(observation);
  assert.ok(distribution.options.filter(o => o.probability > 0).length > 1);
  let running = 0;
  for (const option of distribution.options) if (option.probability > 0) {
    const midpoint = running + option.probability / 2;
    assert.deepEqual(choosePreflop(observation, () => midpoint), option.action);
    running += option.probability;
  }
  const changed = { ...observation, hand: 9999, matchId: 'another-match' };
  assert.deepEqual(preflopDistribution(changed), distribution);
});

test('invalid RNG outputs and inconsistent observed banks are rejected', () => {
  const hand = new Hand({ deck: cards });
  const observation = hand.observation(0);
  assert.throws(() => choosePreflop(observation, () => 1), /Random draw/);
  assert.throws(() => choosePreflop(observation, () => NaN), /Random draw/);
  assert.throws(() => preflopDistribution({ ...observation, pot: observation.pot + 1 }), /bank/);
});
