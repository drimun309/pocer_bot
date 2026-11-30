import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { loadHeadsUpRanges, preflopRangeMix, shortstackRangeMix, rangeFeatures } from '../heads-up-ranges.mjs';
import { createBlueprintPlayer } from '../blueprint-runtime.mjs';
import { Hand, RANKS, SUITS } from '../.reference/room/src/poker.js';
import { seededRandom } from '../.reference/room/bots/random.js';

const policy = JSON.parse(fs.readFileSync(new URL('../data/preflop/policy.json', import.meta.url), 'utf8'));
const deck = [...RANKS].flatMap(rank => [...SUITS].map(suit => rank + suit));
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-12, `${a} != ${b}`);

test('all 10,140 HU hand/line mixes retain the teacher frequencies and action sizes', () => {
  const { book, manifest } = loadHeadsUpRanges();
  assert.equal(manifest.matched_teacher_distributions, 10140);
  assert.deepEqual(book.classes, policy.classes);
  for (const node of policy.nodes) for (const [bucket, name] of policy.classes.entries()) {
    const mix = preflopRangeMix(name, node.history);
    assert.deepEqual(mix.options.map(a => a.probability), node.probabilities[bucket]);
    assert.deepEqual(mix.options.map(({ probability, amount_bb, ...action }) => action), node.actions);
    near(mix.options.reduce((sum, a) => sum + a.probability, 0), 1);
  }
  assert.throws(() => preflopRangeMix('AK'), /hand class/);
  assert.throws(() => preflopRangeMix('AKs', ['raise-to-3.5']), /outside/);
});

test('conditional reach matches all 29 published flop ranges; vectors respect suit blockers', () => {
  for (const frontier of policy.frontiers) {
    const features = rangeFeatures(frontier.history);
    for (const [b, name] of policy.classes.entries()) {
      near(features.reachByClass.sb[b], frontier.ranges.ip[name] ?? 0);
      near(features.reachByClass.bb[b], frontier.ranges.oop[name] ?? 0);
    }
  }
  const root = rangeFeatures([]);
  assert.equal(root.comboOrder.length, 1326);
  assert.equal(root.hero.length, 1326);
  near(root.hero.reduce((a, b) => a + b, 0), 1);
  const features = rangeFeatures(['r1', 'c'], { heroRole: 'sb', heroCards: ['As', 'Kd'], board: ['2c', '7h', 'Tc'] });
  let possible = 0;
  features.comboOrder.forEach((combo, i) => {
    const cards = [combo.slice(0, 2), combo.slice(2)];
    if (cards.some(c => ['As', 'Kd', '2c', '7h', 'Tc'].includes(c))) assert.equal(features.opponent[i], 0);
    if (cards.some(c => ['2c', '7h', 'Tc'].includes(c))) assert.equal(features.hero[i], 0);
    if (features.opponent[i] > 0) possible++;
  });
  assert.ok(possible > 0);
  near(features.hero.reduce((a, b) => a + b, 0), 1);
  near(features.opponent.reduce((a, b) => a + b, 0), 1);
  assert.throws(() => rangeFeatures([], { heroCards: ['As', 'As'] }), /known cards/);
  assert.throws(() => rangeFeatures(['not-an-action']), /outside/);
});

test('all exported shortstack ranges match CFR profiles and reject unsupported depths', () => {
  const { book } = loadHeadsUpRanges();
  for (const profile of book.shortstack.profiles) for (const [b, name] of book.classes.entries()) {
    for (const spot of ['sb_shove', 'bb_call']) {
      const result = shortstackRangeMix(name, profile.depth_bb, spot);
      near(result.options[0].probability, profile[spot][b]);
      assert.equal(result.scope, 'restricted-shove-fold-only');
    }
  }
  assert.throws(() => shortstackRangeMix('AA', 100, 'sb_shove'), /outside/);
  assert.throws(() => shortstackRangeMix('AA', 10, 'bb_vs_small_raise'), /spot/);
});

test('the bot consumes the range book at every preflop node for both button seats', async () => {
  for (const button of [0, 1]) {
    const reference = await createBlueprintPlayer({ random: seededRandom('hu-pack-integration') });
    const withRanges = await createBlueprintPlayer({ policy: 'student', preflopRanges: true, random: seededRandom('hu-pack-integration') });
    for (const node of policy.nodes) {
      const hand = new Hand({ button, deck });
      let history = [];
      for (const token of node.history) {
        const parent = policy.nodes.find(n => JSON.stringify(n.history) === JSON.stringify(history));
        const { token: unused, ...action } = parent.actions.find(a => a.token === token);
        hand.act(hand.actor, action); history = [...history, token];
      }
      const observation = hand.observation(hand.actor), key = `pack/${button}/${node.index}`;
      const actual = await withRanges.decide(observation, key), expected = await reference.decide(observation, key);
      assert.equal(actual.mode, 'hu-preflop-ranges-v1');
      assert.deepEqual(actual.action, expected.action);
      assert.equal(actual.rangeDepthExact, true);
      hand.act(hand.actor, actual.action); hand.assertInvariant();
    }
  }
});
