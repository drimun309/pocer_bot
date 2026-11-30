// Cross-check the Python import with the upstream TS loader and the room's actual rules.
import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert/strict';
import { gunzipSync } from 'node:zlib';
import { stripTypeScriptTypes } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Hand, RANKS, SUITS } from '../.reference/room/src/poker.js';

const root = fileURLToPath(new URL('../', import.meta.url));
const file = process.argv[2] ?? path.join(root, 'data/preflop/policy.json');
const policy = JSON.parse(fs.readFileSync(file, 'utf8'));
const source = path.join(root, '.reference/gto-blueprint');
// The pinned loader is pure: remove its type-only dependency and bind its evaluator to the room's fast evaluator.
let loader = fs.readFileSync(path.join(source, 'src/core/blueprint/loader.ts'), 'utf8');
loader = loader.replace(/^import .*;\r?\n/gm, '');
loader = `import { scoreSeven as evaluateHand } from ${JSON.stringify(pathToFileURL(path.join(root, '.reference/room/bots/evaluator.js')).href)};\n` + loader;
const javascript = stripTypeScriptTypes(loader);
const upstream = await import('data:text/javascript;base64,' + Buffer.from(javascript).toString('base64'));
const bp = upstream.Blueprint.parse(gunzipSync(fs.readFileSync(path.join(source, 'blueprint/web/policy.gpobp.gz'))));
const classes = [0, 0, 0];
let combos = 0, infosets = 0, edges = 0;
const cards = [...RANKS].flatMap(rank => [...SUITS].map(suit => rank + suit));
const id = card => RANKS.indexOf(card[0]) * 4 + SUITS.indexOf(card[1]);
for (let a = 0; a < 52; a++) for (let b = a + 1; b < 52; b++) {
  const index = upstream.preflopClass(a, b);
  assert.ok(index >= 0 && index < 169);
  const [r, c] = [Math.floor(index / 13), index % 13];
  classes[r === c ? 0 : r > c ? 1 : 2]++;
  combos++;
}
assert.deepEqual(classes, [78, 312, 936]);
for (const node of policy.nodes) {
  assert.equal(bp.findNode(node.history), node.index);
  for (let bucket = 0; bucket < 169; bucket++) {
    const answer = bp.strategyAt(node.index, bucket);
    assert.equal(answer.visited, true);
    assert.deepEqual(answer.probs, node.probabilities[bucket]);
    const name = policy.classes[bucket];
    const hand = [name[0] + 'c', name[1] + (name.endsWith('s') ? 'c' : 'd')];
    assert.equal(upstream.preflopClass(id(hand[0]), id(hand[1])), bucket);
    infosets++;
  }
}
const byHistory = new Map(policy.nodes.map(node => [JSON.stringify(node.history), node]));
const clone = hand => Object.assign(Object.create(Hand.prototype), structuredClone(hand));
for (const button of [0, 1]) {
  const hand = new Hand({ button, stack: 10000, smallBlind: 50, bigBlind: 100, deck: cards });
  function visit(history, state) {
    const node = byHistory.get(JSON.stringify(history));
    assert.ok(node);
    const normalized = player => player === 0 ? button : 1 - button;
    assert.equal(state.actor, normalized(node.player));
    assert.equal(state.street, 'preflop');
    assert.deepEqual(node.contributions, [state.players[button].contribution, state.players[1-button].contribution]);
    for (const action of node.actions) {
      const next = clone(state);
      next.act(next.actor, { kind: action.kind, ...(action.amount === undefined ? {} : { amount: action.amount }) });
      next.assertInvariant();
      edges++;
      const nextHistory = [...history, action.token];
      if (next.status === 'active' && next.street === 'preflop') visit(nextHistory, next);
      else assert.ok(next.status === 'finished' || next.status === 'runout' || next.street === 'flop');
    }
  }
  visit([], hand);
}
console.log(JSON.stringify({ upstream_infosets_matched: infosets, actual_combos: combos,
  room_edges_checked_both_buttons: edges, gto_certified: false }));
