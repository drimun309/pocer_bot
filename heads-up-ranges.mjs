// Mixed action frequencies and conditional ranges, preserving the source's 169-class ordering.
import fs from 'node:fs';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';
import { handClass } from './preflop-policy.mjs';

const directory = new URL('./data/preflop/', import.meta.url);
const deck = [...'23456789TJQKA'].flatMap(rank => [...'cdhs'].map(suit => rank + suit));
const combos = deck.flatMap((a, i) => deck.slice(i + 1).map(b => [a, b]));
let cached;

export function loadHeadsUpRanges() {
  if (cached) return cached;
  const bytes = fs.readFileSync(new URL('hu-ranges.json', directory));
  const manifest = JSON.parse(fs.readFileSync(new URL('hu-ranges-manifest.json', directory), 'utf8'));
  if (crypto.createHash('sha256').update(bytes).digest('hex') !== manifest.range_book_sha256) {
    throw new Error('HU range book checksum mismatch; run tools/export-hu-ranges.py');
  }
  const book = JSON.parse(bytes);
  if (book.schema !== 'hu-preflop-ranges-v1' || book.classes.length !== 169 || book.rules.reference_stack_bb !== 100
      || book.source.policy_sha256 !== manifest.teacher_sha256) throw new Error('Incompatible HU range book');
  cached = { book, manifest, nodes: new Map(book.nodes.map(n => [JSON.stringify(n.history), n])),
    comboClasses: combos.map(cards => book.classes.indexOf(handClass(cards))) };
  return cached;
}

export function preflopRangeMix(name, history = []) {
  const { book, nodes } = loadHeadsUpRanges();
  const bucket = book.classes.indexOf(name), node = nodes.get(JSON.stringify(history));
  if (bucket < 0) throw new RangeError('Unknown hand class; use AA, AKs, AKo, etc.');
  if (!node) throw new RangeError('History is outside the 100-BB HU preflop tree');
  return { handClass: name, history: [...history], role: node.player === 0 ? 'sb_button' : 'bb',
    referenceDepthBb: 100, options: node.actions.map((a, i) => ({ ...a, probability: node.frequencies[bucket][i] })),
    sourceCommit: book.source.source_commit, gtoCertified: false };
}

export function shortstackRangeMix(name, depthBb, spot) {
  const { book } = loadHeadsUpRanges(), bucket = book.classes.indexOf(name), profiles = book.shortstack?.profiles;
  if (bucket < 0 || !['sb_shove', 'bb_call'].includes(spot)) throw new RangeError('Unknown shortstack hand/spot');
  if (!profiles?.length || !Number.isFinite(depthBb) || depthBb < profiles[0].depth_bb || depthBb > profiles.at(-1).depth_bb) {
    throw new RangeError('Depth is outside the exported restricted shove/fold game');
  }
  const upper = profiles.findIndex(p => p.depth_bb >= depthBb), hi = profiles[upper], lo = profiles[Math.max(0, upper - 1)];
  const mix = lo === hi ? 0 : (Math.log(depthBb) - Math.log(lo.depth_bb)) / (Math.log(hi.depth_bb) - Math.log(lo.depth_bb));
  const probability = (1 - mix) * lo[spot][bucket] + mix * hi[spot][bucket];
  return { handClass: name, depthBb, spot, scope: 'restricted-shove-fold-only',
    options: [{ kind: spot === 'sb_shove' ? 'allin' : 'call', probability }, { kind: 'fold', probability: 1 - probability }],
    gtoCertified: false };
}

export function rangeFeatures(history = [], { heroRole = 'sb', heroCards = [], board = [] } = {}) {
  if (!['sb', 'bb'].includes(heroRole) || !Array.isArray(history) || history.some(t => typeof t !== 'string')
      || ![0, 2].includes(heroCards.length) || ![0, 3, 4, 5].includes(board.length)) throw new RangeError('Invalid range input');
  const known = [...heroCards, ...board];
  if (known.some(c => !deck.includes(c)) || new Set(known).size !== known.length) throw new RangeError('Invalid known cards');
  const { book, nodes, comboClasses } = loadHeadsUpRanges();
  const reaches = [Array(169).fill(1), Array(169).fill(1)];
  for (let i = 0; i < history.length; i++) {
    const node = nodes.get(JSON.stringify(history.slice(0, i)));
    const action = node?.actions.findIndex(a => a.token === history[i]);
    if (!node || action < 0) throw new RangeError('History is outside the 100-BB HU preflop tree');
    reaches[node.player] = reaches[node.player].map((p, b) => p * node.frequencies[b][action]);
  }
  const heroPlayer = heroRole === 'sb' ? 0 : 1;
  const vectors = reaches.map((reach, player) => {
    const blocked = new Set(player === heroPlayer ? board : known);
    const weights = combos.map((cards, i) => cards.some(c => blocked.has(c)) ? 0 : reach[comboClasses[i]]);
    const total = weights.reduce((a, b) => a + b, 0);
    if (total <= 0) throw new RangeError('Observed line has zero range support');
    return weights.map(w => w / total);
  });
  return { history: [...history], referenceDepthBb: 100, classes: book.classes,
    reachByClass: { sb: reaches[0], bb: reaches[1] }, comboOrder: combos.map(c => c.join('')),
    hero: vectors[heroPlayer], opponent: vectors[1 - heroPlayer], gtoCertified: false };
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const { values } = parseArgs({ options: { hand: { type: 'string', default: 'AKs' },
    history: { type: 'string', multiple: true, default: [] }, depth: { type: 'string', default: '100' },
    spot: { type: 'string' }, vectors: { type: 'boolean' }, cards: { type: 'string' }, board: { type: 'string' },
    role: { type: 'string', default: 'sb' } } });
  const result = values.vectors ? rangeFeatures(values.history, { heroRole: values.role,
    heroCards: values.cards?.split(',') ?? [], board: values.board?.split(',') ?? [] })
    : values.spot ? shortstackRangeMix(values.hand, Number(values.depth), values.spot)
      : Number(values.depth) === 100 ? preflopRangeMix(values.hand, values.history)
        : (() => { throw new RangeError('Ordinary raising/calling charts are available at 100 BB only'); })();
  console.log(JSON.stringify(result, null, 2));
}
