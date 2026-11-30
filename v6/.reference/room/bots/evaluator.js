// Numeric best-of-seven evaluator for Monte Carlo's inner loop.
// Card id = rank index (2..A) * 4 + suit index (c,d,h,s).
// Its score uses the same category and base-15 kickers as the game evaluator.
export const cardId = card => '23456789TJQKA'.indexOf(card[0]) * 4 + 'cdhs'.indexOf(card[1]);

const score = (category, values) => {
  let value = category;
  for (let i = 0; i < 5; i++) value = value * 15 + (values[i] ?? 0);
  return value;
};

function straightHigh(mask) {
  for (let high = 14; high >= 6; high--) if ((mask & (31 << (high - 4))) === (31 << (high - 4))) return high;
  return (mask & ((1 << 14) | 60)) === ((1 << 14) | 60) ? 5 : 0;
}

export function scoreSeven(cards) {
  const counts = new Uint8Array(15), suits = [[], [], [], []];
  let mask = 0;
  for (const card of cards) {
    const rank = (card >> 2) + 2;
    counts[rank]++; mask |= 1 << rank; suits[card & 3].push(rank);
  }
  const flush = suits.find(ranks => ranks.length >= 5);
  if (flush) {
    let flushMask = 0;
    for (const rank of flush) flushMask |= 1 << rank;
    const high = straightHigh(flushMask);
    if (high) return score(8, [high]);
  }
  const ranks = [], pairs = [], trips = [];
  let quad = 0;
  for (let rank = 14; rank >= 2; rank--) {
    if (counts[rank]) ranks.push(rank);
    if (counts[rank] >= 2) pairs.push(rank);
    if (counts[rank] >= 3) trips.push(rank);
    if (counts[rank] === 4) quad = rank;
  }
  if (quad) return score(7, [quad, ranks.find(rank => rank !== quad)]);
  if (trips.length && pairs.some(rank => rank !== trips[0])) return score(6, [trips[0], pairs.find(rank => rank !== trips[0])]);
  if (flush) return score(5, flush.sort((a, b) => b - a).slice(0, 5));
  const straight = straightHigh(mask);
  if (straight) return score(4, [straight]);
  if (trips.length) return score(3, [trips[0], ...ranks.filter(rank => rank !== trips[0]).slice(0, 2)]);
  if (pairs.length >= 2) return score(2, [pairs[0], pairs[1], ranks.find(rank => rank !== pairs[0] && rank !== pairs[1])]);
  if (pairs.length) return score(1, [pairs[0], ...ranks.filter(rank => rank !== pairs[0]).slice(0, 3)]);
  return score(0, ranks.slice(0, 5));
}
