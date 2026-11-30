import { createHash } from 'node:crypto';
import { isIP } from 'node:net';
import { problem } from './store.js';

export function createRateLimiter({ trustProxy = process.env.TRUST_PROXY === '1' } = {}) {
  const rates = new Map();
  return {
    async limit(req) {
      // Only enable TRUST_PROXY when the app is reachable solely through the trusted proxy.
      const forwarded = req.headers['x-forwarded-for']?.split(',').at(-1)?.trim();
      const ip = trustProxy && forwarded && isIP(forwarded) ? forwarded : req.socket.remoteAddress;
      const key = 'room:auth:' + createHash('sha256').update(ip || 'unknown').digest('hex');
      const now = Date.now();
      for (const [id, row] of rates) if (row.until <= now) rates.delete(id);
      if (!rates.has(key) && rates.size >= 10000) throw problem(429, 'Too many requests', 'rate_limited');
      const row = rates.get(key) || { attempts: 0, until: now + 900000 };
      const attempts = ++row.attempts; rates.set(key, row);
      if (attempts > 20) throw problem(429, 'Слишком много попыток входа. Повторите позже.', 'rate_limited');
    },
  };
}
