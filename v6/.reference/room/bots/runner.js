import { connectBot } from './client.js';

const args = process.argv.slice(2);
const get = (key, fallback) => args.includes(key) ? args[args.indexOf(key) + 1] : fallback;
const token = process.env.BOT_TOKEN;
if (!token) {
  console.error('Set BOT_TOKEN to the seat token printed by the server. Optional: --url ws://127.0.0.1:3000/ws/bot --name "My bot"');
  process.exit(1);
}
const strategy = get('--strategy', 'baseline');
const bot = connectBot({ url: get('--url', 'ws://127.0.0.1:3000/ws/bot'), token, strategy, samples: Number(get('--samples', '256')), name: get('--name', strategy === 'monte-carlo' ? 'Monte Carlo' : 'Baseline · external'), onStatus: status => console.log(new Date().toISOString(), status) });
for (const signal of ['SIGINT', 'SIGTERM']) process.on(signal, () => { bot.close(); process.exit(0); });
