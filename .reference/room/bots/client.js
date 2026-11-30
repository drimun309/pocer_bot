import WebSocket from 'ws';
import { STRATEGIES } from './catalog.js';

export function connectBot({ url, token, name = 'Baseline', strategy = 'baseline', samples = 256, onStatus = () => {} }) {
  if (!Object.hasOwn(STRATEGIES, strategy)) throw new Error('Unknown strategy');
  if (!Number.isSafeInteger(samples) || samples < 16 || samples > 4096) throw new Error('Samples must be from 16 to 4096');
  let socket, retry, closed = false;
  function connect() {
    if (closed) return;
    socket = new WebSocket(url, { headers: { Authorization: `Bearer ${token}` } });
    socket.on('open', () => { onStatus('connected'); socket.send(JSON.stringify({ type: 'hello', name, strategy, samples: strategy === 'baseline' ? null : samples })); });
    socket.on('message', raw => {
      let message;
      try { message = JSON.parse(raw.toString()); } catch { return; }
      if (message.type !== 'action.request') return;
      let action;
      try { action = strategy === 'baseline' ? STRATEGIES.baseline(message.state) : STRATEGIES[strategy](message.state, { samples }); }
      catch { onStatus('strategy_error'); return; }
      if (socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ type: 'action.submit', requestId: message.requestId, action }));
    });
    socket.on('error', () => onStatus('error'));
    socket.on('close', () => { onStatus('disconnected'); if (!closed) retry = setTimeout(connect, 1500); });
  }
  connect();
  return { close() { closed = true; clearTimeout(retry); socket?.close(); } };
}
