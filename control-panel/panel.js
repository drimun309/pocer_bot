const byId = id => document.getElementById(id);
const numbers = new Intl.NumberFormat('ru-RU');
const chips = value => value == null ? '—' : numbers.format(value);
const streetNames = { preflop: 'Префлоп', flop: 'Флоп', turn: 'Тёрн', river: 'Ривер' };
const actionNames = {
  blind: 'Блайнд', check: 'Чек', call: 'Колл', fold: 'Фолд',
  raise: 'Рейз до', raise_to: 'Рейз до', refund: 'Возврат',
};
const suitSymbols = { c: '♣', d: '♦', h: '♥', s: '♠' };
const suitNames = { c: 'трефы', d: 'бубны', h: 'червы', s: 'пики' };
const buttons = [...document.querySelectorAll('[data-action]')];
const amount = byId('raise-amount');
const progress = byId('turn-progress');
const clock = byId('clock');
let snapshot;
let receivedAt = 0;
let panelConnected = false;
let busy = false;

function setText(element, text) {
  if (element.textContent !== text) element.textContent = text;
}

function showCards(container, cards, slots) {
  container.replaceChildren(...Array.from({ length: slots }, (_, index) => {
    const tile = document.createElement('span');
    const card = cards?.[index];
    if (!card || !suitSymbols[card[1]]) {
      tile.className = 'card empty';
      tile.setAttribute('aria-hidden', 'true');
      return tile;
    }
    const [rank, suit] = card;
    tile.className = suit === 'h' || suit === 'd' ? 'card red' : 'card';
    const label = rank === 'T' ? '10' : rank;
    tile.setAttribute('role', 'img');
    tile.setAttribute('aria-label', `${label} ${suitNames[suit]}`);
    const symbol = document.createElement('span');
    symbol.className = 'suit';
    symbol.textContent = suitSymbols[suit];
    tile.append(label, symbol);
    return tile;
  }));
}

function renderTable(state) {
  setText(byId('hand-label'), state ? `Раздача ${state.hand} · ${streetNames[state.street]}` : 'Ожидание раздачи');
  setText(byId('pot'), chips(state?.pot));
  for (const player of ['opponent', 'hero']) {
    setText(byId(`${player}-stack`), chips(state?.[player].stack));
    setText(byId(`${player}-contribution`), `Ставка ${chips(state?.[player].contribution)}`);
  }
  showCards(byId('board'), state?.board, 5);
  showCards(byId('hero-cards'), state?.hero.cards, 2);

  const rows = (state?.history ?? []).map(event => {
    const row = document.createElement('tr');
    const player = event.seat == null ? '—' : event.seat === state.hero.seat ? 'Вы' : 'Соперник';
    for (const cell of [streetNames[event.street] ?? event.street, player, actionNames[event.kind] ?? event.kind, chips(event.amount)]) {
      row.insertCell().textContent = cell;
    }
    return row;
  });
  byId('history-rows').replaceChildren(...rows);
  byId('history').hidden = !rows.length;
  byId('history-empty').hidden = Boolean(rows.length);

  const range = state?.legal.raiseTo;
  amount.value = range?.min ?? '';
  amount.min = range?.min ?? '';
  amount.max = range?.max ?? '';
  setText(byId('raise-limits'), range ? `От ${chips(range.min)} до ${chips(range.max)} фишек` : 'Рейз недоступен.');
}

function updateControls() {
  const turn = snapshot?.turn;
  const isManual = snapshot?.mode === 'manual';
  const remaining = turn?.phase === 'pending'
    ? Math.max(0, turn.expiresAt - snapshot.now - (performance.now() - receivedAt))
    : 0;
  const canPlay = panelConnected && snapshot?.connected && isManual && !busy && remaining > 0;
  const legal = turn?.state.legal;
  for (const mode of ['automatic', 'manual']) {
    const button = byId(mode);
    button.disabled = !panelConnected || busy;
    const pressed = String(snapshot?.mode === mode);
    if (button.getAttribute('aria-pressed') !== pressed) button.setAttribute('aria-pressed', pressed);
  }
  for (const button of buttons) {
    const action = button.dataset.action;
    button.disabled = !canPlay || !legal?.[action];
    if (action === 'call') setText(button, legal?.call ? `Колл ${chips(legal.call)}` : 'Колл');
  }
  amount.disabled = byId('raise-button').disabled = !canPlay || !legal?.raiseTo;
  setText(clock, remaining ? `${Math.ceil(remaining / 1000)} с` : '—');
  progress.value = remaining ? remaining / Math.max(1, turn.expiresAt - turn.startedAt) : 0;

  let status = 'Ожидание запроса от рума.';
  if (turn?.phase === 'pending') {
    status = !remaining ? 'Время на ход истекло.' : isManual ? 'Выберите действие.' : 'Бот выбирает действие.';
  } else if (turn?.phase === 'expired') {
    status = 'Время на ход истекло.';
  } else if (turn?.phase === 'rejected') {
    const reasons = {
      illegal_action: 'действие недоступно',
      request_closed: 'ход уже закрыт',
      deadline_exceeded: 'время истекло',
      bot_not_seated: 'бот не занял место',
    };
    status = `Рум отклонил ход. ${reasons[turn.reason] ?? ''}`.trim();
  } else if (turn?.action) {
    const label = actionNames[turn.action.kind];
    const action = turn.action.amount == null ? label : `${label} ${chips(turn.action.amount)}`;
    status = turn.phase === 'received' ? `${action} — рум принял ход.` : `${action} — ход отправлен.`;
  }
  setText(byId('turn-status'), status);
}

function renderConnection() {
  const connected = panelConnected && snapshot?.connected;
  const label = !panelConnected ? 'Связь с панелью потеряна' : connected ? 'Рум подключён' : 'Ожидание подключения к руму';
  const connection = byId('connection');
  setText(connection, label);
  connection.dataset.online = String(Boolean(connected));
}

async function command(path, body) {
  busy = true;
  const errorLabel = byId('error');
  errorLabel.hidden = true;
  updateControls();
  try {
    const response = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!response.ok) throw new Error((await response.json()).error);
  } catch (error) {
    setText(errorLabel, error instanceof TypeError ? 'Панель не отвечает. Проверьте подключение.' : error.message);
    errorLabel.hidden = false;
  } finally {
    busy = false;
    updateControls();
  }
}

function play(action) {
  const turnId = snapshot?.turn?.id;
  if (!busy && turnId) void command('/action', { turnId, action });
}

for (const mode of ['automatic', 'manual']) {
  byId(mode).addEventListener('click', () => void command('/mode', { mode }));
}
for (const button of buttons) {
  button.addEventListener('click', () => play({ kind: button.dataset.action }));
}
byId('raise-form').addEventListener('submit', event => {
  event.preventDefault();
  play({ kind: 'raise_to', amount: amount.valueAsNumber });
});

renderTable();
const events = new EventSource('/events');
events.onmessage = event => {
  const next = JSON.parse(event.data);
  if (next.turn?.id !== snapshot?.turn?.id) {
    renderTable(next.turn?.state);
    byId('error').hidden = true;
  }
  snapshot = next;
  receivedAt = performance.now();
  panelConnected = true;
  const identity = next.tableId ? `${next.model} · ${next.tableId}` : next.model;
  setText(byId('identity'), identity);
  setText(byId('mode-description'), next.mode === 'manual'
    ? 'Бот отправляет выбранное вами действие.'
    : 'Бот выбирает и отправляет действия сам.');
  renderConnection();
  updateControls();
};
events.onerror = () => {
  panelConnected = false;
  renderConnection();
  updateControls();
};
setInterval(updateControls, 100);
