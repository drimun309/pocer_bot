export class ControlError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

export function createTurnController({ initialMode, canAct, legalAction, decide, send, changed, reportError }) {
  let mode = initialMode;
  let current = null;
  let nextId = 0;
  let deadline;

  function canSubmit(turn) {
    return current === turn && turn.phase === 'pending' &&
      canAct(turn.connection) && Date.now() < turn.message.expiresAt;
  }

  function submit(turn, result) {
    turn.phase = 'sent';
    turn.action = result.action;
    clearTimeout(deadline);
    send(turn.message, turn.connection, result, turn.started);
    changed();
  }

  async function playAutomatically(turn) {
    if (mode !== 'automatic' || !canSubmit(turn)) return;
    try {
      turn.decision ??= Promise.resolve().then(() => decide(turn.message));
      const result = await turn.decision;
      if (mode === 'automatic' && canSubmit(turn)) submit(turn, result);
    } catch (error) {
      reportError(error);
    }
  }

  return {
    request(message, connection) {
      if (!canAct(connection)) return;
      if (current?.connection === connection && current.message.requestId === message.requestId) return;
      clearTimeout(deadline);
      const started = Date.now();
      const turn = { id: ++nextId, message, connection, started, phase: 'pending' };
      current = turn;
      const remaining = message.expiresAt - started;
      if (remaining <= 0) {
        turn.phase = 'expired';
      } else {
        deadline = setTimeout(() => {
          if (current !== turn || turn.phase !== 'pending') return;
          turn.phase = 'expired';
          changed();
        }, remaining);
        deadline.unref();
      }
      changed();
      void playAutomatically(turn);
    },
    setMode(value) {
      if (value !== 'automatic' && value !== 'manual') {
        throw new ControlError(400, 'Неизвестный режим игры.');
      }
      if (mode === value) return;
      mode = value;
      changed();
      if (current) void playAutomatically(current);
    },
    playManually(turnId, input) {
      if (mode !== 'manual') throw new ControlError(409, 'Включите ручной режим.');
      if (!current || current.id !== turnId || !canSubmit(current)) {
        throw new ControlError(409, 'Этот ход уже закрыт или истёк срок ответа.');
      }
      const action = input?.kind === 'raise_to'
        ? { kind: input.kind, amount: input.amount }
        : { kind: input?.kind };
      if (!legalAction(action, current.message.state.legal)) {
        throw new ControlError(400, 'Действие недоступно или сумма рейза вне допустимых границ.');
      }
      submit(current, { action, mode: 'manual' });
    },
    acknowledge(message, connection) {
      if (current?.connection !== connection || current.message.requestId !== message.requestId || current.phase !== 'sent') return;
      current.phase = message.type === 'action.received' ? 'received' : 'rejected';
      current.reason = message.reason;
      changed();
    },
    clear() {
      clearTimeout(deadline);
      current = null;
      changed();
    },
    snapshot() {
      return {
        mode,
        turn: current && {
          id: current.id,
          phase: current.phase,
          action: current.action,
          reason: current.reason,
          startedAt: current.started,
          expiresAt: current.message.expiresAt,
          state: current.message.state,
        },
      };
    },
  };
}
