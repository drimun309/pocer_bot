export const DEFAULT_SETTINGS = Object.freeze({ actionTimeoutMs: 10000, maxPlayers: 2, startingStack: 10000, smallBlind: 50, bigBlind: 100, continuous: false });

export function tableSettings(input = {}) {
  const invalid = () => { throw Object.assign(new Error('Параметры стола: 2 игрока, ход 1–120 с, стек 100–1 000 000; 1 ≤ малый блайнд ≤ большой блайнд < стек.'), { status: 400, code: 'table_settings' }); };
  if (!input || typeof input !== 'object' || Array.isArray(input) || Object.keys(input).some(key => !Object.hasOwn(DEFAULT_SETTINGS, key))) invalid();
  const value = { ...DEFAULT_SETTINGS, ...input };
  if (typeof value.continuous !== 'boolean' || !Object.entries(value).filter(([key]) => key !== 'continuous').every(([,number]) => Number.isSafeInteger(number)) || value.maxPlayers !== 2 || value.actionTimeoutMs < 1000 || value.actionTimeoutMs > 120000 || value.startingStack < 100 || value.startingStack > 1000000 || value.smallBlind < 1 || value.bigBlind < value.smallBlind || value.bigBlind >= value.startingStack) invalid();
  return value;
}
