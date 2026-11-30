import { SYSTEM_BOTS } from '../bots/catalog.js';
import { openDatabase, migrate, transaction } from './database.js';
import { randomBytes, randomUUID, createHash, scrypt, timingSafeEqual } from 'node:crypto';
import { promisify } from 'node:util';
import { tableSettings } from './table-settings.js';

const derive = promisify(scrypt);
const digest = value => createHash('sha256').update(value).digest('hex');
const secret = prefix => `${prefix}${randomBytes(32).toString('base64url')}`;
const passwordOptions = { N: 131072, r: 8, p: 1, maxmem: 256 * 1024 * 1024 };
let activeHashes = 0;
async function passwordKey(password, salt) {
  if (activeHashes >= 2) throw problem(429, 'Слишком много запросов. Попробуйте чуть позже.', 'busy');
  activeHashes++;
  try { return await derive(password, salt, 64, passwordOptions); } finally { activeHashes--; }
}
export async function passwordRecord(password, minimum = 12) {
  if (typeof password !== 'string' || password.length < minimum || password.length > 128) throw problem(400, `Пароль должен содержать от ${minimum} до 128 символов.`);
  const salt = randomBytes(24).toString('hex');
  return { salt, hash: (await passwordKey(password, salt)).toString('hex') };
}
export function problem(status, message, code = 'invalid_request') { return Object.assign(new Error(message), { status, code }); }


export class Store {
  static async open(config = {}) {
    const store = new Store();
    store.db = await openDatabase(config);
    try {
      // A dedicated connection owns this arena until shutdown. Game state belongs to a single process.
      store.lease = await store.db.connect();
      const { rows } = await store.lease.query("SELECT pg_try_advisory_lock(hashtext(current_database()), hashtext(current_schema() || ':arena')) AS acquired");
      if (!rows[0].acquired) throw new Error('Another arena process already owns this database schema');
      store.lease.on('error', () => { store.leaseLost = true; store.onLeaseLost?.(); });
      await migrate(store.db);
      store.schema = (await store.lease.query('SELECT current_schema() AS name')).rows[0].name;
      store.lease.on('notification', message => {
        try { const event = JSON.parse(message.payload); if (event.schema === store.schema) store.onSessionRevoked?.(event.key); } catch {}
      });
      await store.lease.query('LISTEN pokerroom_session_revoked');
      await store.db.query('INSERT INTO users(id,email,display_name,password_hash,salt,is_system,created_at) VALUES($1,$2,$3,$4,$5,$6,$7) ON CONFLICT DO NOTHING', ['house', 'house@internal.invalid', 'Pokerroom', 'locked', 'locked', 1, new Date().toISOString()]);
      await store.db.query('DELETE FROM sessions WHERE expires_at < $1', [Date.now()]);
      return store;
    } catch (error) { if (store.lease) store.lease.release(true); await store.db.end(); throw error; }
  }
  transaction(fn) { return transaction(this.db, fn); }
  async one(sql, values = [], client = this.db) { return (await client.query(sql, values)).rows[0]; }

  safeUser(row) { return row ? { id: row.id, email: row.email, displayName: row.display_name, role: row.role } : null; }
  safeBot(row) { return { id: row.id, ownerId: row.owner_id, name: row.name, strategy: row.strategy, tokenPrefix: row.token_prefix, system: Boolean(row.is_system), createdAt: row.created_at }; }

  async register({ email, displayName, password }) {
    email = typeof email === 'string' ? email.trim().toLowerCase() : '';
    displayName = typeof displayName === 'string' ? displayName.trim() : '';
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email) || email.length > 254) throw problem(400, 'Укажите корректный email.');
    if (displayName.length < 2 || displayName.length > 40 || /[\x00-\x1f\x7f]/.test(displayName)) throw problem(400, 'Имя должно содержать от 2 до 40 символов.');
    if (typeof password !== 'string' || password.length < 12 || password.length > 128) throw problem(400, 'Пароль должен содержать от 12 до 128 символов.');
    if (await this.one('SELECT id FROM users WHERE email=$1', [email])) throw problem(409, 'Этот email уже зарегистрирован.', 'email_exists');
    const { salt, hash } = await passwordRecord(password), id = randomUUID();
    try { await this.db.query('INSERT INTO users(id,email,display_name,password_hash,salt,is_system,created_at) VALUES($1,$2,$3,$4,$5,$6,$7)', [id, email, displayName, hash, salt, 0, new Date().toISOString()]); }
    catch (error) { if (error.code === '23505') throw problem(409, 'Этот email уже зарегистрирован.', 'email_exists'); throw error; }
    return this.safeUser(await this.one('SELECT * FROM users WHERE id=$1', [id]));
  }

  async login({ email, password }) {
    if (typeof email !== 'string' || typeof password !== 'string' || email.length > 254 || password.length > 128) throw problem(401, 'Неверный email или пароль.', 'bad_credentials');
    const row = await this.one('SELECT * FROM users WHERE email=$1 AND is_system=0', [email.trim().toLowerCase()]);
    const key = await passwordKey(password, row?.salt ?? 'pokerroom-dummy-salt-v1');
    const expected = row ? Buffer.from(row.password_hash, 'hex') : Buffer.alloc(64);
    if (!timingSafeEqual(key, expected) || !row) throw problem(401, 'Неверный email или пароль.', 'bad_credentials');
    return this.safeUser(row);
  }

  async createSession(userId) {
    const token = secret('sess_'), csrf = secret('csrf_'), expiresAt = Date.now() + 7 * 86400000;
    await this.db.query('INSERT INTO sessions VALUES($1,$2,$3,$4)', [digest(token), userId, csrf, expiresAt]);
    return { token, csrf, expiresAt };
  }
  async session(token) {
    if (!token || token.length > 256) return null;
    const row = await this.one('SELECT u.*,s.csrf,s.expires_at FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token_hash=$1 AND s.expires_at>$2 AND u.is_system=0', [digest(token), Date.now()]);
    return row ? { user: this.safeUser(row), csrf: row.csrf, key: digest(token), expiresAt: Number(row.expires_at) } : null;
  }
  async logout(token) { if (token) { const key = digest(token); await this.db.query('DELETE FROM sessions WHERE token_hash=$1', [key]); this.onSessionRevoked?.(key); } }

  async seedHouseBots() {
    const result = [];
    for (const definition of SYSTEM_BOTS) {
      const { id, name, strategy, samples } = definition, token = secret('bot_');
      await this.db.query('INSERT INTO bots VALUES($1,$2,$3,$4,$5,$6,$7,$8) ON CONFLICT(id) DO UPDATE SET token_hash=excluded.token_hash,token_prefix=excluded.token_prefix', [id, 'house', name, strategy, digest(token), token.slice(0, 12), 1, new Date().toISOString()]);
      result.push({ id, name, strategy, samples, token });
    }
    return result;
  }
  async createBot(ownerId, { name, strategy = 'external' }) {
    name = typeof name === 'string' ? name.trim() : '';
    if (name.length < 2 || name.length > 32 || /[\x00-\x1f\x7f]/.test(name)) throw problem(400, 'Название бота: от 2 до 32 символов.');
    if (!['external', 'baseline', 'monte-carlo', 'rock', 'pressure'].includes(strategy)) throw problem(400, 'Неизвестная стратегия.');
    return this.transaction(async client => {
      await client.query('SELECT id FROM users WHERE id=$1 FOR UPDATE', [ownerId]);
      if (Number((await this.one('SELECT count(*) AS count FROM bots WHERE owner_id=$1', [ownerId], client)).count) >= 10) throw problem(409, 'В лаборатории доступно до 10 ботов на пользователя.');
      if (await this.one('SELECT id FROM bots WHERE owner_id=$1 AND name=$2', [ownerId, name], client)) throw problem(409, 'У вас уже есть бот с таким названием.');
      const id = randomUUID(), token = secret('bot_');
      const row = await this.one('INSERT INTO bots VALUES($1,$2,$3,$4,$5,$6,$7,$8) RETURNING *', [id, ownerId, name, strategy, digest(token), token.slice(0, 12), 0, new Date().toISOString()], client);
      return { bot: this.safeBot(row), token };
    });
  }
  bot(id) { return this.one('SELECT * FROM bots WHERE id=$1', [id]); }
  async botByToken(token) { return typeof token === 'string' && token.length <= 256 ? await this.one('SELECT * FROM bots WHERE token_hash=$1', [digest(token)]) : null; }
  async ownedBot(userId, botId, client = this.db) {
    const bot = await this.one('SELECT * FROM bots WHERE id=$1', [botId], client);
    if (!bot || bot.owner_id !== userId || bot.is_system) throw problem(404, 'Бот не найден.', 'bot_not_found');
    return bot;
  }
  async bots(userId) {
    const { rows } = await this.db.query('SELECT b.*,s.table_id,s.seat FROM bots b LEFT JOIN seats s ON s.bot_id=b.id WHERE b.owner_id=$1 AND b.is_system=0 ORDER BY b.created_at DESC', [userId]);
    return rows.map(row => ({ ...this.safeBot(row), assignment: row.table_id ? { tableId: row.table_id, seat: row.seat } : null }));
  }
  async rotateToken(userId, botId) {
    await this.ownedBot(userId, botId);
    const token = secret('bot_');
    const row = await this.one('UPDATE bots SET token_hash=$1,token_prefix=$2 WHERE id=$3 RETURNING *', [digest(token), token.slice(0, 12), botId]);
    return { bot: this.safeBot(row), token };
  }
  async assignment(botId, client = this.db) {
    return await this.one('SELECT table_id AS "tableId",seat FROM seats WHERE bot_id=$1', [botId], client) ?? null;
  }
  async occupants(tableId) {
    return (await this.db.query('SELECT s.seat,b.*,u.display_name AS owner_name FROM seats s JOIN bots b ON b.id=s.bot_id JOIN users u ON u.id=b.owner_id WHERE s.table_id=$1 ORDER BY s.seat', [tableId])).rows;
  }
  async reserve(userId, tableId, botId, seat) {
    if (![0, 1].includes(seat)) throw problem(400, 'Укажите место 0 или 1.');
    return this.transaction(async client => {
      if (!await this.one('SELECT id FROM tables WHERE id=$1 AND deleted_at IS NULL FOR UPDATE', [tableId], client)) throw problem(404, 'Стол не найден.');
      await client.query('SELECT id FROM bots WHERE id=$1 FOR UPDATE', [botId]);
      await this.ownedBot(userId, botId, client);
      const existing = await this.assignment(botId, client);
      if (existing?.tableId === tableId && existing.seat === seat) return existing;
      if (await this.one('SELECT bot_id FROM seats WHERE table_id=$1 AND owner_id=$2', [tableId, userId], client)) throw problem(409, 'Два бота одного пользователя не могут играть за одним столом.', 'same_owner');
      if (await this.one('SELECT bot_id FROM seats WHERE table_id=$1 AND seat=$2', [tableId, seat], client)) throw problem(409, 'Это место уже занято.', 'seat_taken');
      if (existing) throw problem(409, 'Бот уже зарегистрирован за другим столом. Сначала освободите место.', 'bot_already_seated');
      await client.query('INSERT INTO seats VALUES($1,$2,$3,$4)', [tableId, seat, botId, userId]);
      return { tableId, seat };
    });
  }
  async release(userId, tableId, seat) {
    return this.transaction(async client => {
      if (!await this.one('SELECT id FROM tables WHERE id=$1 AND deleted_at IS NULL FOR UPDATE', [tableId], client)) throw problem(404, 'Стол не найден.');
      const row = await this.one('SELECT * FROM seats WHERE table_id=$1 AND seat=$2', [tableId, seat], client);
      if (!row || row.owner_id !== userId || row.owner_id === 'house') throw problem(403, 'Можно освободить только место своего бота.', 'not_owner');
      await client.query('DELETE FROM seats WHERE table_id=$1 AND seat=$2', [tableId, seat]);
      return row.bot_id;
    });
  }
  async participant(userId, tableId) { return Boolean(await this.one('SELECT 1 FROM seats WHERE table_id=$1 AND owner_id=$2 AND owner_id<>$3', [tableId, userId, 'house'])); }
  async tables(includeDeleted = false) {
    return (await this.db.query(`SELECT * FROM tables ${includeDeleted ? '' : 'WHERE deleted_at IS NULL'} ORDER BY created_at,id`)).rows.map(row => this.safeTable(row));
  }
  safeTable(row) { return { id: row.id, name: row.name, title: row.title, description: row.description, deletedAt: row.deleted_at, settings: { actionTimeoutMs: row.action_timeout_ms, maxPlayers: row.max_players, startingStack: row.starting_stack, smallBlind: row.small_blind, bigBlind: row.big_blind, continuous: row.continuous } }; }
  async systemBots() {
    const { rows } = await this.db.query('SELECT b.*,s.table_id,s.seat FROM bots b LEFT JOIN seats s ON s.bot_id=b.id WHERE b.is_system=1 ORDER BY b.name');
    return rows.map(row => ({ ...this.safeBot(row), ...SYSTEM_BOTS.find(b => b.id === row.id), assignment: row.table_id ? { tableId: row.table_id, seat: row.seat } : null }));
  }
  async adminBots() {
    const { rows } = await this.db.query('SELECT b.*,u.display_name AS owner_name,s.table_id,s.seat FROM bots b JOIN users u ON u.id=b.owner_id LEFT JOIN seats s ON s.bot_id=b.id ORDER BY b.is_system DESC,b.name,b.id');
    return rows.map(row => ({ ...this.safeBot(row), ...SYSTEM_BOTS.find(b => b.id === row.id), ownerName: row.owner_name, description: SYSTEM_BOTS.find(b => b.id === row.id)?.description ?? 'Бот участника, подключается собственным процессом.', assignment: row.table_id ? { tableId: row.table_id, seat: row.seat } : null }));
  }
  async runtime(tableId) { return (await this.one('SELECT snapshot FROM table_runtime WHERE table_id=$1', [tableId]))?.snapshot ?? null; }
  async saveRuntime(tableId, snapshot, client = this.db) {
    await client.query('INSERT INTO table_runtime(table_id,snapshot) SELECT id,$2::jsonb FROM tables WHERE id=$1 AND deleted_at IS NULL ON CONFLICT(table_id) DO UPDATE SET snapshot=excluded.snapshot,updated_at=now()', [tableId, snapshot]);
  }
  async finishHand(tableId, record, snapshot) {
    await this.transaction(async client => {
      await client.query('INSERT INTO hands(table_id,record,match_id,hand_number) VALUES($1,$2,$3,$4) ON CONFLICT(match_id,hand_number) WHERE match_id IS NOT NULL DO NOTHING', [tableId, record, record.matchId, record.number]);
      await this.saveRuntime(tableId, snapshot, client);
    });
  }
  async assignLineup(actorId, tableId, botIds) {
    if (!Array.isArray(botIds) || botIds.length !== 2 || botIds.some(id => id !== null && (typeof id !== 'string' || !id.length))) throw problem(400, 'Выберите ботов для двух мест.');
    const ids = botIds.filter(Boolean);
    if (new Set(ids).size !== ids.length) throw problem(409, 'Один бот не может занять оба места.', 'duplicate_bot');
    return this.adminTransaction(actorId, async client => {
      const bots = (await client.query('SELECT id,owner_id,is_system FROM bots WHERE id=ANY($1::text[])', [ids])).rows;
      if (bots.length !== ids.length) throw problem(404, 'Бот не найден.');
      if (bots.length === 2 && bots[0].owner_id === bots[1].owner_id && !bots.every(b => b.is_system)) throw problem(409, 'Два пользовательских бота одного владельца не могут играть за одним столом.', 'same_owner');
      const assignments = (await client.query('SELECT table_id FROM seats WHERE bot_id=ANY($1::text[])', [ids])).rows;
      const tableIds = [...new Set([tableId, ...assignments.map(a => a.table_id)])].sort();
      const tables = (await client.query('SELECT id FROM tables WHERE id=ANY($1::text[]) AND deleted_at IS NULL ORDER BY id FOR UPDATE', [tableIds])).rows;
      if (!tables.some(t => t.id === tableId)) throw problem(404, 'Стол не найден.');
      const active = await this.one("SELECT table_id FROM table_runtime WHERE table_id=ANY($1::text[]) AND snapshot->>'status' IN ('running','waiting','paused')", [tableIds], client);
      if (active) throw problem(409, 'Сначала остановите матч за текущим или прежним столом выбранного бота.', 'match_in_progress');
      const previous = (await client.query('SELECT * FROM seats WHERE table_id=ANY($1::text[]) ORDER BY table_id,seat', [tableIds])).rows;
      if ([0, 1].every(seat => (previous.find(p => p.table_id === tableId && p.seat === seat)?.bot_id ?? null) === botIds[seat])) return { changed: false, tableIds: [], botIds: [] };
      await client.query('SELECT id FROM bots WHERE id=ANY($1::text[]) ORDER BY id FOR UPDATE', [ids]);
      await client.query('DELETE FROM seats WHERE table_id=$1 OR bot_id=ANY($2::text[])', [tableId, ids]);
      for (const seat of [0, 1]) if (botIds[seat]) await client.query('INSERT INTO seats VALUES($1,$2,$3,$4)', [tableId, seat, botIds[seat], bots.find(b => b.id === botIds[seat]).owner_id]);
      await this.audit(client, actorId, 'table.lineup', tableId, { botIds });
      return { changed: true, tableIds, botIds: [...new Set([...previous.map(p => p.bot_id), ...ids])] };
    });
  }
  async adminTransaction(actorId, fn) {
    return this.transaction(async client => {
      const actor = await this.one('SELECT role FROM users WHERE id=$1 AND is_system=0 FOR SHARE', [actorId], client);
      if (actor?.role !== 'admin') throw problem(403, 'Доступ только администратору.', 'admin_required');
      await client.query("SELECT pg_advisory_xact_lock(hashtext(current_database()), hashtext(current_schema() || ':table-admin'))");
      return fn(client);
    });
  }
  async audit(client, actorId, action, target, details = {}) {
    await client.query('INSERT INTO admin_events(admin_id,action,target,details) VALUES($1,$2,$3,$4)', [actorId, action, target, details]);
  }
  async checkTableLimit(client) {
    if (Number((await this.one('SELECT count(*) AS count FROM tables WHERE deleted_at IS NULL', [], client)).count) >= 50) throw problem(409, 'Доступно до 50 активных столов.', 'table_limit');
  }
  async createTable(actorId, { title, description = '', settings }) {
    const rules = tableSettings(settings);
    title = typeof title === 'string' ? title.trim() : '';
    description = typeof description === 'string' ? description.trim() : '';
    if (title.length < 2 || title.length > 60 || /[\x00-\x1f\x7f]/.test(title)) throw problem(400, 'Название стола: от 2 до 60 символов.');
    if (description.length > 180 || /[\x00-\x1f\x7f]/.test(description)) throw problem(400, 'Описание: до 180 символов без переносов строк.');
    return this.adminTransaction(actorId, async client => {
      await this.checkTableLimit(client);
      const id = 'table-' + randomUUID();
      const table = await this.one('INSERT INTO tables(id,name,title,description,action_timeout_ms,max_players,starting_stack,small_blind,big_blind,continuous) VALUES($1,$2,$2,$3,$4,$5,$6,$7,$8,$9) RETURNING *', [id, title, description || 'Два места для ваших алгоритмов.', rules.actionTimeoutMs, rules.maxPlayers, rules.startingStack, rules.smallBlind, rules.bigBlind, rules.continuous], client);
      await this.audit(client, actorId, 'table.create', id, { settings: rules });
      return this.safeTable(table);
    });
  }
  async updateContinuous(actorId, tableId, data) {
    if (Object.keys(data).length !== 1 || typeof data.continuous !== 'boolean') throw problem(400, 'Укажите continuous: true или false.');
    return this.adminTransaction(actorId, async client => {
      if (!await this.one('SELECT id FROM tables WHERE id=$1 AND deleted_at IS NULL FOR UPDATE', [tableId], client)) throw problem(404, 'Стол не найден.');
      const active = await this.one("SELECT table_id FROM table_runtime WHERE table_id=$1 AND snapshot->>'status' IN ('running','waiting','paused')", [tableId], client);
      if (active) throw problem(409, 'Сначала остановите матч.', 'match_in_progress');
      const row = await this.one('UPDATE tables SET continuous=$2 WHERE id=$1 RETURNING *', [tableId, data.continuous], client);
      await this.audit(client, actorId, 'table.continuous', tableId, data);
      return this.safeTable(row);
    });
  }
  async deleteTable(actorId, tableId) {
    return this.adminTransaction(actorId, async client => {
      if (!await this.one('SELECT id FROM tables WHERE id=$1 AND deleted_at IS NULL FOR UPDATE', [tableId], client)) throw problem(404, 'Стол не найден.');
      const { rows } = await client.query('DELETE FROM seats WHERE table_id=$1 RETURNING bot_id', [tableId]);
      await client.query('DELETE FROM table_runtime WHERE table_id=$1', [tableId]);
      await client.query('UPDATE tables SET deleted_at=now() WHERE id=$1', [tableId]);
      await this.audit(client, actorId, 'table.delete', tableId, { releasedBots: rows.map(r => r.bot_id) });
      return rows.map(row => row.bot_id);
    });
  }
  async restoreTable(actorId, tableId) {
    return this.adminTransaction(actorId, async client => {
      await this.checkTableLimit(client);
      const table = await this.one('UPDATE tables SET deleted_at=NULL WHERE id=$1 AND deleted_at IS NOT NULL RETURNING *', [tableId], client);
      if (!table) throw problem(404, 'Удалённый стол не найден.');
      await this.audit(client, actorId, 'table.restore', tableId);
      return this.safeTable(table);
    });
  }
  async seatSystemBot(actorId, tableId, botId, seat) {
    if (![0, 1].includes(seat)) throw problem(400, 'Укажите место 0 или 1.');
    return this.adminTransaction(actorId, async client => {
      if (!await this.one('SELECT id FROM tables WHERE id=$1 AND deleted_at IS NULL FOR UPDATE', [tableId], client)) throw problem(404, 'Стол не найден.');
      const bot = await this.one('SELECT * FROM bots WHERE id=$1 AND is_system=1 FOR UPDATE', [botId], client);
      if (!bot) throw problem(404, 'Системный бот не найден.');
      const existing = await this.assignment(botId, client);
      if (existing?.tableId === tableId && existing.seat === seat) return existing;
      if (existing) throw problem(409, 'Бот уже за другим столом. Сначала освободите его место.', 'bot_already_seated');
      if (await this.one('SELECT 1 FROM seats WHERE table_id=$1 AND seat=$2', [tableId, seat], client)) throw problem(409, 'Это место уже занято.', 'seat_taken');
      await client.query('INSERT INTO seats VALUES($1,$2,$3,$4)', [tableId, seat, botId, bot.owner_id]);
      await this.audit(client, actorId, 'seat.system', tableId, { botId, seat });
      return { tableId, seat };
    });
  }
  async adminRelease(actorId, tableId, seat) {
    return this.adminTransaction(actorId, async client => {
      if (!await this.one('SELECT id FROM tables WHERE id=$1 AND deleted_at IS NULL FOR UPDATE', [tableId], client)) throw problem(404, 'Стол не найден.');
      const row = await this.one('DELETE FROM seats WHERE table_id=$1 AND seat=$2 RETURNING bot_id', [tableId, seat], client);
      if (!row) throw problem(404, 'Место уже свободно.');
      await this.audit(client, actorId, 'seat.release', tableId, { botId: row.bot_id, seat });
      return row.bot_id;
    });
  }
  async archive(tableId, record) { await this.db.query('INSERT INTO hands(table_id,record) VALUES($1,$2)', [tableId, record]); }
  async health() { if (this.leaseLost) throw new Error('Arena database lease lost'); await this.db.query('SELECT 1'); }
  async close() {
    if (this.lease) { this.lease.release(true); this.lease = null; }
    await this.db.end();
  }
}
