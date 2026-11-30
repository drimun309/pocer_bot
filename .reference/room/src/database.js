import pg from 'pg';
import { readFile } from 'node:fs/promises';

export async function databaseConfig(overrides = {}) {
  const config = { max: 10, connectionTimeoutMillis: 5000, idleTimeoutMillis: 30000, statement_timeout: 10000, ...overrides };
  if (!config.connectionString && process.env.DATABASE_URL) config.connectionString = process.env.DATABASE_URL;
  if (!config.password && process.env.PGPASSWORD_FILE) config.password = (await readFile(process.env.PGPASSWORD_FILE, 'utf8')).trim();
  return config;
}

export async function openDatabase(config) {
  const pool = new pg.Pool(await databaseConfig(config));
  // Idle connection failures must not crash Node with an unhandled error event.
  pool.on('error', () => console.error('PostgreSQL: idle connection lost'));
  return pool;
}

export async function transaction(pool, fn) {
  const client = await pool.connect();
  try { await client.query('BEGIN'); const result = await fn(client); await client.query('COMMIT'); return result; }
  catch (error) { await client.query('ROLLBACK').catch(() => {}); throw error; }
  finally { client.release(); }
}

export async function migrate(pool) {
  await transaction(pool, async client => {
    await client.query("SELECT pg_advisory_xact_lock(hashtext(current_database()), hashtext(current_schema() || ':migrations'))");
    await client.query('CREATE TABLE IF NOT EXISTS schema_migrations(version INTEGER PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())');
    const { rows } = await client.query('SELECT version FROM schema_migrations');
    const migrations = ['001-platform.sql', '002-admin-tables.sql', '003-full-matches.sql', '004-table-settings.sql', '005-continuous-games.sql'];
    if (rows.some(row => row.version > migrations.length)) throw new Error('Database schema is newer than this application');
    for (const [index, file] of migrations.entries()) if (!rows.some(row => row.version === index + 1)) {
      await client.query(await readFile(new URL('../migrations/' + file, import.meta.url), 'utf8'));
      await client.query('INSERT INTO schema_migrations(version) VALUES($1)', [index + 1]);
    }
  });
}
