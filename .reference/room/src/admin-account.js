import { randomUUID } from 'node:crypto';
import { transaction } from './database.js';
import { passwordRecord } from './store.js';

// Operator-only provisioning; not exposed by HTTP. Public registration retains its 12-character minimum.
export async function provisionAdmin(db, email, password) {
  email = typeof email === 'string' ? email.trim().toLowerCase() : '';
  if (email.length > 254 || !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) throw new Error('Invalid email');
  const { salt, hash } = await passwordRecord(password, 8);
  return transaction(db, async client => {
    const { rows } = await client.query("INSERT INTO users(id,email,display_name,password_hash,salt,is_system,created_at,role) VALUES($1,$2,'Администратор',$3,$4,0,$5,'admin') ON CONFLICT(email) DO UPDATE SET password_hash=excluded.password_hash,salt=excluded.salt,role='admin' WHERE users.is_system=0 RETURNING id", [randomUUID(), email, hash, salt, new Date().toISOString()]);
    if (!rows.length) throw new Error('Cannot change a system account');
    const id = rows[0].id;
    await client.query('DELETE FROM sessions WHERE user_id=$1', [id]);
    await client.query("INSERT INTO admin_events(admin_id,action,target) VALUES($1,'account.provision',$1)", [id]);
    return id;
  });
}
