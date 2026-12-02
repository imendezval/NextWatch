/* Sync layer: API helper plus the offline-tolerant event queue (contract section 6).
   Every swipe becomes an event with a client UUID, goes into the FIFO queue in
   localStorage, and is flushed in order through POST /events. */
'use strict';

const Sync = (() => {
  const QKEY = 'nextwatch.queue';
  const UKEY = 'nextwatch.user';
  const BACKOFF = [2000, 5000, 15000, 30000];
  const BATCH = 50;

  const read = (k, dflt) => { try { const v = JSON.parse(localStorage.getItem(k)); return v == null ? dflt : v; } catch (e) { return dflt; } };
  const write = (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* storage blocked: keep going in memory */ } };

  let mem = read(QKEY, []);        // the queue, mirrored in memory
  if (!Array.isArray(mem)) mem = [];
  let failed = false;              // last flush attempt hit a network/5xx error
  let running = null;              // promise of the flush in progress
  let again = false;               // something was enqueued while flushing
  let retryTimer = null;
  let attempt = 0;
  const listeners = [];

  const save = () => write(QKEY, mem);
  const notify = () => listeners.forEach(f => { try { f(); } catch (e) { console.error(e); } });
  const currentUser = () => read(UKEY, null);

  function uuid() {
    if (crypto.randomUUID) return crypto.randomUUID();
    // insecure contexts (plain http on a LAN address) have no randomUUID
    const b = crypto.getRandomValues(new Uint8Array(16));
    b[6] = (b[6] & 15) | 64; b[8] = (b[8] & 63) | 128;
    const h = [...b].map(x => x.toString(16).padStart(2, '0')).join('');
    return `${h.slice(0, 8)}-${h.slice(8, 12)}-${h.slice(12, 16)}-${h.slice(16, 20)}-${h.slice(20)}`;
  }

  class ApiError extends Error {
    constructor(status, body) { super('HTTP ' + status); this.status = status; this.body = body; }
  }

  /* JSON fetch; sends X-User-Id (the explicit userId, else the stored user). */
  async function api(path, { method = 'GET', body, userId } = {}) {
    const headers = {};
    const uid = userId ?? currentUser()?.user_id;
    if (uid != null) headers['X-User-Id'] = String(uid);
    if (body !== undefined) headers['Content-Type'] = 'application/json';
    const res = await fetch(path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
    let data = null;
    try { data = await res.json(); } catch (e) { /* empty body */ }
    if (!res.ok) throw new ApiError(res.status, data);
    return data;
  }

  /* ---- queue ---- */
  function enqueue(ev) {
    const u = currentUser();
    mem.push({ ...ev, user_id: u ? u.user_id : null });
    save(); notify();
    schedule(100);
  }

  const forUser = uid => mem.filter(e => e.user_id === uid);
  const size = () => mem.length;

  /* Movie ids with a pending, not-yet-undone, non-undo event for this user. */
  function pendingMovieIds(uid = currentUser()?.user_id) {
    const mine = forUser(uid);
    const undone = new Set(mine.filter(e => e.action === 'undo').map(e => e.supersedes_event_id));
    return new Set(mine.filter(e => e.action !== 'undo' && !undone.has(e.event_id)).map(e => e.movie_id));
  }
  const pendingEvents = (uid = currentUser()?.user_id) => forUser(uid);

  function schedule(ms) {
    clearTimeout(retryTimer);
    retryTimer = setTimeout(flush, ms);
  }

  async function runFlush() {
    do {
      again = false;
      while (mem.length) {
        const uid = mem[0].user_id;
        const batch = [];
        for (const e of mem) { if (e.user_id !== uid || batch.length >= BATCH) break; batch.push(e); }
        const events = batch.map(({ user_id, ...ev }) => ev);   // eslint-disable-line no-unused-vars
        let res;
        try {
          if (uid == null) throw new ApiError(401, null);
          res = await api('/events', { method: 'POST', body: { events }, userId: uid });
        } catch (err) {
          const st = err instanceof ApiError ? err.status : 0;
          if (st >= 400 && st < 500 && st !== 408 && st !== 429) {
            // the server will never accept this batch: drop it rather than block the queue forever
            console.warn('Dropping unsendable events', st, events);
            const gone = new Set(batch.map(e => e.event_id));
            mem = mem.filter(e => !gone.has(e.event_id));
            save(); notify();
            continue;
          }
          failed = true; notify();
          attempt += 1;
          schedule(BACKOFF[Math.min(attempt - 1, BACKOFF.length - 1)]);
          return false;
        }
        (res.rejected || []).forEach(r => console.warn('Event rejected', r.event_id, r.reason));
        const done = new Set([...(res.accepted || []), ...(res.duplicates || []), ...(res.rejected || []).map(r => r.event_id)]);
        const before = mem.length;
        mem = mem.filter(e => !done.has(e.event_id));
        if (mem.length === before) {   // server answered but acknowledged nothing: treat as a failure
          failed = true; notify();
          attempt += 1;
          schedule(BACKOFF[Math.min(attempt - 1, BACKOFF.length - 1)]);
          return false;
        }
        save();
      }
      failed = false; attempt = 0; notify();
    } while (again);
    return true;
  }

  /* Try to send everything now. Resolves true when the queue is empty. */
  function flush() {
    clearTimeout(retryTimer);
    if (running) { again = true; return running; }
    if (!mem.length) { if (failed) { failed = false; notify(); } return Promise.resolve(true); }
    running = runFlush().finally(() => { running = null; });
    return running;
  }

  window.addEventListener('online', () => { attempt = 0; if (mem.length) flush(); });
  if (mem.length) setTimeout(flush, 0);

  return {
    uuid, api, ApiError, enqueue, flush, size, pendingMovieIds, pendingEvents,
    unsyncedCount: () => (failed ? mem.length : 0),
    onChange: f => listeners.push(f),
  };
})();
