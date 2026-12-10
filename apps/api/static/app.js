/* NextWatch swipe UI: a port of the "Cornpop" prototype onto the HTTP API.
   Plain JS, no framework, no build. Sync.js (loaded first) owns the API helper and the event queue. */
'use strict';
{
const APP_NAME = 'Cornpop';
// /static/tmdb.svg is TMDB's official "Alt short (blue)" logo, unmodified, from https://www.themoviedb.org/about/logos-attribution.
// TMDB's rules: use an approved logo as-is, keep it less prominent than the app's own logo, and keep this notice next to it.
const TMDB_NOTICE = 'This product uses the TMDB API but is not endorsed or certified by TMDB.';
const OB_FINISH_MIN = 15;     // "I'm done" appears once this many onboarding films are resolved
const DECK_BUFFER = 10;       // keep at least this many cards buffered on Tonight
const UNDO_CAP = 50;

/* ---------- helpers ---------- */
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const $ = s => document.querySelector(s);
const sleep = ms => new Promise(r => setTimeout(r, ms));
const reduced = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
const nowISO = () => new Date().toISOString();
const uuid = Sync.uuid;
const api = Sync.api;
const withTimeout = (p, ms) => Promise.race([p, sleep(ms)]);

/* localStorage with an in-memory fallback (private windows, blocked storage) */
const LS = {
  mem: {},
  get(k, d) { try { const v = JSON.parse(localStorage.getItem(k)); if (v != null) return v; } catch (e) { /* fall through */ } return this.mem[k] ?? d; },
  set(k, v) { this.mem[k] = v; try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* memory only */ } },
  del(k) { delete this.mem[k]; try { localStorage.removeItem(k); } catch (e) { /* ignore */ } },
};
const Me = { get: () => LS.get('nextwatch.user', null), set: u => LS.set('nextwatch.user', u), clear() { LS.del('nextwatch.user'); } };

/* Undo stack: [{event_id, movie_id, card, context}], newest last, capped. */
const Undo = {
  all() { const a = LS.get('nextwatch.undo', []); return Array.isArray(a) ? a : []; },
  push(e) { const a = this.all(); a.push(e); while (a.length > UNDO_CAP) a.shift(); LS.set('nextwatch.undo', a); },
  pop(ctx) {
    const a = this.all();
    for (let i = a.length - 1; i >= 0; i--) if (a[i].context === ctx) { const [e] = a.splice(i, 1); LS.set('nextwatch.undo', a); return e; }
    return null;
  },
  has(ctx) { return this.all().some(e => e.context === ctx); },
  clear(ctx) { LS.set('nextwatch.undo', ctx ? this.all().filter(e => e.context !== ctx) : []); },
};

const ICON = {
  chev: '<svg class="i chev" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5l7 7-7 7"/></svg>',
  x: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>',
  heart: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 20s-7.5-4.6-7.5-10.2A4.2 4.2 0 0 1 12 7.3a4.2 4.2 0 0 1 7.5 2.5C19.5 15.4 12 20 12 20z"/></svg>',
  undo: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 14L4 9l5-5"/><path d="M4 9h10.5a5.5 5.5 0 0 1 0 11H11"/></svg>',
  check: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12.5l4.5 4.5L19 7"/></svg>',
  star: '<svg class="i star" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3.6l2.6 5.4 5.9.8-4.3 4.1 1 5.9L12 17l-5.2 2.8 1-5.9-4.3-4.1 5.9-.8z"/></svg>',
  meh: '<svg class="i" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="9"/><path d="M9 10h.01M15 10h.01M9 15h6"/></svg>',
};

/* ---------- gesture contract (section 1) ---------- */
const META = {
  like: { stamp: 'LIKED', color: 'var(--good)', head: 'Liked', sub: 'seen it', off: 'translate(140%,0) rotate(18deg)', ic: '<path d="M5 12.5l4.5 4.5L19 7" stroke="currentColor"/>' },
  dislike: { stamp: 'NOPE', color: 'var(--bad)', head: "Didn't like", sub: 'seen it', off: 'translate(-140%,0) rotate(-18deg)', ic: '<path d="M6 6l12 12M18 6L6 18" stroke="currentColor"/>' },
  watchlist: { stamp: 'WANT TO SEE', color: 'var(--want)', head: 'Want to see', sub: "haven't seen it", off: 'translate(0,-130%)', ic: '<path d="M12 19V5M6 11l6-6 6 6" stroke="currentColor"/>' },
  not_for_me: { stamp: 'NOT FOR ME', color: 'var(--pass)', head: 'Not for me', sub: "haven't seen it", off: 'translate(0,130%)', ic: '<path d="M12 5v14M6 13l6 6 6-6" stroke="currentColor"/>' },
  meh: { stamp: 'MEH', color: 'var(--pass)', head: 'Meh', sub: 'seen it, so-so', off: 'scale(.8) translate(0,8%)' },
  superstar: { stamp: 'SUPERSTAR', color: 'var(--star)', head: 'Superstar', sub: 'loved it', off: 'translate(140%,0) rotate(18deg)' },
  skip: { stamp: 'SKIP', color: 'var(--pass)', head: 'Skip', sub: '', off: 'scale(.9)' },
};
const FOUR = ['like', 'dislike', 'watchlist', 'not_for_me'];
const RERATE = [...FOUR, 'meh', 'superstar'];                          // actions that may supersede an earlier rating
const ACT_ORDER = ['dislike', 'not_for_me', 'watchlist', 'like'];       // left to right, as in the prototype
const fullLabel = a => `${META[a].head} · ${META[a].sub}`;
const dirOf = (dx, dy, t) => Math.hypot(dx, dy) < t ? null : Math.abs(dx) > Math.abs(dy) ? (dx > 0 ? 'like' : 'dislike') : (dy < 0 ? 'watchlist' : 'not_for_me');

/* ---------- cards and poster art ---------- */
const CARDS = new Map();                                   // movie_id -> card, for image fallbacks
const reg = c => { CARDS.set(c.movie_id, c); return c; };
const fmtRuntime = m => !m ? '' : m < 60 ? `${m}m` : `${Math.floor(m / 60)}h ${String(m % 60).padStart(2, '0')}m`;
const GH = { Horror: 350, 'Science Fiction': 205, Romance: 335, Comedy: 42, Animation: 165, Drama: 255, Crime: 12, Western: 28, Documentary: 140, Fantasy: 280, Action: 6, Thriller: 222, Music: 305, War: 80, Mystery: 235, Adventure: 185, Family: 120, History: 35 };
const hash = s => { let h = 2166136261; for (const ch of s) h = Math.imul(h ^ ch.charCodeAt(0), 16777619); return h >>> 0; };
let artN = 0;
/* Generated poster, used when a film has no poster or the image fails to load. */
function art(m) {
  const title = m.title || '?', g0 = (m.genres || [])[0];
  const h = hash(title), b = ((GH[g0] ?? h % 360) + (h % 30) - 15 + 360) % 360;
  const c1 = `hsl(${b} 65% 16%)`, c2 = `hsl(${(b + 30 + h % 40) % 360} 78% 46%)`, c3 = `hsl(${(b + 170) % 360} 90% 72%)`, c4 = `hsl(${b} 70% 30%)`;
  const id = 'g' + (artN++);
  let mo = '';
  switch (h % 5) {
    case 0: mo = `<circle cx="150" cy="170" r="112" fill="${c2}"/>${[0, 1, 2, 3, 4].map(i => `<rect x="0" y="${200 + i * 20}" width="300" height="${4 + i * 2}" fill="${c1}"/>`).join('')}`; break;
    case 1: mo = [...Array(7)].map((_, i) => `<circle cx="${80 + h % 140}" cy="150" r="${30 + i * 28}" fill="none" stroke="${i % 2 ? c3 : c2}" stroke-width="${i % 2 ? 2 : 9}" opacity="${.9 - i * .1}"/>`).join(''); break;
    case 2: mo = [0, 1, 2, 3].map(i => `<polygon points="${-60 + i * 90},450 ${40 + i * 90},450 ${260 + i * 90},0 ${160 + i * 90},0" fill="${i % 2 ? c2 : c4}" opacity=".85"/>`).join('') + `<circle cx="230" cy="80" r="26" fill="${c3}"/>`; break;
    case 3: mo = `<circle cx="${70 + h % 160}" cy="100" r="36" fill="${c3}"/><polygon points="0,330 90,190 170,290 230,210 300,300 300,450 0,450" fill="${c4}"/><polygon points="0,380 120,260 210,350 300,280 300,450 0,450" fill="${c2}" opacity=".9"/>`; break;
    default: mo = [...Array(48)].map((_, i) => `<circle cx="${30 + (i % 8) * 34}" cy="${40 + Math.floor(i / 8) * 34}" r="${i === h % 48 ? 14 : 4}" fill="${i === h % 48 ? c3 : c2}"/>`).join('') + `<rect x="0" y="250" width="300" height="12" fill="${c2}"/>`;
  }
  return `<svg viewBox="0 0 300 450" preserveAspectRatio="xMidYMid slice" aria-hidden="true"><defs><linearGradient id="${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${c4}"/><stop offset="1" stop-color="${c1}"/></linearGradient><linearGradient id="${id}f" x1="0" y1="0" x2="0" y2="1"><stop offset=".45" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity=".75"/></linearGradient></defs><rect width="300" height="450" fill="url(#${id})"/>${mo}<rect width="300" height="450" fill="url(#${id}f)"/></svg>`;
}
const tsize = t => t.length < 10 ? 'clamp(30px,13cqw,58px)' : t.length < 18 ? 'clamp(26px,10cqw,46px)' : t.length < 30 ? 'clamp(22px,8cqw,36px)' : 'clamp(19px,6.4cqw,28px)';
const thumbHTML = c => `<span class="th">${c.poster_url ? `<img src="${esc(c.poster_url)}" alt="" loading="lazy" draggable="false" data-mid="${c.movie_id}" data-kind="thumb">` : art(c)}</span>`;
const metaLine = c => [c.year, fmtRuntime(c.runtime)].filter(Boolean).join(' · ');

function frontHTML(c, usePoster) {
  const gen = (c.genres || []).slice(0, 3);
  if (usePoster && c.poster_url) {
    return `<img class="poster" src="${esc(c.poster_url)}" alt="" draggable="false" data-mid="${c.movie_id}" data-kind="front">
      <div class="pcap"><b>${esc(c.title)}</b><span>${esc([metaLine(c), gen.join(', ')].filter(Boolean).join(' · '))}</span>${c.director ? `<span>Dir. ${esc(c.director)}</span>` : ''}</div>`;
  }
  return `${art(c)}<div class="ptitle" style="font-size:${tsize(c.title || '')}">${esc(c.title)}</div>
    <div class="pgen">${esc(gen.join(' · '))}</div>
    <div class="pmeta"><span>${esc(metaLine(c))}</span><span>${esc(c.director || '')}</span></div>`;
}
/* Any poster that fails to load gets the generated art instead. Error events do not bubble, hence capture. */
document.addEventListener('error', e => {
  const t = e.target;
  if (!(t instanceof HTMLImageElement) || !t.dataset.mid) return;
  const c = CARDS.get(+t.dataset.mid);
  if (!c) return;
  if (t.dataset.kind === 'front') { const f = t.closest('.front'); if (f) f.innerHTML = frontHTML(c, false); }
  else if (t.parentElement) t.parentElement.innerHTML = art(c);
}, true);

function backHTML(c) {
  const gen = (c.genres || []).slice(0, 3).join(', ');
  return `<h3>${esc(c.title)}</h3><div class="gen">${esc([metaLine(c), gen].filter(Boolean).join(' · '))}</div>
    <p class="syn">${esc(c.overview || 'No synopsis available.')}</p>
    <dl class="cr"><dt>Director</dt><dd>${esc(c.director || 'Unknown')}</dd><dt>Cast</dt><dd>${esc((c.cast || []).slice(0, 3).join(', ') || 'Unknown')}</dd></dl>
    <div class="rate"><div class="label">Your rating</div><div class="rgrid">${ACT_ORDER.slice().reverse().map(a =>
      `<button class="rb ${a}" data-act="${a}" data-testid="back-${a}" aria-label="${esc(fullLabel(a))}">${esc(META[a].head)}<small>${esc(META[a].sub)}</small></button>`).join('')}</div></div>`;
}
function cardHTML(c) {
  return `<div class="card" tabindex="0" data-testid="card" data-movie-id="${c.movie_id}" aria-label="${esc(c.title)}${c.year ? ', ' + c.year : ''}. Double-tap or press space for details.">
    <div class="stamp" aria-hidden="true"></div><div class="inner">
    <div class="face front">${frontHTML(c, true)}</div>
    <div class="face back" inert>${backHTML(c)}</div></div>
    <button class="starbtn" data-act="superstar" data-testid="act-superstar" aria-label="Superstar: loved it">${ICON.star}</button></div>`;
}

/* ---------- toast, screens, unsynced pill ---------- */
let tt;
function toast(t) { const el = $('#toast'); el.textContent = t; el.classList.add('on'); clearTimeout(tt); tt = setTimeout(() => el.classList.remove('on'), 1700); }
let active = null;            // the deck that owns the keyboard
function go(id) {
  document.querySelectorAll('.screen').forEach(s => s.classList.toggle('on', s.id === id));
  if (id !== 'onboard' && id !== 'home') active = null;
}
function renderUnsynced() {
  const n = Sync.unsyncedCount(), el = $('#unsynced');
  el.hidden = !n;
  el.textContent = n ? `Unsynced (${n})` : '';
}
Sync.onChange(renderUnsynced);

/* ---------- the swipe deck (shared by onboarding and Tonight) ---------- */
const topBtns = {
  undo: `<button class="ib" data-undo data-testid="undo" aria-label="Undo last swipe">${ICON.undo}</button>`,
  heart: `<button class="ib hrt" data-heart data-testid="heart" aria-label="Want to see: save to watchlist">${ICON.heart}</button>`,
};
const LEGEND = `<div class="hint"><span><b style="color:var(--good)">→</b> Liked · <span class="nw">seen it</span></span><span><b style="color:var(--bad)">←</b> Didn't like · <span class="nw">seen it</span></span><span><b style="color:var(--want)">↑</b> Want to see · <span class="nw">haven't seen it</span></span><span><b style="color:var(--pass)">↓</b> Not for me · <span class="nw">haven't seen it</span></span><span><b style="color:var(--star)">${ICON.star}</b> Superstar · <span class="nw">loved it</span></span><span><b style="color:var(--pass)">${ICON.meh}</b> Meh · <span class="nw">seen it, so-so</span></span><span class="dt">Double-tap a poster for details</span></div>`;

function makeDeck(host, cfg) {
  host.innerHTML = `<div class="stage"></div>${cfg.legend ? LEGEND : ''}
    <div class="acts">${ACT_ORDER.map(a => `<button class="act ${a}" data-act="${a}" data-testid="act-${a}" aria-label="${esc(fullLabel(a))}"><i><svg viewBox="0 0 24 24" aria-hidden="true">${META[a].ic}</svg></i><span><b>${esc(META[a].head)}</b> · <span class="nw">${esc(META[a].sub)}</span></span></button>`).join('')}</div>
    <div class="subacts"><span></span><button class="mehbtn" data-act="meh" data-testid="act-meh" aria-label="Seen · Meh: seen it, so-so">${ICON.meh}Seen · Meh</button><button class="skipbtn" data-act="skip" data-testid="act-skip" aria-label="Skip (S)">Skip »</button></div>`;
  const stage = host.querySelector('.stage');
  const ctl = host.querySelectorAll('.acts, .subacts');
  let cur = null, busy = false;
  const D = { cards: [], loading: false };

  D.cur = () => cur;
  D.size = () => D.cards.length;
  D.ids = () => D.cards.map(c => c.movie_id);
  D.hasCur = () => !!cur;
  D.canUndo = () => Undo.has(cfg.context);
  D.flip = () => {
    const card = stage.querySelector('.card'); if (!card) return;
    const on = card.classList.toggle('flipped');
    card.querySelector('.front').toggleAttribute('inert', on);
    card.querySelector('.back').toggleAttribute('inert', !on);
  };
  D.setCards = arr => { D.cards = arr.slice(); busy = false; show(); };
  D.push = arr => { D.cards.push(...arr); if (!cur && !busy) show(); };
  D.rerender = () => { if (!cur && !busy) show(); };

  function show() {
    busy = false; cur = D.cards[0] || null;
    ctl.forEach(el => { el.style.visibility = cur ? '' : 'hidden'; });
    if (!cur) {
      stage.innerHTML = D.loading ? '<div class="empty"><p>Finding films…</p></div>' : cfg.empty();
      cfg.update?.();
      if (!D.loading) cfg.onEmpty?.();
      return;
    }
    stage.innerHTML = '<div class="stackbg"></div>' + cardHTML(cur);
    bind(stage.querySelector('.card'));
    cfg.update?.();
  }

  function bind(card) {
    let sx = 0, sy = 0, dx = 0, dy = 0, down = false, moved = false, last = 0;
    const stamp = card.querySelector('.stamp');
    const setStamp = (a, o) => { if (!a) { stamp.style.opacity = 0; return; } stamp.textContent = META[a].stamp; stamp.style.color = stamp.style.borderColor = META[a].color; stamp.style.opacity = o; };
    card.addEventListener('pointerdown', e => {
      if (busy || e.target.closest('button') || (e.pointerType === 'mouse' && e.button !== 0)) return;
      down = true; moved = false; sx = e.clientX; sy = e.clientY; dx = dy = 0;
      card.setPointerCapture(e.pointerId); card.style.transition = 'none';
    });
    card.addEventListener('pointermove', e => {
      if (!down) return;
      dx = e.clientX - sx; dy = e.clientY - sy;
      if (Math.hypot(dx, dy) > 8) moved = true;
      card.style.transform = `translate(${dx}px,${dy}px) rotate(${dx / 18}deg)`;
      setStamp(dirOf(dx, dy, 40), Math.min(1, Math.hypot(dx, dy) / 110));
    });
    card.addEventListener('pointerup', () => {
      if (!down) return;
      down = false; card.style.transition = '';
      const d = dirOf(dx, dy, 100);
      if (d) { commit(d); return; }
      card.style.transform = ''; setStamp(null);
      if (!moved) {                      // a tap: two within 330ms flip the card
        const t = Date.now();
        if (t - last < 330) { D.flip(); last = 0; } else last = t;
      }
    });
    card.addEventListener('pointercancel', () => { down = false; card.style.transition = ''; card.style.transform = ''; setStamp(null); });
  }

  function commit(a) {
    if (!cur || busy) return;
    busy = true;
    const card = cur, el = stage.querySelector('.card');
    const ev = { event_id: uuid(), movie_id: card.movie_id, action: a, client_ts: nowISO() };
    if (card.impression_id) ev.impression_id = card.impression_id;
    Sync.enqueue(ev);
    Undo.push({ event_id: ev.event_id, movie_id: card.movie_id, card, context: cfg.context });
    D.cards.shift();
    if (a === 'watchlist') toast('Saved to watchlist');
    cfg.onResolve?.(card, a);
    if (el && !reduced()) {
      const st = el.querySelector('.stamp');
      st.textContent = META[a].stamp; st.style.color = st.style.borderColor = META[a].color; st.style.opacity = 1;
      el.classList.add('fly'); el.style.transform = META[a].off; el.style.opacity = 0;
      setTimeout(show, 300);
    } else show();
  }
  D.commit = commit;

  D.undo = () => {
    if (busy) return;
    const e = Undo.pop(cfg.context);
    if (!e) return;
    Sync.enqueue({ event_id: uuid(), movie_id: e.movie_id, action: 'undo', client_ts: nowISO(), supersedes_event_id: e.event_id });
    D.cards = D.cards.filter(c => c.movie_id !== e.movie_id);
    D.cards.unshift(e.card);
    cfg.onUndo?.(e.card);
    show();
  };
  D.heart = () => D.commit('watchlist');

  host.onclick = e => {                       // property, not addEventListener: the host outlives its deck
    const b = e.target.closest('[data-act]');
    if (b && host.contains(b)) commit(b.dataset.act);
  };
  return D;
}

function refreshTop(scope, d) {
  const u = scope.querySelector('[data-undo]'), h = scope.querySelector('[data-heart]');
  if (u) u.disabled = !(d && d.canUndo());
  if (h) h.disabled = !(d && d.hasCur());
}
function wireTop(scope, d) {
  scope.querySelector('[data-undo]').onclick = () => d.undo();
  scope.querySelector('[data-heart]').onclick = () => d.heart();
  refreshTop(scope, d);
}

/* keyboard: arrows swipe, S skip, M meh, F superstar, H heart, Space/Enter flip, Backspace/Z undo */
document.addEventListener('keydown', e => {
  if ($('#sheet').classList.contains('on')) { if (e.key === 'Escape') sheet.close(); return; }
  if (!active || e.ctrlKey || e.metaKey || e.altKey) return;
  const t = document.activeElement;
  if (t && (/^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName) || t.isContentEditable)) return;
  const swipe = { ArrowRight: 'like', ArrowLeft: 'dislike', ArrowUp: 'watchlist', ArrowDown: 'not_for_me' }[e.key];
  const k = e.key.toLowerCase();
  if (swipe) { e.preventDefault(); active.commit(swipe); }
  else if (k === 's') active.commit('skip');
  else if (k === 'm') active.commit('meh');
  else if (k === 'f') active.commit('superstar');
  else if (k === 'h') active.heart();
  else if (e.key === ' ' || e.key === 'Enter') { if (t && t.tagName === 'BUTTON') return; e.preventDefault(); active.flip(); }
  else if (k === 'z' || e.key === 'Backspace') { e.preventDefault(); active.undo(); }
});

/* ---------- bottom sheet ---------- */
const sheet = {
  stack: [], opener: null,
  open(r) { if (!this.stack.length) this.opener = document.activeElement; this.stack.push(r); this.draw(); },
  close() {
    this.stack = []; $('#sheet').classList.remove('on');
    document.querySelectorAll('.screen').forEach(s => s.removeAttribute('inert'));
    this.opener?.focus?.(); this.opener = null;
  },
  draw() {
    const el = $('#sheetBody'); this.stack[this.stack.length - 1](el);
    const wasOn = $('#sheet').classList.contains('on');
    $('#sheet').classList.add('on');
    document.querySelectorAll('.screen').forEach(s => s.setAttribute('inert', ''));
    if (!wasOn) el.querySelector('button')?.focus();
  },
  redraw() { if (this.stack.length) this.draw(); },
};
const shead = title => `<div class="shead"><h2>${esc(title)}</h2><button class="ib" data-sclose data-testid="sheet-close" aria-label="Close">${ICON.x}</button></div>`;
$('#sheet').addEventListener('click', e => { if (e.target.closest('[data-sclose]')) sheet.close(); });

function helpSheet() {
  sheet.open(el => {
    el.innerHTML = shead('How swiping works') + `<div class="sbody">${$('#dia').outerHTML.replace('id="dia"', '')}${$('#tips').outerHTML.replace('id="tips"', '')}
      <p class="small" style="margin-top:16px">Swiping never picks a film for you. It just tells ${esc(APP_NAME)} what you think, so the next suggestion is better. On a keyboard: arrow keys to swipe, S to skip, M for meh, F for superstar, space to flip, H to save, Z to undo.</p></div>`;
  });
}

/* ---------- optimistic state for rated films (mirrors contract section 2) ---------- */
function applyAction(st, action, event_id) {
  const base = { ...st, action, event_id, updated_at: nowISO() };
  switch (action) {
    case 'like': case 'watched_like': return { ...base, seen: 'yes', preference: 'like', on_watchlist: false, superstar: false };
    case 'superstar': case 'watched_superstar': return { ...base, seen: 'yes', preference: 'like', on_watchlist: false, superstar: true };
    case 'meh': case 'watched_meh': return { ...base, seen: 'yes', preference: 'meh', on_watchlist: false, superstar: false };
    case 'dislike': case 'watched_dislike': return { ...base, seen: 'yes', preference: 'dislike', on_watchlist: false, superstar: false };
    case 'watchlist': return { ...base, seen: 'no', preference: 'none', on_watchlist: true, superstar: false };
    case 'not_for_me': return { ...base, seen: 'no', preference: 'not_for_me', on_watchlist: false, superstar: false };
    case 'watchlist_remove': return { ...base, on_watchlist: false };
    default: return base;
  }
}
const inKind = (kind, st) => kind === 'liked' ? st.preference === 'like' : kind === 'superstar' ? st.preference === 'like' && !!st.superstar
  : kind === 'meh' ? st.preference === 'meh' : kind === 'disliked' ? st.preference === 'dislike' : !!st.on_watchlist;

/* ---------- movie sheet (from the Watchlist tab) ---------- */
function movieSheet(item) {
  sheet.open(el => {
    const st = item.state, inW = !!st.on_watchlist;
    const pressed = st.preference === 'like' ? (st.superstar ? 'superstar' : 'like') : st.preference === 'dislike' ? 'dislike' : st.preference === 'meh' ? 'meh' : st.preference === 'not_for_me' ? 'not_for_me' : null;
    const btn = (a, label, sub, p, ic = '') => `<button data-a="${a}" data-testid="sheet-${a}" ${p !== undefined ? `aria-pressed="${p}"` : ''} aria-label="${esc(label + (sub ? ' · ' + sub : ''))}">${ic}${esc(label)}${sub ? `<small>${esc(sub)}</small>` : ''}</button>`;
    const SEEN = [['dislike', "Didn't like"], ['meh', 'Meh'], ['like', 'Liked'], ['superstar', 'Loved it']];
    const WATCHED = [['watched_superstar', 'Loved it'], ['watched_like', 'Liked it'], ['watched_meh', 'Meh'], ['watched_dislike', "Didn't like it"]];
    const star = a => a.endsWith('superstar') ? ICON.star : '';
    el.innerHTML = shead('') + `<div class="sbody">
      <div class="mhead">${thumbHTML(item)}<div><h3>${esc(item.title)}</h3><div class="gen">${esc([item.year, (item.genres || []).join(', ')].filter(Boolean).join(' · '))}</div>${item.director ? `<div class="gen">Directed by ${esc(item.director)}</div>` : ''}</div></div>
      <div class="stack">
      ${inW
        ? `<div><div class="label" style="margin-top:0">Watched it?</div><div class="seg rating">${WATCHED.map(([a, l]) => btn(a, l, 'seen it', undefined, star(a))).join('')}</div></div>`
        : `<div><div class="label" style="margin-top:0">Your rating</div><div class="seg rating four">${SEEN.map(([a, l]) => btn(a, l, 'seen it', pressed === a, star(a))).join('')}</div>
          <div class="seg rating" style="margin-top:8px">${['watchlist', 'not_for_me'].map(a => btn(a, META[a].head, META[a].sub, pressed === a)).join('')}</div></div>`}
      <p class="syn full">${esc(item.overview || 'No synopsis available.')}</p>
      ${(item.cast || []).length ? `<div class="gen">With ${esc(item.cast.join(', '))}</div>` : ''}
      </div></div>
      ${inW ? `<div class="sfoot"><button class="btn light" data-a="watchlist_remove" data-testid="sheet-watchlist_remove">Remove from watchlist</button></div>` : ''}`;
    el.querySelectorAll('[data-a]').forEach(b => b.onclick = () => rateFromSheet(item, b.dataset.a, pressed));
  });
}
function rateFromSheet(item, a, pressed) {
  const st = item.state;
  if (a === pressed && !st.on_watchlist) return;                       // pressing the current rating does nothing
  const ev = { event_id: uuid(), movie_id: item.movie_id, action: a, client_ts: nowISO() };
  if (RERATE.includes(a) && st.event_id) ev.supersedes_event_id = st.event_id;
  Sync.enqueue(ev);
  item.state = applyAction(st, a, ev.event_id);
  Lists.afterChange(item);
  if (a.startsWith('watched_')) { toast('Thanks! Rated and removed from watchlist'); sheet.close(); }
  else if (a === 'watchlist_remove') { toast('Removed from watchlist'); sheet.close(); }
  else sheet.redraw();
}

/* ---------- Watchlist tab ---------- */
const Lists = {
  built: false, kind: 'watchlist', starOnly: false, q: '', items: [], seq: 0, error: false, timer: null,
  SEGS: [['watchlist', 'Watchlist'], ['liked', 'Liked'], ['meh', 'Meh'], ['disliked', "Didn't like"]],
  want() { return this.kind === 'liked' && this.starOnly ? 'superstar' : this.kind; },     // the /lists kind to show
  show() {
    const v = $('#v-watch');
    if (!this.built) {
      v.innerHTML = `<div class="scroll"><h1 style="margin-top:14px">Your films</h1>
        <div class="seg" role="group" aria-label="List">${this.SEGS.map(([k, l]) => `<button data-kind="${k}" data-testid="seg-${k}" aria-pressed="${k === this.kind}">${esc(l)}</button>`).join('')}</div>
        <div class="srow"><input class="search" type="search" id="lq" data-testid="search" placeholder="Search by title" aria-label="Search by title" autocomplete="off">
          <button class="chip" id="lstar" data-testid="star-only" aria-pressed="false" aria-label="Superstars only" hidden>${ICON.star}only</button></div>
        <div id="lres"></div></div>`;
      v.querySelectorAll('[data-kind]').forEach(b => b.onclick = () => {
        this.kind = b.dataset.kind;
        v.querySelectorAll('[data-kind]').forEach(x => x.setAttribute('aria-pressed', x.dataset.kind === this.kind));
        $('#lstar').hidden = this.kind !== 'liked';
        this.load();
      });
      $('#lstar').onclick = () => { this.starOnly = !this.starOnly; $('#lstar').setAttribute('aria-pressed', this.starOnly); this.load(); };
      $('#lq').addEventListener('input', e => { clearTimeout(this.timer); this.timer = setTimeout(() => { this.q = e.target.value.trim(); this.load(); }, 250); });
      $('#lres').addEventListener('click', e => {
        const r = e.target.closest('[data-m]');
        if (r) { const it = this.items.find(i => i.movie_id === +r.dataset.m); if (it) movieSheet(it); }
        else if (e.target.closest('#wgo')) tab('pop');
        else if (e.target.closest('#lretry')) this.load();
      });
      this.built = true;
    }
    this.load();
  },
  reset() { this.built = false; this.items = []; this.q = ''; this.kind = 'watchlist'; this.starOnly = false; $('#v-watch').innerHTML = ''; },
  /* patch server rows with this device's still-queued events so the list matches what the user just did */
  overlay(items) {
    const pend = Sync.pendingEvents();
    if (!pend.length) return items;
    const undone = new Set(pend.filter(e => e.action === 'undo').map(e => e.supersedes_event_id));
    const by = new Map();
    pend.filter(e => e.action !== 'undo' && !undone.has(e.event_id)).forEach(e => { if (!by.has(e.movie_id)) by.set(e.movie_id, []); by.get(e.movie_id).push(e); });
    return items.map(it => {
      const evs = by.get(it.movie_id); if (!evs) return it;
      return { ...it, state: evs.reduce((s, e) => applyAction(s, e.action, e.event_id), it.state) };
    }).filter(it => inKind(this.want(), it.state));
  },
  async load() {
    const n = ++this.seq;
    this.error = false;
    if (!this.items.length) $('#lres').innerHTML = '<p class="stat">Loading…</p>';
    try {
      await withTimeout(Sync.flush(), 3000);
      const data = await api(`/lists?kind=${this.want()}${this.q ? '&q=' + encodeURIComponent(this.q) : ''}`);
      if (n !== this.seq) return;
      this.items = this.overlay(data.items.map(reg));
    } catch (e) {
      if (n !== this.seq) return;
      this.error = true;
    }
    this.render();
  },
  afterChange(item) {
    if (!inKind(this.want(), item.state)) this.items = this.items.filter(i => i !== item);
    this.render();
  },
  render() {
    const el = $('#lres'); if (!el) return;
    if (this.error) { el.innerHTML = `<div class="empty"><h3>Couldn't load your films</h3><p>Check that the app is still running.</p><button class="btn light" id="lretry">Try again</button></div>`; return; }
    if (!this.items.length) {
      if (this.q) { el.innerHTML = `<div class="empty"><h3>No matches</h3><p>Nothing here matches "${esc(this.q)}".</p></div>`; return; }
      const E = {
        watchlist: ['Nothing saved yet', 'Swipe up or tap the heart to keep a film for later.', true],
        liked: ['No liked films yet', 'Swipe right on films you have seen and enjoyed.', false],
        meh: ['Nothing here yet', "Tap Seen · Meh on films you've seen that were just okay.", false],
        superstar: ['No superstars yet', 'Tap the star on films you loved.', false],
        disliked: ["Nothing here yet", "Swipe left on films you have seen and didn't enjoy.", false],
      }[this.want()];
      el.innerHTML = `<div class="empty" style="margin-top:20px"><div class="eic" style="color:var(--red)">${ICON.heart}</div><h3>${E[0]}</h3><p>${E[1]}</p>${E[2] ? '<button class="btn dark" id="wgo">Find something to watch</button>' : ''}</div>`;
      return;
    }
    el.innerHTML = `<div class="group">${this.items.map(m => `<button class="film" data-m="${m.movie_id}" data-testid="list-item" data-movie-id="${m.movie_id}">${thumbHTML(m)}<span class="t"><b>${esc(m.title)}${m.state.superstar && m.state.preference === 'like' ? `<span class="sbadge" data-testid="badge-superstar" role="img" aria-label="Superstar">${ICON.star}</span>` : ''}</b><small>${esc(m.year ?? '')}</small></span>${ICON.chev}</button>`).join('')}</div>
      ${this.kind === 'watchlist' ? '<p class="demo">Tap a film to see details, or tell us how it was once you have watched it.</p>' : ''}`;
  },
};

/* ---------- Tonight ---------- */
const Tonight = {
  deck: null, fetching: false, exhausted: false, error: false, retry: null,
  init() {
    const v = $('#v-pop');
    v.innerHTML = `<div class="topbar">${topBtns.undo}<div class="grow"></div>${topBtns.heart}</div><div class="deck" id="tdeck"></div>`;
    this.exhausted = this.error = false;
    const self = this;
    this.deck = makeDeck($('#tdeck'), {
      context: 'deck', legend: false,
      update: () => refreshTop(v, self.deck),
      onResolve: () => self.refill(),
      onUndo: () => {},
      empty: () => self.error
        ? `<div class="empty"><div class="eic">${ICON.x}</div><h3>Couldn't load films</h3><p>Check that the app is running, then try again.</p><button class="btn light" data-retry>Try again</button></div>`
        : `<div class="empty"><div class="eic">${ICON.check}</div><h3>That's every film for now</h3><p>You've been through everything we have. Skipped films come back after a while.</p><button class="btn light" data-retry>Check again</button></div>`,
    });
    wireTop(v, this.deck);
    $('#tdeck').addEventListener('click', e => { if (e.target.closest('[data-retry]')) { this.exhausted = false; this.error = false; this.refill(); } });
    this.refill();
  },
  reset() { clearTimeout(this.retry); this.deck = null; this.fetching = false; $('#v-pop').innerHTML = ''; },
  async refill() {
    const D = this.deck;
    if (!D || this.fetching || this.exhausted || D.size() >= DECK_BUFFER) return;
    this.fetching = true; D.loading = true; D.rerender();
    let got = 0;
    try {
      await withTimeout(Sync.flush(), 3000);
      const ex = new Set([...D.ids(), ...Sync.pendingMovieIds()]);
      const data = await api(`/deck?n=10&exclude=${[...ex].join(',')}`);
      if (this.deck !== D) return;
      if (!data.cards.length) this.exhausted = true;
      const fresh = data.cards.filter(c => !ex.has(c.movie_id)).map(reg);
      got = fresh.length;
      fresh.forEach(c => { if (c.poster_url) new Image().src = c.poster_url; });   // preload posters
      this.error = false;
      D.push(fresh);
    } catch (e) {
      if (this.deck !== D) return;
      this.error = true;
      clearTimeout(this.retry); this.retry = setTimeout(() => { this.error = false; this.refill(); }, 8000);
    } finally {
      this.fetching = false; D.loading = false; D.rerender();
    }
    if (this.deck === D && got && D.size() < DECK_BUFFER) this.refill();
  },
  show() {
    if (!this.deck) this.init();
    active = this.deck;
    refreshTop($('#v-pop'), this.deck);
    this.refill();
  },
};
window.addEventListener('online', () => { if (Tonight.deck) { Tonight.error = false; Tonight.refill(); } });

/* ---------- Settings ---------- */
function showSettings() {
  const u = Me.get() || {}, name = u.display_name || 'You';
  const v = $('#v-settings');
  v.innerHTML = `<div class="scroll">
    <div class="me" style="margin-top:14px"><div class="av">${esc(name.charAt(0).toUpperCase())}</div><div><h1>${esc(name)}</h1><small id="counts" data-testid="counts">&nbsp;</small></div></div>
    <div class="label">Help</div>
    <div class="group"><button class="row" id="help" data-testid="help"><span class="t">How swiping works</span>${ICON.chev}</button></div>
    <div class="label">Privacy</div>
    <div class="group"><p class="note" style="margin:0"><b>Your swipes stay on your computer.</b> They are stored locally in this app's database on your computer. Nothing is shared.</p></div>
    <div class="label">Account</div>
    <div class="group"><button class="row" id="signout" data-testid="signout"><span class="t">Sign out</span></button></div>
    <div class="label">Credits</div>
    <div class="group tmdb"><img src="/static/tmdb.svg" alt="TMDB logo" width="56" height="40"><p>${esc(TMDB_NOTICE)}</p></div>
  </div>`;
  $('#help').onclick = helpSheet;
  $('#signout').onclick = signOut;
  if (u.user_id != null) api('/users/' + u.user_id).then(d => {
    const el = $('#counts'); if (!el) return;
    el.textContent = `${d.counts.rated} rated · ${d.counts.liked} liked (${d.counts.superstar} ★) · ${d.counts.meh} meh · ${d.counts.watchlist} saved`;
  }).catch(() => {});
}
async function signOut() {
  await withTimeout(Sync.flush(), 2500);           // unsent events stay queued under this user's id
  Me.clear(); Undo.clear();
  Tonight.reset(); Lists.reset(); teardownOb();
  go('landing');
}

/* ---------- tabs ---------- */
document.querySelectorAll('nav.tabs button').forEach(b => b.onclick = () => tab(b.dataset.tab));
function tab(t) {
  document.querySelectorAll('nav.tabs button').forEach(b => { const on = b.dataset.tab === t; b.classList.toggle('on', on); if (on) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current'); });
  document.querySelectorAll('#home .view').forEach(v => v.classList.toggle('on', v.id === 'v-' + t));
  active = null;
  ({ pop: () => Tonight.show(), settings: showSettings, watch: () => Lists.show() })[t]();
}

/* ---------- onboarding ---------- */
const OB = { deck: null, total: 30, resolved: 0, finishing: false };
async function loadOnboarding() {
  await withTimeout(Sync.flush(), 3000);
  const d = await api('/onboarding');
  const pend = Sync.pendingMovieIds();
  const cards = d.cards.filter(c => !pend.has(c.movie_id)).map(reg);
  return { total: d.total, resolved: d.resolved + (d.cards.length - cards.length), done: d.done, cards, liked_genres: d.liked_genres || [] };
}
function teardownOb() {
  OB.deck = null; OB.finishing = false;
  $('#obDeck').innerHTML = '';
  document.querySelectorAll('#onboard .topbar [data-undo], #onboard .topbar [data-heart]').forEach(b => b.remove());
  $('#obFinish').style.display = 'none';
}
async function startOnboarding(preloaded) {
  teardownOb();
  go('onboard');
  const host = $('#obDeck');
  let data = preloaded;
  if (!data) {
    host.innerHTML = '<div class="empty" style="margin:auto"><p>Loading your films…</p></div>';
    try { data = await loadOnboarding(); }
    catch (e) {
      host.innerHTML = `<div class="empty" style="margin:auto"><h3>Couldn't load films</h3><p>Check that the app is running.</p><button class="btn light" id="obRetry">Try again</button></div>`;
      $('#obRetry').onclick = () => startOnboarding();
      return;
    }
  }
  OB.total = data.total; OB.resolved = data.resolved;
  const bar = $('#onboard .topbar');
  bar.insertAdjacentHTML('afterbegin', topBtns.undo); bar.insertAdjacentHTML('beforeend', topBtns.heart);
  const update = () => {
    $('#obCount').textContent = `${OB.resolved} of ${OB.total}`;
    $('#obBar').style.width = Math.min(100, OB.resolved / OB.total * 100) + '%';
    $('#obFinish').style.display = OB.resolved >= OB_FINISH_MIN && !OB.finishing ? '' : 'none';
    refreshTop($('#onboard'), OB.deck);
  };
  const d = OB.deck = makeDeck(host, {
    context: 'onboarding', legend: true, update,
    onResolve: () => { OB.resolved++; },
    onUndo: () => { OB.resolved = Math.max(0, OB.resolved - 1); },
    empty: () => `<div class="empty"><div class="eic">${ICON.check}</div><h3>That's all of them</h3><p>Saving your picks…</p><button class="btn dark" data-finish>Show me my picks</button></div>`,
    onEmpty: () => finishOnboarding(),
  });
  const deckClick = host.onclick;
  host.onclick = e => { if (e.target.closest('[data-finish]')) finishOnboarding(); else deckClick(e); };
  wireTop($('#onboard'), d);
  active = d;
  d.setCards(data.cards);
}
async function finishOnboarding() {
  if (OB.finishing || !OB.deck) return;
  OB.finishing = true;
  try {
    await withTimeout(Sync.flush(), 5000);
    await api('/onboarding/complete', { method: 'POST' });
  } catch (e) {
    OB.finishing = false;
    toast("Couldn't reach the server. Try again.");
    return;
  }
  Undo.clear('onboarding');
  let genres = [];
  try { genres = (await api('/onboarding')).liked_genres || []; } catch (e) { /* the bars are optional */ }
  teardownOb();
  const u = Me.get();
  $('#readyT').textContent = u?.display_name ? `You're all set, ${u.display_name}` : "You're all set";
  const rows = genres.slice(0, 5), mx = rows.length ? Math.max(...rows.map(r => r.count), 1) : 1;
  $('#readyBars').innerHTML = rows.length
    ? rows.map(r => `<div class="bar"><span>${esc(r.genre)}</span><i><b style="width:${Math.max(6, Math.round(r.count / mx * 100))}%"></b></i></div>`).join('')
    : '<p class="small" style="margin:0">Swipe a few more films and your favorite genres will show up here.</p>';
  go('ready');
}
$('#obFinish').onclick = () => finishOnboarding();

/* ---------- flow ---------- */
function enterHome() { go('home'); tab('pop'); }
$('#goHome').onclick = enterHome;
$('#startOb').onclick = () => startOnboarding();
document.querySelectorAll('[data-back]').forEach(b => b.onclick = () => go(b.dataset.back));
$('#goSignin').onclick = () => { if (Me.get()) boot(); else { go('signin'); setTimeout(() => $('#nm').focus(), 50); } };

$('#signForm').addEventListener('submit', async e => {
  e.preventDefault();
  const name = $('#nm').value.trim(), err = $('#signErr'), btn = e.target.querySelector('button[type=submit]');
  if (!name) return;
  err.textContent = ''; btn.disabled = true;
  try {
    const prev = Me.get();
    const u = await api('/users', { method: 'POST', body: { display_name: name }, userId: null });
    if (!prev || prev.user_id !== u.user_id) Undo.clear();
    Me.set({ user_id: u.user_id, display_name: u.display_name });
    Tonight.reset(); Lists.reset();
    if (u.onboarding_done) enterHome(); else go('how');
  } catch (ex) {
    err.textContent = ex instanceof Sync.ApiError ? 'Please enter a name of 1 to 30 characters.' : "Can't reach the server. Check that the app is running.";
  } finally { btn.disabled = false; }
});

async function boot() {
  const u = Me.get();
  if (!u) { go('landing'); return; }
  try {
    const d = await api('/users/' + u.user_id, { userId: u.user_id });
    Me.set({ user_id: d.user_id, display_name: d.display_name });
    if (d.onboarding_done) { enterHome(); return; }
    const data = await loadOnboarding();
    if (data.resolved === 0) go('how'); else startOnboarding(data);      // resume where they left off
  } catch (e) {
    if (e instanceof Sync.ApiError && e.status === 404) { Me.clear(); Undo.clear(); go('landing'); }
    else { go('landing'); toast("Can't reach the server"); }
  }
}

document.title = APP_NAME;
document.querySelectorAll('[data-app-name]').forEach(el => { el.textContent = APP_NAME; });
renderUnsynced();
boot();
}
