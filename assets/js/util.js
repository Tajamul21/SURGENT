/* Shared helpers: DOM builders, formatting, data loading, the tooltip and small lookup tables. */

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  setAttrs(el, attrs);
  append(el, kids);
  return el;
}

const SVGNS = 'http://www.w3.org/2000/svg';
export function s(tag, attrs, ...kids) {
  const el = document.createElementNS(SVGNS, tag);
  setAttrs(el, attrs);
  append(el, kids);
  return el;
}

function setAttrs(el, attrs) {
  if (!attrs) return;
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === 'class') el.setAttribute('class', v);
    else if (k === 'text') el.textContent = v;
    else if (k === 'style') for (const [p, val] of Object.entries(v)) el.style.setProperty(p, val);
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? '' : v);
  }
}

function append(el, kids) {
  for (const c of kids.flat(Infinity)) {
    if (c == null || c === false || c === '') continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

/* trusted, static SVG icons (the latin font subsets have no arrows) */
const ICONS = {
  ne: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M3.5 8.5l5-5M4.5 3.5h4v4"/></svg>',
  right: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 6h7M6.5 3l3 3-3 3"/></svg>',
  down: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M6 2.5v7M3 6.5l3 3 3-3"/></svg>',
  chev: '<svg class="ic ic--chev" viewBox="0 0 12 12" aria-hidden="true"><path d="M4.5 2.5L8 6l-3.5 3.5"/></svg>',
  check: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M2.5 6.4l2.3 2.3 4.7-5"/></svg>',
  sort: '<svg class="ic sort-ic" viewBox="0 0 10 10" aria-hidden="true"><path d="M5 2v6M2.5 5.5L5 8l2.5-2.5"/></svg>',
  swap: '<svg class="ic" viewBox="0 0 14 14" aria-hidden="true"><path d="M2.5 5h9M9 2.5L11.5 5 9 7.5M11.5 9h-9M5 6.5L2.5 9 5 11.5"/></svg>',
  search: '<svg class="ic" viewBox="0 0 14 14" aria-hidden="true"><circle cx="6" cy="6" r="4"/><path d="M9 9l3 3"/></svg>',
  x: '<svg class="ic" viewBox="0 0 10 10" aria-hidden="true"><path d="M2 2l6 6M8 2L2 8"/></svg>',
  warn: '<svg class="ic warn" viewBox="0 0 12 12" aria-hidden="true"><path d="M6 1.8l4.6 8.2H1.4z"/><path d="M6 5v2.3M6 8.6v.1"/></svg>',
  pen: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 10l1-3 5-5 2 2-5 5z"/></svg>',
  evid: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><rect x="3.5" y="1.5" width="5" height="9" rx="1"/></svg>',
  prev: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M7.5 2.5L4 6l3.5 3.5"/></svg>',
  next: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M4.5 2.5L8 6l-3.5 3.5"/></svg>',
  pause: '<svg class="ic ic--fill ic--pause" viewBox="0 0 12 12" aria-hidden="true"><rect x="3" y="2.5" width="2.2" height="7" rx=".6"/><rect x="6.8" y="2.5" width="2.2" height="7" rx=".6"/></svg>',
  play: '<svg class="ic ic--fill ic--play" viewBox="0 0 12 12" aria-hidden="true"><path d="M3.5 2.3v7.4L9.6 6z"/></svg>',
  flag: '<svg class="ic" viewBox="0 0 12 12" aria-hidden="true"><path d="M3 10.5V1.8M3 2.2h5.6L7.4 4.3l1.2 2.1H3"/></svg>',
  ok: '<svg class="glyph glyph--ok" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="7"/><path d="M4.6 8.3l2.2 2.2 4.6-4.8"/></svg>',
  partial: '<svg class="glyph glyph--partial" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.3"/><path d="M8 1.7a6.3 6.3 0 0 1 0 12.6z"/></svg>',
  bad: '<svg class="glyph glyph--bad" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.3"/><path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8"/></svg>',
  none: '<svg class="glyph glyph--none" viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.3" stroke-dasharray="2.4 2"/><path d="M5.2 8h5.6"/></svg>',
};
const tpl = document.createElement('template');
export function icon(name) {
  tpl.innerHTML = ICONS[name];
  return tpl.content.firstElementChild.cloneNode(true);
}

/* ------------------------------------------------------------------ formatting */
export const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? '–' : Number(v).toFixed(d));
export const fmtInt = (n) => Number(n).toLocaleString('en-US');
export const tsec = (x) => { x = Number(x); return Math.abs(x - Math.round(x)) < 1e-6 ? String(Math.round(x)) : x.toFixed(1); };
export const win = (w) => (w ? `${tsec(w[0])}–${tsec(w[1])} s` : '');
export function durWords(sec) {
  let m = Math.floor(sec / 60), r = Math.round(sec - 60 * m);
  if (r === 60) { m += 1; r = 0; }
  return m ? `${m} min ${r} s` : `${r} s`;
}
export const mmss = (sec) => { sec = Math.round(sec); return `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`; };
/* a hyphen between two numbers that carry a time unit becomes an en dash (display rule 9.3) */
export const dash = (str) => String(str ?? '').replace(/(\d(?:\.\d+)?)\s?-\s?(\d+(?:\.\d+)?\s?(?:s\b|sec|seconds|min|%))/g, '$1–$2');

/* ------------------------------------------------------------------ environment */
export const reduced = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;
export const coarse = () => window.matchMedia('(pointer: coarse)').matches;
export function debounce(fn, ms = 120) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }

export function onVisible(el, cb, rootMargin = '600px 0px') {
  if (!('IntersectionObserver' in window)) { cb(); return; }
  const io = new IntersectionObserver((ents) => {
    if (ents.some((e) => e.isIntersecting)) { io.disconnect(); cb(); }
  }, { rootMargin });
  io.observe(el);
}

/* ------------------------------------------------------------------ data */
const cache = new Map();
export function fetchJSON(url) {
  if (!cache.has(url)) {
    const p = fetch(url, { credentials: 'same-origin' }).then((r) => {
      if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
      return r.json();
    });
    p.catch(() => cache.delete(url));
    cache.set(url, p);
  }
  return cache.get(url);
}

let TOOLS = null;
function toolData() {
  if (!TOOLS) {
    try { TOOLS = JSON.parse(document.getElementById('tool-cats').textContent); } catch (e) { TOOLS = { tools: {}, cats: {} }; }
  }
  return TOOLS;
}
export const toolCat = (name) => toolData().tools[name] || null;
export const catLetter = (cat) => (cat && toolData().cats[cat] ? toolData().cats[cat].letter : null);
export const catName = (cat) => (cat && toolData().cats[cat] ? toolData().cats[cat].name : '');
export const catNameByLetter = (L) => (Object.values(toolData().cats).find((c) => c.letter.toLowerCase() === String(L).toLowerCase()) || {}).name || String(L).toUpperCase();

export function toolChip(tool, { night = false, xs = false, fail = false, label = null } = {}) {
  const cat = toolCat(tool);
  const L = catLetter(cat);
  const cls = ['chip', 'chip--tool', L ? `chip--${L.toLowerCase()}` : 'chip--none', night && 'chip--night', xs && 'chip--xs', fail && 'chip--fail'].filter(Boolean).join(' ');
  return h('span', { class: cls, title: cat ? catName(cat) : null }, h('i', { 'aria-hidden': 'true' }, L || '·'),
    cat ? h('span', { class: 'sr-only' }, `${catName(cat)}: `) : null, label || tool || 'unknown tool');
}

/* public URL slugs for the model run ids; run ids are accepted as aliases */
const SLUGS = { 'gemma-4-31b-it': 'gemma-4-31b', 'gemma-4-e4b-it': 'gemma-4-e4b', 'medgemma-27b-it': 'medgemma-27b',
  'mistral-small-3.2-24b': 'mistral-small-3.2', 'llama-4-scout-w4a16': 'llama-4-scout' };
export const slugOf = (id) => SLUGS[id] || id;
export function idOf(slug) {
  for (const [k, v] of Object.entries(SLUGS)) if (v === slug) return k;
  return slug;
}

/* WCAG contrast: pick white or ink for a label on a computed fill colour */
function rgbOf(str) {
  const m = String(str).match(/rgba?\(([^)]+)\)/);
  if (!m) return [128, 128, 128];
  return m[1].split(/[ ,/]+/).filter(Boolean).slice(0, 3).map(Number);
}
function lum([r, g, b]) {
  const f = (c) => { c /= 255; return c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
}
export function contrast(a, b) { const la = lum(rgbOf(a)), lb = lum(rgbOf(b)); return (Math.max(la, lb) + 0.05) / (Math.min(la, lb) + 0.05); }
const probe = document.createElement('span');
export function cssColor(varName) {
  probe.style.color = `var(${varName})`;
  if (!probe.isConnected) { probe.style.display = 'none'; document.body.append(probe); }
  return getComputedStyle(probe).color;
}
/* a label inside a coloured fill: white or near-black, the same two in both themes, by the fill's luminance */
export function labelOn(fillVar) {
  const fill = cssColor(fillVar), white = 'rgb(255, 255, 255)', dark = 'rgb(17, 26, 31)';
  return contrast(fill, white) >= contrast(fill, dark) ? '#FFFFFF' : '#111A1F';
}

/* ------------------------------------------------------------------ tooltip (one element, collision-aware) */
const TT = () => document.getElementById('tooltip');
let ttTimer = null, ttOwner = null, ttContent = null;
export const tip = {
  show(anchor, content) {
    const el = TT();
    if (!el) return;
    el.replaceChildren(...(Array.isArray(content) ? content : [content]).map((c) => (c instanceof Node ? c : document.createTextNode(String(c)))));
    el.hidden = false;
    const r = anchor.getBoundingClientRect();
    const w = el.offsetWidth, hgt = el.offsetHeight, vw = document.documentElement.clientWidth;
    let x = r.left + r.width / 2 - w / 2;
    x = Math.max(8, Math.min(x, vw - w - 8));
    let y = r.top - hgt - 10;
    if (y < 64) y = r.bottom + 10;
    el.style.transform = `translate(${Math.round(x)}px, ${Math.round(y)}px)`;
    ttOwner = anchor;
    ttContent = content;
  },
  hide(anchor) {
    if (anchor && anchor !== ttOwner) return;
    clearTimeout(ttTimer);
    const el = TT();
    if (el) el.hidden = true;
    ttOwner = null;
    ttContent = null;
  },
};
export function bindTip(el, contentFn) {
  const show = (delay) => { clearTimeout(ttTimer); ttTimer = setTimeout(() => tip.show(el, contentFn()), delay); };
  el.addEventListener('mouseenter', () => show(80));
  el.addEventListener('focus', () => show(0));
  el.addEventListener('mouseleave', () => tip.hide(el));
  el.addEventListener('blur', () => tip.hide(el));
}
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') tip.hide(); });
let ttRaf = 0;
window.addEventListener('scroll', () => {
  if (ttOwner && ttOwner === document.activeElement && ttContent) {
    cancelAnimationFrame(ttRaf);
    const owner = ttOwner, content = ttContent;
    ttRaf = requestAnimationFrame(() => { if (owner === document.activeElement) tip.show(owner, content); });
    return;
  }
  tip.hide();
}, { passive: true });

export const ttv = (value, label, more) => [h('span', { class: 'tt-v' }, value), label ? h('span', null, label) : null, more ? h('span', { class: 'tt-m' }, more) : null].filter(Boolean);

/* ------------------------------------------------------------------ state badges */
export function stateBadge(kind, word) {
  const cls = { ok: 'badge--ok', bad: 'badge--bad', partial: 'badge--partial', none: 'badge--none', na: 'badge--muted' }[kind];
  return h('span', { class: `badge ${cls}` }, kind === 'na' ? null : icon(kind), word);
}

export function errorPanel(msg, retry) {
  return h('div', { class: 'err', role: 'alert' }, h('p', null, msg), retry ? h('button', { class: 'btn btn--sm', type: 'button', onclick: retry }, 'Try again') : null);
}
