/* Entry point: navigation, author settings (data/site.json, data/people.json), lazy mounting of the interactive components,
   chart toggles, BibTeX copy, in-page links and explorer routing (#explorer?q=KEY&left=ID&right=ID). */
import { $, $$, h, icon, fetchJSON, onVisible, reduced } from './util.js';
import { initTheme } from './theme.js';

initTheme();

/* ---------------------------------------------------------------- mobile menu */
const menuBtn = $('.menu-toggle');
const menu = $('#menu');
function setMenu(open) {
  if (!menuBtn || !menu) return;
  menuBtn.setAttribute('aria-expanded', String(open));
  menu.hidden = !open;
}
menuBtn?.addEventListener('click', () => setMenu(menu.hidden));
menu?.addEventListener('click', (e) => { if (e.target.closest('a')) setMenu(false); });
document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && menu && !menu.hidden) { setMenu(false); menuBtn.focus(); } });

/* ---------------------------------------------------------------- scroll-spy */
const navLinks = $$('.nav a, .menu a');
const spyEls = [...new Set(navLinks.map((a) => a.getAttribute('href').slice(1)))].map((id) => document.getElementById(id)).filter(Boolean);
if ('IntersectionObserver' in window && spyEls.length) {
  const vis = new Map();
  const io = new IntersectionObserver((ents) => {
    ents.forEach((e) => vis.set(e.target.id, e.isIntersecting ? e.intersectionRatio : 0));
    let best = null, bestR = 0;
    vis.forEach((r, id) => { if (r > bestR) { best = id; bestR = r; } });
    navLinks.forEach((a) => { if (a.getAttribute('href') === `#${best}`) a.setAttribute('aria-current', 'true'); else a.removeAttribute('aria-current'); });
  }, { rootMargin: '-70px 0px -50% 0px', threshold: [0, 0.05, 0.2, 0.5] });
  spyEls.forEach((el) => io.observe(el));
}

/* ---------------------------------------------------------------- chart toggles inside a finding */
$$('[data-show]').forEach((b) => b.addEventListener('click', () => {
  const grp = b.closest('.seg');
  $$('[data-show]', grp).forEach((x) => {
    const on = x === b;
    x.setAttribute('aria-pressed', String(on));
    const fig = document.getElementById(x.dataset.show);
    if (fig) { fig.hidden = !on; if (on) mountEl(fig); }
  });
}));

/* ---------------------------------------------------------------- BibTeX copy */
const MAC = /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent || '');
function bindCopy(root = document) {
  $$('[data-copy]', root).forEach((b) => b.addEventListener('click', async () => {
    if (b.disabled) return;
    const text = $(b.dataset.copy).textContent;
    const lab = b.querySelector('span');
    const live = $('[data-copy-live]');
    const orig = lab.textContent;
    try {
      await navigator.clipboard.writeText(text);
      lab.textContent = 'Copied';
      if (live) live.textContent = 'BibTeX copied to the clipboard';
    } catch (e) {
      const r = document.createRange();
      r.selectNodeContents($(b.dataset.copy));
      const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(r);
      const keys = MAC ? '⌘C' : 'Ctrl+C';
      lab.textContent = `Selected: press ${keys}`;
      if (live) live.textContent = `Copying was blocked: the BibTeX is selected. Press ${keys} to copy it.`;
    }
    setTimeout(() => { lab.textContent = orig; }, 2600);
  }));
}
bindCopy();

/* ---------------------------------------------------------------- author settings: links, BibTeX, venue, license (data/site.json) */
function resLink(el, url) {
  const label = el.firstChild && el.firstChild.nodeType === 3 ? el.firstChild.textContent : el.textContent.trim();
  const a = h('a', { class: el.className.replace(' is-soon', ''), href: url, target: '_blank', rel: 'noopener noreferrer', 'data-link': el.dataset.link }, label, icon('ne'));
  el.replaceWith(a);
}
function hydrateSite(site) {
  const L = site.links || {};
  $$('[data-link]').forEach((el) => {
    const key = el.dataset.link;
    const url = key === 'paper' ? (L.paper || L.arxiv) : L[key];
    if (url && el.classList.contains('is-soon')) resLink(el, url);
    else if (url && el.tagName === 'A') el.href = url;
  });
  const bib = $('[data-site="bibtex"]');
  if (bib && site.bibtex) {
    bib.classList.remove('bib--placeholder');
    $('#bibtex', bib).textContent = site.bibtex;
    $('[data-bib-note]', bib)?.remove();
    const lab = $('.bib__bar > span', bib);
    if (lab) lab.textContent = 'BibTeX';
    const btn = $('[data-copy]', bib);
    if (btn) { btn.disabled = false; btn.removeAttribute('aria-disabled'); }
  }
  const venue = $('[data-site="venue"]');
  if (venue && site.venue) venue.textContent = site.venue;
  const lic = $('[data-site="license"]');
  if (lic && site.license) lic.textContent = site.license;
}
fetchJSON('data/site.json').then(hydrateSite).catch(() => { /* the generated page already shows the settings it was built with */ });

/* ---------------------------------------------------------------- authors and logos (data/people.json) */
function initials(name) {
  const parts = name.split(/\s+/).filter((p) => p && !p.endsWith('.'));
  return (parts.length > 1 ? parts[0][0] + parts[parts.length - 1][0] : name.slice(0, 2)).toUpperCase();
}
const mono = (name) => h('span', { class: 'author__mono', 'aria-hidden': 'true' }, initials(name));
function hydratePeople(people) {
  const list = $('[data-site="authors"]');
  if (list && people && Array.isArray(people.authors)) {
    const byName = Object.fromEntries(people.authors.map((a) => [a.name, a]));
    $$('.author', list).forEach((li) => {
      const name = li.dataset.name;
      const p = byName[name];
      if (!p) return;
      const ph = $('.author__ph', li);
      const img = ph.querySelector('img');
      if (p.photo && (!img || img.getAttribute('src') !== p.photo)) {
        const im = h('img', { src: p.photo, srcset: p.photo_2x ? `${p.photo} 1x, ${p.photo_2x} 2x` : null, width: '104', height: '104', alt: '', loading: 'lazy', decoding: 'async' });
        im.addEventListener('error', () => im.replaceWith(mono(name)));
        ph.replaceChildren(im);
      } else if (!p.photo && img) ph.replaceChildren(mono(name));      // photo removed: the initials monogram
      const a = li.querySelector('a');
      const box = li.firstElementChild;
      if (p.url && !a) {
        const link = h('a', { href: p.url, target: '_blank', rel: 'noopener noreferrer' });
        link.append(...box.childNodes);
        box.replaceWith(link);
      } else if (a && p.url) a.href = p.url;
      else if (a && !p.url) {                                          // homepage removed: plain text
        const span = h('span');
        span.append(...a.childNodes);
        a.replaceWith(span);
      }
    });
    $$('.author__ph img', list).forEach((im) => im.addEventListener('error', () => im.replaceWith(mono(im.closest('.author').dataset.name))));
  }
  /* logos: a null src shows the affiliation as text (masthead and footer); a src shows the logo */
  if (people && Array.isArray(people.logos)) {
    for (const lg of people.logos) {
      const name = lg.name || '';
      const imgs = (src, dark) => [h('img', { class: 'logo logo--light', src, width: String(lg.w || 222), height: String(lg.h || 68), alt: name, loading: 'lazy' }),
        dark ? h('img', { class: 'logo logo--dark', src: dark, width: String(lg.w || 222), height: String(lg.h || 68), alt: '', loading: 'lazy' }) : null];
      $$(`.affils [data-aff="${lg.aff}"]`).forEach((li) => {
        const sup = li.querySelector('sup');
        if (!lg.src && li.querySelector('img.logo')) { li.classList.remove('affil--logo'); li.replaceChildren(sup, h('span', null, name)); }
        else if (lg.src && !li.querySelector('img.logo')) { li.classList.add('affil--logo'); li.replaceChildren(sup, ...imgs(lg.src, lg.src_dark), h('span', { class: 'sr-only' }, name)); }
      });
      $$(`.foot__logos [data-aff="${lg.aff}"]`).forEach((li) => {
        if (!lg.src && li.querySelector('img.logo')) { li.classList.add('foot__aff'); li.replaceChildren(name); }
        else if (lg.src && !li.querySelector('img.logo')) { li.classList.remove('foot__aff'); li.replaceChildren(...imgs(lg.src, lg.src_dark)); }
      });
    }
  }
}
fetchJSON('data/people.json').then(hydratePeople).catch(() => { /* names and monograms stay as generated */ });

/* ---------------------------------------------------------------- lazy components */
const loaded = new Map();
function load(name) {
  if (!loaded.has(name)) loaded.set(name, import(`./${name}.js`));
  return loaded.get(name);
}
function mountEl(el) {
  if (el.dataset.mounted) return Promise.resolve();
  el.dataset.mounted = '1';
  const mod = el.dataset.mount === 'chart' ? 'charts' : el.dataset.mount;
  return load(mod).then((m) => m.mount(el)).catch((err) => { console.warn(err); });
}
$$('[data-mount]').forEach((el) => {
  if (el.dataset.mount === 'hero') { mountEl(el); return; }
  if (el.hidden) return;
  onVisible(el, () => mountEl(el), '800px 0px');
});

/* ---------------------------------------------------------------- keep an in-page target in place while the page settles
   The lazy components above a target mount and change height while the reader travels to it; for about 5 s, until the reader
   scrolls, types or touches, the target is put back at the top whenever the layout changes. */
let settleRun = 0;
function settleOn(getTarget, { initial = true } = {}) {
  const run = ++settleRun;
  let moved = false;
  const stop = () => { moved = true; };
  ['wheel', 'touchstart', 'keydown', 'mousedown'].forEach((ev) => window.addEventListener(ev, stop, { once: true, passive: true }));
  const settle = () => {
    if (moved || run !== settleRun) return;
    const t = getTarget();
    if (t) t.scrollIntoView({ behavior: 'auto', block: 'start' });
  };
  if (initial) setTimeout(settle, 60);
  if (document.readyState !== 'complete') window.addEventListener('load', () => setTimeout(settle, 150), { once: true });
  if ('ResizeObserver' in window) {
    const until = Date.now() + 5000;
    let t = null;
    const ro = new ResizeObserver(() => {
      if (moved || run !== settleRun || Date.now() > until) { ro.disconnect(); return; }
      clearTimeout(t);
      t = setTimeout(settle, 40);
    });
    ro.observe(document.body);
  }
}

/* ---------------------------------------------------------------- explorer routing */
const exEl = $('[data-mount="explorer"]');
const exSection = document.getElementById('explorer');
function goExplorer(scroll, { focus = false } = {}) {
  if (!exEl) return;
  mountEl(exEl).then(() => load('explorer')).then((m) => {
    const done = m.route(location.hash);
    if (scroll) requestAnimationFrame(() => exSection.scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' }));
    if (focus) Promise.resolve(done).then(() => {
      const hd = $('#ex-main .qhead__q');
      if (hd) { hd.tabIndex = -1; hd.focus({ preventScroll: true }); }
    });
  });
}
document.addEventListener('click', (e) => {
  if (e.defaultPrevented || e.button > 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
  const a = e.target.closest('a[href^="#"]');
  if (!a) return;
  const href = a.getAttribute('href');
  if (href.startsWith('#explorer?')) {
    e.preventDefault();
    if (location.hash !== href) history.pushState(null, '', href);
    goExplorer(true, { focus: true });
    return;
  }
  const id = href.slice(1);
  if (!id || id === 'main') return;                  // the skip link keeps its default behaviour
  const target = document.getElementById(id);
  if (target) settleOn(() => document.getElementById(id), { initial: false });   // the browser scrolls; this only corrects
});
window.addEventListener('surgent:explorer', (e) => {
  if (location.hash !== e.detail) history.pushState(null, '', e.detail);
  goExplorer(true, { focus: true });
});
window.addEventListener('hashchange', () => { if (location.hash.startsWith('#explorer?')) goExplorer(false); });
window.addEventListener('popstate', () => { if (location.hash.startsWith('#explorer?')) goExplorer(false); });

/* a deep link on load */
if (location.hash.startsWith('#explorer')) {
  goExplorer(false);
  /* on phones the sample picker fills the screen: a link to a question opens on the question itself */
  const toQuestion = window.matchMedia('(max-width: 760px)').matches && /[?&]q=/.test(location.hash);
  settleOn(() => (toQuestion && document.getElementById('ex-main')) || exSection);
} else if (location.hash.length > 1) {
  const id = decodeURIComponent(location.hash.slice(1));
  if (document.getElementById(id)) settleOn(() => document.getElementById(id));
}
