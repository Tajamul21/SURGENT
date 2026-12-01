/* Colour theme: Light (default) -> Dark -> System. The choice is stored per browser (localStorage, inside try/catch);
   ?theme=dark|light in the URL applies for the visit (used for testing). */
const ORDER = ['light', 'dark', 'system'];
const LABEL = { system: 'System', light: 'Light', dark: 'Dark' };
const META = { light: '#F6F5EF', dark: '#0F1519' };

function apply(pref) {
  const d = document.documentElement;
  d.setAttribute('data-theme-pref', pref);
  if (pref === 'system') d.removeAttribute('data-theme');
  else d.setAttribute('data-theme', pref);
  const metas = document.querySelectorAll('meta[name="theme-color"]');
  metas.forEach((m) => {
    const media = m.getAttribute('media') || '';
    m.setAttribute('content', pref === 'system' ? (media.includes('dark') ? META.dark : META.light) : META[pref]);
  });
  document.querySelectorAll('[data-theme-toggle]').forEach((b) => {
    const next = ORDER[(ORDER.indexOf(pref) + 1) % ORDER.length];
    b.setAttribute('aria-label', `Colour theme: ${LABEL[pref]}. Switch to ${LABEL[next]}`);
    b.setAttribute('title', `Theme: ${LABEL[pref]}`);
  });
  document.dispatchEvent(new CustomEvent('themechange', { detail: { pref } }));
}

export function initTheme() {
  const current = document.documentElement.getAttribute('data-theme-pref') || 'light';
  apply(current);
  document.querySelectorAll('[data-theme-toggle]').forEach((b) => b.addEventListener('click', () => {
    const now = document.documentElement.getAttribute('data-theme-pref') || 'light';
    const next = ORDER[(ORDER.indexOf(now) + 1) % ORDER.length];
    try { window.localStorage.setItem('surgent-theme', next); } catch (e) { /* not stored: applies to this visit */ }
    apply(next);
  }));
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
    if ((document.documentElement.getAttribute('data-theme-pref') || 'light') === 'system') {
      document.dispatchEvent(new CustomEvent('themechange', { detail: { pref: 'system' } }));
    }
  });
}
