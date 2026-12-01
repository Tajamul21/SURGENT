/* Applies the colour theme before first paint (no inline scripts: the page has a strict CSP), and marks an autoplaying hero.
   Default: LIGHT, whatever the operating system prefers. A stored choice (toggle) is respected;
   ?theme=dark|light in the URL wins (for testing) and is not stored. */
(function () {
  var d = document.documentElement, pref = 'light';
  try {
    var u = new URLSearchParams(window.location.search).get('theme');
    if (u === 'dark' || u === 'light') { pref = u; d.setAttribute('data-theme-url', u); }
    else {
      var s = window.localStorage.getItem('surgent-theme');
      if (s === 'dark' || s === 'light' || s === 'system') pref = s;
    }
  } catch (e) { /* storage blocked: stay on the light default */ }
  d.setAttribute('data-theme-pref', pref);
  if (pref === 'dark' || pref === 'light') d.setAttribute('data-theme', pref);
  d.classList.remove('no-js');
  d.classList.add('js');
  /* the hero autoplays (not under reduced motion or Save-Data): start it on its Question step from the first paint */
  try {
    var c = navigator.connection;
    if (!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) && !(c && c.saveData)) d.classList.add('hero-auto');
  } catch (e) { /* no autoplay hint */ }
})();
