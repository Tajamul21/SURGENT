/* Figure 3 (key 738): GPT-6 Astra's draft next to the clinician-annotated trajectory, on the real clip of the instrument's exit.
   Tabs Question / draft / clinician flags / verified trajectory advance while the panel is on screen; the clip loops; Pause stops
   both. The playhead on the clip's timeline follows the source time of the clip (data/video.json time map). */
import { $, $$ } from './util.js';
import { managed, autoplayAllowed, srcTime, setToggle } from './video.js';

export function mount(fig) {
  let D;
  try { D = JSON.parse($('#f3-data', fig).textContent); } catch (e) { return; }
  const tabs = $$('.f3tab', fig);
  const btn = $('[data-act="toggle"]', fig);
  const head = $('[data-head]', fig), timeEl = $('[data-time]', fig), flag = $('[data-flag]', fig);
  const auto = autoplayAllowed();
  let cur = D.tabs.indexOf(fig.dataset.tab || 'verified'), timer = null, playing = auto, hold = false, visible = false;

  const player = managed($('video', fig), {
    root: fig, auto, threshold: 0.35,
    onFrame: (t) => {
      const src = srcTime(D.timemap, t);
      head.style.left = `${(100 * Math.min(D.duration, src)) / D.duration}%`;
      timeEl.textContent = `${src.toFixed(1)} s`;
      const ex = src >= D.exit[0] - 0.05;
      flag.hidden = !ex;
      fig.classList.toggle('is-exit', ex);
    },
  });

  function select(k, { focus = false } = {}) {
    cur = k;
    const id = D.tabs[k];
    fig.dataset.tab = id;
    tabs.forEach((t, j) => {
      const on = j === k;
      t.setAttribute('aria-selected', String(on));
      t.tabIndex = on ? 0 : -1;
      t.classList.remove('is-run');
    });
    if (focus) tabs[k].focus();
    run();
  }
  function run() {
    clearTimeout(timer);
    const t = tabs[cur];
    t.classList.remove('is-run');
    if (!playing || hold || !visible) return;
    void t.offsetWidth;                      // restart the progress bar
    t.style.setProperty('--hold', `${D.hold}ms`);
    t.classList.add('is-run');
    timer = setTimeout(() => select((cur + 1) % tabs.length), D.hold);
  }
  function setPlaying(on) {
    playing = on;
    if (on) player.play(); else player.pause();
    setToggle(btn, on);
    run();
  }
  tabs.forEach((t, k) => {
    t.addEventListener('click', () => select(k));
    t.addEventListener('keydown', (e) => {
      const d = { ArrowRight: 1, ArrowLeft: -1, Home: -99, End: 99 }[e.key];
      if (d == null) return;
      e.preventDefault();
      const n = d === -99 ? 0 : d === 99 ? tabs.length - 1 : (cur + d + tabs.length) % tabs.length;
      select(n, { focus: true });
    });
  });
  btn.addEventListener('click', () => setPlaying(!playing));
  const text = $('.f3__text', fig);
  const setHold = (on) => { hold = on; run(); };
  text.addEventListener('pointerenter', () => setHold(true));
  text.addEventListener('pointerleave', () => setHold(false));
  fig.addEventListener('focusin', () => setHold(true));
  fig.addEventListener('focusout', (e) => { if (!fig.contains(e.relatedTarget)) setHold(false); });
  if ('IntersectionObserver' in window) {
    new IntersectionObserver((ents) => { visible = ents[0].intersectionRatio >= 0.35; run(); }, { threshold: [0, 0.35, 0.7] }).observe(fig);
  } else visible = true;
  setToggle(btn, playing);
  select(auto ? 0 : cur);
}
