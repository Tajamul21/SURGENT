/* Hero: paper Figure 1 on the real operation (key 1216, Cataract-1K). Six steps: Question, Frames, Phases, Search, Evidence,
   Answer. The eyepiece plays the whole procedure as a 24x time-lapse while the agent localises the phase and searches it, then
   the real-time clip around the rupture; the playhead over the 32 input frames follows the source time of the clip on screen
   (data/video.json time maps). The page is generated in the final (Answer) state; with reduced motion or Save-Data it stays
   there and nothing autoplays. When it will autoplay, theme-init.js marks <html class="hero-auto"> before first paint and the CSS
   shows the Question step until this module sets data-ready, so the answer never flashes first. Plays once on load, pauses off
   screen; Pause / Play (Replay at the end, one button at a time) and the step buttons control it. */
import { $, $$ } from './util.js';
import { managed, autoplayAllowed, srcTime, setToggle } from './video.js';

export function mount(root) {
  let D;
  try { D = JSON.parse($('#hero-data', root).textContent); } catch (e) { return; }
  const N = D.steps.length, LAST = N - 1, EVID = D.steps.indexOf('evidence');
  const btn = $('[data-act="toggle"]', root);
  const stepBtns = $$('.stepper__b', root);
  const headEl = $('[data-head]', root), timeEl = $('[data-time]', root), speedEl = $('[data-speed]', root);
  const flagEl = $('[data-flag]', root), stateEl = $('[data-answer-state]', root);
  const live = document.createElement('p');
  live.className = 'sr-only';
  live.setAttribute('aria-live', 'polite');
  root.append(live);
  const vEls = { lapse: $('video[data-clip="lapse"]', root), rupture: $('video[data-clip="rupture"]', root) };
  const auto = autoplayAllowed();
  let active = 'rupture', i = LAST, playing = false, timer = null, hold = false, visible = true, ended = !auto;

  const onFrame = (name) => (t) => {
    if (name !== active) return;
    const clip = D.clips[name];
    const src = srcTime(clip.timemap, t);
    headEl.style.left = `${(100 * Math.max(0, Math.min(D.duration, src))) / D.duration}%`;
    timeEl.textContent = name === 'rupture' ? `${src.toFixed(1)} s` : `${Math.round(src)} s`;
    const inRupture = name === 'rupture' && src >= D.rupture[0] && src <= D.rupture[1];
    flagEl.hidden = !inRupture;
    root.classList.toggle('is-rupture', inRupture);
  };
  const ctl = {
    lapse: managed(vEls.lapse, { root, auto, threshold: 0.2, onFrame: onFrame('lapse') }),
    rupture: managed(vEls.rupture, { root, auto, threshold: 0.2, onFrame: onFrame('rupture') }),
  };

  function useClip(name, { seekTo = null } = {}) {
    const changed = name !== active;
    active = name;
    for (const [k, c] of Object.entries(ctl)) {
      vEls[k].classList.toggle('is-on', k === name);
      if (k !== name) c.want(false);
    }
    speedEl.textContent = name === 'rupture' ? 'real time' : `${Math.round(D.clips.lapse.timemap[1][1] / D.clips.lapse.timemap[1][0])}×`;
    const c = ctl[name];
    if (seekTo != null && (changed || name === 'lapse')) c.seek(seekTo);
    c.want(playing);
    if (playing) c.play();
    onFrame(name)(c.video.currentTime || 0);
  }

  function render(n, { user = false } = {}) {
    i = n;
    root.dataset.step = D.steps[n];
    root.dataset.i = String(n);
    stepBtns.forEach((b, k) => { if (k === n) b.setAttribute('aria-current', 'step'); else b.removeAttribute('aria-current'); });
    stateEl.textContent = D.answer_state[n];
    const step = D.steps[n];
    if (n >= EVID) useClip('rupture', { seekTo: n === EVID ? D.rupture_start : null });
    else if (step === 'search') { useClip('lapse', { seekTo: lapseTime(D.search[0]) }); ctl.rupture.warm(); }
    else if (n === 0) useClip('lapse', { seekTo: 0 });
    else useClip('lapse');
    const label = stepBtns[n]?.textContent || step;
    if (user) live.textContent = `${label}. ${$(`.hstep[data-step="${step}"]`, root)?.textContent.replace(/\s+/g, ' ').trim() || ''}`;
  }
  /* playback time of the time-lapse at a source time (inverse of its single linear segment) */
  function lapseTime(src) {
    const tm = D.clips.lapse.timemap;
    for (let k = 0; k < tm.length - 1; k++) {
      const [a, sa] = tm[k], [b, sb] = tm[k + 1];
      if (src >= sa && src <= sb && sb > sa) return a + ((src - sa) / (sb - sa)) * (b - a);
    }
    return 0;
  }

  function schedule() {
    clearTimeout(timer);
    if (!playing || hold || !visible || ended || i >= LAST) return;
    timer = setTimeout(() => {
      render(i + 1);
      if (i >= LAST) { ended = true; sync(); return; }
      schedule();
    }, D.hold[i] || 3600);
  }
  const replayBtn = $('[data-act="replay"]', root);
  function sync() {
    setToggle(btn, playing);
    const done = ended && i === LAST && auto;
    root.classList.toggle('is-ended', done);
    if (replayBtn) {
      const hadFocus = document.activeElement === btn;
      replayBtn.hidden = !done;
      btn.hidden = done;
      if (done && hadFocus) replayBtn.focus({ preventScroll: true });
    }
  }
  function setPlaying(on) {
    playing = on;
    for (const [k, c] of Object.entries(ctl)) {
      if (k === active && on) c.play(); else if (k === active) c.pause(); else c.want(false);
    }
    sync();
    schedule();
  }

  btn.addEventListener('click', () => setPlaying(!playing));
  replayBtn?.addEventListener('click', () => {
    ended = false;
    render(0, { user: true });
    setPlaying(true);
    btn.focus();
  });
  stepBtns.forEach((b, k) => b.addEventListener('click', () => {
    if (k === 0 && ended) ended = false;      // "Question" after the end replays the figure
    if (k < LAST && playing) ended = false;
    render(k, { user: true });
    sync();
    schedule();
  }));
  root.addEventListener('keydown', (e) => {
    if (!e.target.closest('.stepper')) return;
    const d = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!d) return;
    e.preventDefault();
    const k = Math.max(0, Math.min(LAST, i + d));
    render(k, { user: true });
    stepBtns[k].focus();
    schedule();
  });
  // the pointer or keyboard focus on the step slider holds the current step (Pause / Replay do not)
  const bar = $('.stepper', root);
  const setHold = (on) => { hold = on; if (on) clearTimeout(timer); else schedule(); };
  bar.addEventListener('pointerenter', () => setHold(true));
  bar.addEventListener('pointerleave', () => setHold(false));
  bar.addEventListener('focusin', () => setHold(true));
  bar.addEventListener('focusout', (e) => { if (!bar.contains(e.relatedTarget)) setHold(false); });

  if ('IntersectionObserver' in window) {
    new IntersectionObserver((ents) => {
      visible = ents[0].intersectionRatio >= 0.2;
      if (visible) schedule(); else clearTimeout(timer);
    }, { threshold: [0, 0.2, 0.5] }).observe(root);
  }

  if (!auto) {          // reduced motion / Save-Data: the final state, a Play button for the clip
    render(LAST);
    playing = false;
    sync();
    root.dataset.ready = '1';
    return;
  }
  playing = true;
  ended = false;
  render(0);
  sync();
  root.dataset.ready = '1';
  schedule();
}
