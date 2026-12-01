/* Video on the page: muted, inline, looping clips cut from the benchmark videos (data/video.json).
   A clip plays only while it is on screen and pauses when it leaves; under prefers-reduced-motion or Save-Data nothing
   autoplays (the poster shows, with a Play button). Every clip has a visible, keyboard-accessible Play / Pause control. */
import { reduced } from './util.js';

export function autoplayAllowed() {
  const c = navigator.connection;
  return !reduced() && !(c && c.saveData);
}

/* source time of the clip at playback time t: "timemap" lists [clip time, source time] knots, linear between knots of the same
   segment (a repeated clip time starts a new segment; equal source times are a hold) */
export function srcTime(timemap, t) {
  if (!timemap || !timemap.length) return t;
  let best = null;
  for (let i = 0; i < timemap.length - 1; i++) {
    const [a, sa] = timemap[i], [b, sb] = timemap[i + 1];
    if (b <= a) continue;
    if (t >= a - 1e-6 && t <= b + 1e-6) best = sa + ((Math.min(Math.max(t, a), b) - a) / (b - a)) * (sb - sa);
  }
  if (best == null) best = t < timemap[0][0] ? timemap[0][1] : timemap[timemap.length - 1][1];
  return best;
}

/* the labelled Play / Pause button: [data-act="toggle"] with an icon pair and a <span> label */
export function setToggle(btn, playing) {
  if (!btn) return;
  btn.dataset.state = playing ? 'playing' : 'paused';
  btn.setAttribute('aria-label', playing ? 'Pause' : 'Play');
  const lab = btn.querySelector('span');
  if (lab) lab.textContent = playing ? 'Pause' : 'Play';
}

/* managed(video, { button, root, auto, threshold, onFrame }) -> controller
   - plays while `root` (default: the video) is at least `threshold` visible, pauses otherwise;
   - a pause by the user sticks until the user plays again;
   - onFrame(t) runs on every rendered frame while playing (playheads, time readouts). */
export function managed(video, { button = null, root = null, auto = autoplayAllowed(), threshold = 0.3, onFrame = null, onState = null } = {}) {
  video.muted = true;
  video.playsInline = true;
  let visible = false, userPaused = !auto, raf = 0, wantPlay = auto;
  const tick = () => {
    if (onFrame) onFrame(video.currentTime);
    if (!video.paused) raf = requestAnimationFrame(tick);
  };
  const state = () => { setToggle(button, !video.paused); if (onState) onState(!video.paused); };
  video.addEventListener('play', () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); state(); });
  video.addEventListener('pause', () => { cancelAnimationFrame(raf); if (onFrame) onFrame(video.currentTime); state(); });
  video.addEventListener('seeked', () => { if (onFrame) onFrame(video.currentTime); });
  video.addEventListener('loadedmetadata', () => { if (onFrame) onFrame(video.currentTime); });

  function play() {
    if (video.preload === 'none') video.preload = 'auto';
    const p = video.play();
    if (p && p.catch) p.catch(() => state());
  }
  function sync() {
    if (wantPlay && !userPaused && visible) play();
    else if (!video.paused) video.pause();
  }
  const ctl = {
    video,
    get playing() { return !video.paused; },
    get userPaused() { return userPaused; },
    play() { userPaused = false; wantPlay = true; if (visible) play(); else sync(); },
    pause() { userPaused = true; video.pause(); },
    toggle() { if (video.paused) ctl.play(); else ctl.pause(); },
    /* the owner may hold a clip that is visible but not active (e.g. the hero's second clip) */
    want(on) { wantPlay = on; sync(); },
    seek(t) {
      if (video.readyState >= 1) {
        if (Math.abs(video.currentTime - t) > 0.05) { try { video.currentTime = t; } catch (e) { /* not seekable yet */ } }
        return;
      }
      if (t < 0.05) return;                 // a fresh clip already starts at 0
      video.addEventListener('loadedmetadata', () => { try { video.currentTime = t; } catch (e) { /* ignore */ } }, { once: true });
      ctl.warm();
    },
    /* start buffering a clip that will be needed soon (never restarts a fetch that is under way) */
    warm() {
      if (video.preload === 'none') video.preload = 'auto';
      if (video.readyState === 0 && video.networkState !== 2) video.load();
    },
    get visible() { return visible; },
  };
  if (button) {
    button.addEventListener('click', () => ctl.toggle());
    state();
  }
  const target = root || video;
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver((ents) => {
      for (const e of ents) visible = e.isIntersecting && e.intersectionRatio >= threshold;
      sync();
    }, { threshold: [0, threshold, Math.min(1, threshold + 0.3)] });
    io.observe(target);
  } else { visible = true; sync(); }
  return ctl;
}
