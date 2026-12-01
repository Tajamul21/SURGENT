/* "Where did the agent look": one lane per trajectory on a shared video time axis, the verified evidence window drawn as light,
   the agents' input frames as ticks. Used by the explorer and the worked examples. */
import { h, win, tsec, mmss, bindTip, toolCat, catLetter, ttv } from './util.js';

function axisTicks(t0, t1, px) {
  const span = t1 - t0;
  const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600];
  const minGap = 64;
  let step = steps.find((s) => (px * s) / span >= minGap) || 900;
  const out = [];
  for (let t = Math.ceil(t0 / step) * step; t <= t1 + 1e-6; t += step) out.push(t);
  return { out, step };
}
const lab = (t, step) => (step >= 60 ? mmss(t) : `${tsec(t)} s`);

function pack(items) {
  const ends = [];
  for (const it of items.slice().sort((a, b) => a.w[0] - b.w[0])) {
    let r = ends.findIndex((e) => e <= it.w[0] + 1e-6);
    if (r < 0) { ends.push(it.w[1]); r = ends.length - 1; } else ends[r] = it.w[1];
    it.row = Math.min(r, 3);
  }
  return Math.min(4, Math.max(1, ends.length));
}

/* lanes: [{ name, title, ref, calls: [{ tool, w: [a, b] | null, failed, hit, idx, tip: () => content, onClick }] }] */
export function laneTimeline({ duration, t0 = 0, t1 = duration, lanes, evidence, inputTimes = [], stripTimes = [], label = '', compact = false }) {
  const span = Math.max(1e-6, t1 - t0);
  const pct = (t) => `${(100 * (Math.max(t0, Math.min(t1, t)) - t0)) / span}%`;
  const wid = (a, b) => `${(100 * (Math.min(t1, b) - Math.max(t0, a))) / span}%`;
  const root = h('div', { class: `tl tl--lanes${compact ? ' tl--compact' : ''}`, role: 'group', 'aria-label': label });
  const box = h('div', { class: 'lanes' });
  for (const ln of lanes) {
    const timed = ln.calls.filter((c) => c.w && c.w[1] >= t0 && c.w[0] <= t1);
    const untimed = ln.calls.filter((c) => !c.w);
    const rows = pack(timed);
    const track = h('div', { class: `lane__track${ln.ref ? ' lane__track--ref' : ''}`, style: { '--rows': String(rows) } });
    if (evidence) track.append(h('span', { class: 'lane__evid', style: { left: pct(evidence[0]), width: wid(evidence[0], evidence[1]) } }));
    if (!ln.ref && !ln.calls.length && !compact) track.append(h('span', { class: 'lane__empty' }, ln.empty || 'no tool call'));
    for (const c of timed) {
      const len = c.w[1] - c.w[0];
      const whole = len >= 0.98 * duration && t0 === 0 && t1 === duration;
      const point = len <= Math.max(2.2, span * 0.004);
      const L = (catLetter(toolCat(c.tool)) || 'x').toLowerCase();
      const cls = ['mk', `mk--${L}`, whole ? 'mk--whole' : point ? 'mk--point' : 'mk--bar', c.failed && 'mk--fail', c.hit && 'mk--hit'].filter(Boolean).join(' ');
      const left = point ? pct((c.w[0] + c.w[1]) / 2) : pct(c.w[0]);
      const b = h('button', { class: cls, type: 'button', tabindex: '-1', style: { left, width: point ? null : wid(c.w[0], c.w[1]), '--r': String(c.row || 0) },
        'aria-label': `${ln.name}, call ${c.idx}: ${c.tool || 'no valid tool call'}, ${win(c.w)}${c.failed ? ', failed' : ''}${c.hit ? ', reached the evidence window' : ''}` });
      if (c.tip) bindTip(b, c.tip);
      if (c.onClick) b.addEventListener('click', c.onClick);
      track.append(b);
    }
    const gutter = h('span', { class: 'lane__gutter', 'aria-hidden': untimed.length ? null : 'true' });
    if (untimed.length) {
      const sq = untimed.slice(0, 3).map((c) => {
        const L = (catLetter(toolCat(c.tool)) || 'x').toLowerCase();
        const b = h('button', { class: `gsq mk--${L}${c.failed ? ' gsq--fail' : ''}`, type: 'button', tabindex: '-1', 'aria-label': `${ln.name}, call ${c.idx}: ${c.tool || 'no valid tool call'}, no time window${c.failed ? ', failed' : ''}` });
        if (c.tip) bindTip(b, c.tip);
        if (c.onClick) b.addEventListener('click', c.onClick);
        return b;
      });
      gutter.append(...sq);
      if (untimed.length > 3) gutter.append(h('span', null, `+${untimed.length - 3}`));
      gutter.title = `${untimed.length} call${untimed.length > 1 ? 's' : ''} without a time window`;
    }
    box.append(h('div', { class: `lane${ln.ref ? ' lane--ref' : ''}` }, h('span', { class: 'lane__name', title: ln.title || ln.name }, ln.short || ln.name), track, gutter));
  }
  // ticks: the 32 input frames, the filmstrip frames taller
  const ticks = h('div', { class: 'lane__ticks', 'aria-hidden': 'true' });
  inputTimes.forEach((t, i) => {
    if (t < t0 || t > t1) return;
    const strip = stripTimes.some((x) => Math.abs(x - t) < 0.02);
    ticks.append(h('span', { class: `tl__tick${strip ? ' tl__tick--strip' : ''}`, style: { left: pct(t) }, 'data-i': String(i) }));
  });
  box.append(h('div', { class: 'lane lane--ticks' }, h('span'), ticks, h('span')));
  const ax = h('div', { class: 'lane__axis', 'aria-hidden': 'true' });
  root.append(box);
  box.append(h('div', { class: 'lane lane--axis' }, h('span'), ax, h('span')));
  // axis labels need the track width: fill after layout
  requestAnimationFrame(() => {
    const px = ax.clientWidth || 600;
    const { out, step } = axisTicks(t0, t1, px);
    ax.replaceChildren(...out.map((t, i) => h('span', { style: { left: pct(t) }, class: i === 0 && t <= t0 + 1e-6 ? 'is-first' : '' }, lab(t, step))));
  });
  return root;
}

/* the zoom range of the loupe: the evidence window with margins, wide enough to show the input frames around it */
export function loupeRange(ev, duration, inputTimes) {
  const w = ev[1] - ev[0];
  const pad = Math.max(10, 2 * w);
  let a = Math.max(0, ev[0] - pad), b = Math.min(duration, ev[1] + pad);
  const before = inputTimes.filter((t) => t < ev[0]).pop();
  const after = inputTimes.find((t) => t > ev[1]);
  if (before != null && before > a - 2 * pad) a = Math.max(0, Math.min(a, before - 3));
  if (after != null && after < b + 2 * pad) b = Math.min(duration, Math.max(b, after + 3));
  return [Math.floor(a), Math.ceil(b)];
}

export { ttv };
