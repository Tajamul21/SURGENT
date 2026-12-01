/* Hand-written SVG charts. Every value comes from data/results.json (the paper's published numbers; Fig. 10 per-model pairs
   computed from the released runs and checked against the paper's medians). Each chart has a hover / focus tooltip on every
   mark and a "Show data" table next to its source line. Coral = end-to-end, teal = with the verified evidence.
   * marks the proprietary VLMs, evaluated on the fixed 200-task subset (the others on all 1,905 tasks). */
import { $, h, s, fetchJSON, fmt, fmtInt, bindTip, ttv, debounce, errorPanel, labelOn } from './util.js';

const DATA = () => fetchJSON('data/results.json');

export async function mount(fig) {
  const body = $('.chart__body', fig);
  let R;
  try { R = await DATA(); } catch (e) {
    body.style.minHeight = '';
    body.replaceChildren(errorPanel('This chart could not be loaded.', () => { fig.dataset.mounted = ''; mount(fig); }));
    return;
  }
  const fn = CHARTS[fig.dataset.chart];
  if (!fn) return;
  let lastW = 0;
  const cap = $('figcaption', fig);
  const draw = () => {
    const w = Math.round(body.clientWidth);
    if (!w || w === lastW) return;
    lastW = w;
    const wasOpen = !!$('.more--data[open]', fig);
    body.replaceChildren(...fn(R, w));
    body.style.minHeight = '';
    // the "Show data" table sits on the source line under the chart (one line, not two)
    const data = $('.more--data', body);
    if (data && cap) {
      $('.more--data', cap)?.remove();
      if (wasOpen) data.open = true;
      cap.classList.add('cap--data');
      cap.append(data);
    }
  };
  draw();
  if ('ResizeObserver' in window) new ResizeObserver(debounce(draw, 100)).observe(body);
  document.addEventListener('themechange', () => { lastW = 0; draw(); });
}

/* ------------------------------------------------------------------ helpers */
function svgEl(w, hgt, label) {
  /* a group, not an image: its marks are focusable images with their own labels */
  return s('svg', { class: 'viz', viewBox: `0 0 ${w} ${hgt}`, width: w, height: hgt, role: 'group', 'aria-label': label });
}
const lin = (d0, d1, r0, r1) => (x) => r0 + ((x - d0) / (d1 - d0)) * (r1 - r0);
function text(x, y, str, cls = '', anchor = 'start', extra = {}) {
  return s('text', { x, y, class: cls, 'text-anchor': anchor, 'dominant-baseline': 'middle', ...extra }, str);
}
function legend(items) {
  return h('ul', { class: 'legend' }, items.map(([kind, varName, label]) => h('li', null, h('i', { class: kind, style: { '--c': `var(${varName})` } }), label)));
}
function dataTable(head, rows) {
  return h('details', { class: 'more more--data' }, h('summary', null, h('span', null, 'Show data')),
    h('div', { class: 'more__in' }, h('div', { class: 'scroller' }, h('table', { class: 'dtable' },
      h('thead', null, h('tr', null, head.map((x) => h('th', { scope: 'col' }, x)))),
      h('tbody', null, rows.map((r) => h('tr', null, r.map((x, i) => (i === 0 ? h('th', { scope: 'row' }, x) : h('td', null, x))))))))));
}
/* marks share one tab stop; arrow keys move between them; each shows its tooltip on hover and focus */
function roving(marks) {
  marks.forEach((m, i) => {
    m.setAttribute('tabindex', i === 0 ? '0' : '-1');
    m.addEventListener('keydown', (e) => {
      const d = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
      if (!d) return;
      e.preventDefault();
      const n = marks[(i + d + marks.length) % marks.length];
      m.setAttribute('tabindex', '-1'); n.setAttribute('tabindex', '0'); n.focus();
    });
  });
}
function hit(x, y, w, hgt, label, tipFn) {
  const r = s('rect', { x, y, width: Math.max(w, 1), height: hgt, class: 'hit', 'aria-label': label, role: 'img' });
  bindTip(r, tipFn);
  return r;
}
function xAxis(g, x, ticks, y0, y1, fmtTick) {
  for (const t of ticks) {
    g.append(s('line', { x1: x(t), x2: x(t), y1: y0, y2: y1, class: 'gridline' }));
    g.append(text(x(t), y1 + 12, fmtTick(t), 't-tick', 'middle'));
  }
}
/* a horizontal bar from the baseline, 4 px rounded data end, square at the baseline */
function hbar(x0, y, x1, hgt, cls) {
  const w = Math.max(0, x1 - x0), r = Math.min(4, w / 2, hgt / 2);
  return s('path', { class: cls, d: `M${x0} ${y}H${x1 - r}q${r} 0 ${r} ${r}V${y + hgt - r}q0 ${r} -${r} ${r}H${x0}Z` });
}
/* a vertical column from the baseline y0 up to y1 */
function vcol(x, y0, y1, w, cls) {
  const r = Math.min(4, w / 2, Math.max(0, y0 - y1) / 2);
  return s('path', { class: cls, d: `M${x} ${y0}V${y1 + r}q0 -${r} ${r} -${r}H${x + w - r}q${r} 0 ${r} ${r}V${y0}Z` });
}
const groupsOf = (R) => R.groups.map((g) => ({ ...g, rows: R.views.main.rows.filter((r) => r.group === g.id) }));
const evalOn = (R, prop) => R.models.find((m) => (prop ? m.group === 'proprietary' : m.group !== 'proprietary'))?.evaluated_on || '';

/* ------------------------------------------------------------------ Results: Ans Acc vs Summ. for the 17 agents (Table 4) */
function dumbbell(R, W) {
  const narrow = W < 640;
  const gap = Object.fromEntries(R.tables.table16.rows.map((r) => [r.model, r.values.gap]));
  const lw = narrow ? 118 : 196, rw = narrow ? 50 : 150, top = 34, rh = narrow ? 24 : 26, gh = 30;
  const groups = groupsOf(R);
  const H = top + groups.length * gh + R.views.main.rows.length * rh + 30;
  const x = lin(0, 100, lw, W - rw);
  const svg = svgEl(W, H, `Ans Acc and Summ. of the ${R.views.main.rows.length} agents (Table 4).`);
  const g0 = s('g');
  xAxis(g0, x, [0, 20, 40, 60, 80, 100], top - 6, H - 22, (t) => `${t}%`);
  svg.append(g0);
  if (!narrow) {
    svg.append(text(W - rw + 18, top - 18, 'Ans → Summ.', 't-head'));
    svg.append(text(W - 4, top - 18, 'gap', 't-head', 'end'));
  } else svg.append(text(W - 2, top - 18, 'gap', 't-head', 'end'));
  const marks = [];
  let y = top;
  for (const g of groups) {
    svg.append(text(0, y + gh / 2 + 3, g.label, 't-group'));
    y += gh;
    for (const r of g.rows) {
      const a = r.values.Ans, sm = r.values.Summ, cy = y + rh / 2;
      const prop = r.group === 'proprietary';
      svg.append(s('line', { x1: x(0), x2: W - rw, y1: cy, y2: cy, class: 'rowline' }));
      svg.append(text(lw - 12, cy, `${r.name}${prop ? ' *' : ''}`, 't-name', 'end'));
      svg.append(s('line', { x1: x(Math.min(a, sm)), x2: x(Math.max(a, sm)), y1: cy, y2: cy, class: 's-link', 'stroke-width': 2 }));
      svg.append(s('circle', { cx: x(a), cy, r: 5, class: 'f-end ring-sheet' }));
      svg.append(s('circle', { cx: x(sm), cy, r: 5, class: 'f-ver ring-sheet' }));
      const gp = gap[r.model];
      if (!narrow) svg.append(text(W - rw + 18, cy, `${fmt(a)} → ${fmt(sm)}`, 't-val'));
      if (gp != null) svg.append(text(W - 4, cy, `${gp >= 0 ? '+' : ''}${fmt(gp)}`, 't-gap', 'end'));
      const m = hit(0, y, W, rh, `${r.name}: Ans Acc ${fmt(a)}%, Summ. ${fmt(sm)}%`,
        () => ttv(`${fmt(a)}% → ${fmt(sm)}%`, `${r.name}${prop ? ' (200-task subset)' : ''}`, gp != null ? `${gp >= 0 ? '+' : ''}${fmt(gp)} points with the verified evidence (Table 16)` : ''));
      marks.push(m); svg.append(m);
      y += rh;
    }
  }
  roving(marks);
  return [legend([['dt2', '--coral', 'End-to-end (Ans Acc)'], ['dt2', '--teal', 'From the verified evidence (Summ.)'], ['ast', '--ink', `* proprietary VLMs, on the ${evalOn(R, true)}; the others on ${evalOn(R, false)}`]]), svg,
    dataTable(['Model', 'Group', 'Ans Acc (%)', 'Summ. (%)', 'Gap (Table 16)'],
      R.views.main.rows.map((r) => [r.name, R.groups.find((g) => g.id === r.group).label, fmt(r.values.Ans), fmt(r.values.Summ), gap[r.model] != null ? fmt(gap[r.model]) : '–']))];
}

/* ------------------------------------------------------------------ finding 1: the 17 Ans Acc values on one line */
function numberline(R, W) {
  const rows = R.views.main.rows;
  const prop = rows.filter((r) => r.group === 'proprietary');
  const open = rows.filter((r) => r.group !== 'proprietary');
  const hd = R.headline;
  const [lo, hi] = hd.open_weight_ans_range, med = hd.open_weight_ans_median;
  const narrow = W < 520;
  const lw = narrow ? 0 : 118, top = narrow ? 34 : 30, lane = 60;
  const H = top + 2 * lane + 22;
  const x = lin(0, 50, lw + 8, W - 8);
  const svg = svgEl(W, H, `Ans Acc: proprietary ${prop.map((r) => `${r.name} ${fmt(r.values.Ans)}%`).join(', ')}; open-weight ${fmt(lo)}–${fmt(hi)}%, median ${fmt(med)}%.`);
  xAxis(svg, x, [0, 10, 20, 30, 40, 50], top - 14, H - 22, (t) => `${t}%`);
  const marks = [];
  const lanes = [[`Proprietary *`, prop, top + lane * 0.5], ['Open-weight', open, top + lane * 1.5]];
  for (const [lab, , cy] of lanes) {
    if (!narrow) svg.append(text(lw - 4, cy, lab, 't-name', 'end'));   // on phones the legend names the two lanes
    svg.append(s('line', { x1: x(0), x2: x(50), y1: cy, y2: cy, class: 'axisline' }));
  }
  const cyO = lanes[1][2], cyP = lanes[0][2];
  svg.append(s('rect', { x: x(lo), y: cyO - 9, width: x(hi) - x(lo), height: 18, rx: 3, class: 'f-band' }));
  svg.append(s('line', { x1: x(med), x2: x(med), y1: cyO - 13, y2: cyO + 13, class: 's-ink', 'stroke-width': 2 }));
  svg.append(text(x(med), cyO + 26, `median ${fmt(med)}%`, 't-note', 'middle'));
  svg.append(text(x(lo), cyO - 21, `${fmt(lo)}–${fmt(hi)}%`, 't-note'));
  for (const r of open) {
    const v = r.values.Ans;
    svg.append(s('circle', { cx: x(v), cy: cyO, r: 4.5, class: 'f-muted ring-sheet' }));
    const m = hit(x(v) - 6, cyO - 12, 12, 24, `${r.name}: ${fmt(v)}%`, () => ttv(`${fmt(v)}%`, `${r.name} · Ans Acc`, `On ${evalOn(R, false)}`));
    marks.push(m); svg.append(m);
  }
  const placed = { up: [], down: [] };
  prop.slice().sort((a, b) => b.values.Ans - a.values.Ans).forEach((r) => {
    const v = r.values.Ans, cx = x(v);
    svg.append(s('circle', { cx, cy: cyP, r: 6, class: 'f-end ring-sheet' }));
    const label = `${r.name} ${fmt(v)}%`, wEst = label.length * 6.3;
    // candidate boxes: above or below, right-aligned at the dot, centred, left-aligned
    const cands = [];
    for (const side of ['up', 'down']) for (const anchor of ['end', 'middle', 'start']) {
      const x0 = anchor === 'end' ? cx + 8 - wEst : anchor === 'middle' ? cx - wEst / 2 : cx - 8;
      cands.push({ side, anchor, x0, x1: x0 + wEst });
    }
    const ok = (c) => c.x0 >= 0 && c.x1 <= W && placed[c.side].every(([a, b]) => c.x1 + 6 < a || c.x0 - 6 > b);
    const c = cands.find(ok) || cands[0];
    placed[c.side].push([c.x0, c.x1]);
    const tx = c.anchor === 'end' ? cx + 8 : c.anchor === 'middle' ? cx : cx - 8;
    svg.append(text(tx, cyP + (c.side === 'up' ? -16 : 17), label, 't-lab', c.anchor));
    const m = hit(cx - 8, cyP - 12, 16, 24, `${r.name}: ${fmt(v)}%`, () => ttv(`${fmt(v)}%`, `${r.name} · Ans Acc`, `On the ${evalOn(R, true)}`));
    marks.push(m); svg.append(m);
  });
  roving(marks);
  return [svg, legend([['dt2', '--coral', `Proprietary VLMs (* ${evalOn(R, true)})`], ['dt2', '--mark-muted', `Open-weight and medical VLMs (${evalOn(R, false)})`]]),
    dataTable(['Model', 'Ans Acc (%)', 'Tasks'], rows.slice().sort((a, b) => b.values.Ans - a.values.Ans).map((r) => [r.name, fmt(r.values.Ans), fmtInt(r.n)]))];
}

/* ------------------------------------------------------------------ finding 2: evidence sparsity (Fig. 4a) */
function fig4a(R, W) {
  const d = R.charts.fig4a_evidence_sparsity;
  const H = 260, l = 42, r = W < 480 ? 46 : 70, t = 24, b = 46;
  const x = lin(0, d.bins.length - 1, l + 24, W - r - 16);
  const y = lin(0, 100, H - b, t);
  const svg = svgEl(W, H, `End-to-end accuracy ${d.end_to_end.map((v) => fmt(v)).join(', ')}% and from the verified evidence ${d.verified_evidence.map((v) => fmt(v)).join(', ')}% for evidence windows covering ${d.bins.join(', ')}% of the video.`);
  for (const tk of [0, 25, 50, 75, 100]) {
    svg.append(s('line', { x1: l, x2: W - r + 6, y1: y(tk), y2: y(tk), class: 'gridline' }));
    svg.append(text(l - 8, y(tk), `${tk}%`, 't-tick', 'end'));
  }
  d.bins.forEach((bn, i) => svg.append(text(x(i), H - b + 18, `${bn.replace('-', '–')}%`, 't-tick', 'middle')));
  svg.append(text((l + W - r) / 2, H - 8, 'share of the video covered by the evidence window', 't-note', 'middle'));
  const marks = [];
  for (const [k, vals, lab] of [['end', d.end_to_end, 'End-to-end'], ['ver', d.verified_evidence, 'From the verified evidence']]) {
    svg.append(s('polyline', { points: vals.map((v, i) => `${x(i)},${y(v)}`).join(' '), fill: 'none', class: `s-${k}`, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    vals.forEach((v, i) => {
      svg.append(s('circle', { cx: x(i), cy: y(v), r: 4.5, class: `f-${k} ring-sheet` }));
      if (i === 0 || i === vals.length - 1) svg.append(text(x(i) + (i === 0 ? 6 : 10), y(v) - 14, `${fmt(v)}%`, 't-val', 'start'));
      const m = hit(x(i) - 12, y(v) - 12, 24, 24, `${lab}, ${d.bins[i]}%: ${fmt(v)}%`, () => ttv(`${fmt(v)}%`, lab, `Evidence window covers ${d.bins[i].replace('-', '–')}% of the video`));
      marks.push(m); svg.append(m);
    });
  }
  roving(marks);
  return [svg, legend([['ln2', '--coral', 'End-to-end'], ['ln2', '--teal', 'From the verified evidence']]),
    dataTable(['Evidence window covers', 'End-to-end (%)', 'Verified evidence (%)'], d.bins.map((bn, i) => [`${bn.replace('-', '–')}% of the video`, fmt(d.end_to_end[i]), fmt(d.verified_evidence[i])]))];
}

/* ------------------------------------------------------------------ finding 2: by question source (Fig. 10) */
function fig10(R, W) {
  const d = R.charts.fig10_by_question_type;
  const open = Object.entries(d.models).filter(([, m]) => m.group !== 'proprietary');
  const narrow = W < 560;
  const lw = narrow ? 0 : 156, rw = 54, t = narrow ? 6 : 12, rh = narrow ? 86 : 70, H = t + d.types.length * rh + 30;
  const x = lin(0, 100, lw + 6, W - rw);
  const svg = svgEl(W, H, `Median open-weight accuracy by question type, end to end and from the verified evidence; median gains ${d.types.map((tp) => `${tp.name} +${fmt(d.median_open.by_type[tp.id].gain_paper)}`).join(', ')}.`);
  xAxis(svg, x, [0, 25, 50, 75, 100], t, H - 22, (v) => `${v}%`);
  const marks = [];
  d.types.forEach((tp, i) => {
    const y0 = t + i * rh;
    const cy = y0 + (narrow ? 52 : rh / 2);
    if (narrow) svg.append(text(x(0), y0 + 14, tp.name, 't-name'));
    else svg.append(text(lw - 10, cy, tp.name, 't-name', 'end'));
    open.forEach(([, m], j) => {
      const bt = m.by_type[tp.id];
      if (!bt) return;
      const yy = cy - 16 + (32 * j) / (open.length - 1);
      svg.append(s('line', { x1: x(bt.ans), x2: x(bt.summ), y1: yy, y2: yy, class: 's-faint', 'stroke-width': 1 }));
      const m2 = hit(Math.min(x(bt.ans), x(bt.summ)) - 3, yy - 1.2, Math.abs(x(bt.summ) - x(bt.ans)) + 6, 2.4, `${m.name}, ${tp.name}: end to end ${fmt(bt.ans)}%, from the verified evidence ${fmt(bt.summ)}%`,
        () => ttv(`${fmt(bt.ans)}% → ${fmt(bt.summ)}%`, `${m.name} · ${tp.name}`, `${fmtInt(bt.n)} questions`));
      marks.push(m2); svg.append(m2);
    });
    const md = d.median_open.by_type[tp.id];
    svg.append(s('line', { x1: x(md.median_ans), x2: x(md.median_summ), y1: cy, y2: cy, class: 's-ink', 'stroke-width': 2.5, 'stroke-linecap': 'round' }));
    svg.append(s('circle', { cx: x(md.median_ans), cy, r: 6, class: 'f-end ring-sheet' }));
    svg.append(s('circle', { cx: x(md.median_summ), cy, r: 6, class: 'f-ver ring-sheet' }));
    svg.append(text(W - 2, cy, `+${fmt(md.gain_paper)}`, 't-gap', 'end'));
    const mm = hit(x(md.median_ans) - 8, cy - 10, x(md.median_summ) - x(md.median_ans) + 16, 20, `${tp.name}: median gain +${fmt(md.gain_paper)} points`,
      () => ttv(`+${fmt(md.gain_paper)} points`, `${tp.name}: median of the ${open.length} open-weight models`, 'End-to-end median (coral) to verified-evidence median (teal)'));
    marks.push(mm); svg.append(mm);
  });
  roving(marks);
  const rows = [];
  for (const [, m] of open) for (const tp of d.types) { const bt = m.by_type[tp.id]; if (bt) rows.push([m.name, tp.name, fmt(bt.ans), fmt(bt.summ), fmtInt(bt.n)]); }
  return [svg, legend([['dt2', '--coral', 'End-to-end median'], ['dt2', '--teal', 'Verified-evidence median'], ['ln2', '--mark-faint', `Each of the ${open.length} open-weight models`]]),
    dataTable(['Model', 'Question type', 'End-to-end (%)', 'Verified evidence (%)', 'Questions'], rows)];
}

/* ------------------------------------------------------------------ finding 3: grounded share (Fig. 12a) */
function fig12a(R, W) {
  const d = R.charts.fig12a_grounded_share;
  const rows = d.rows.slice().sort((a, b) => b.share_pct - a.share_pct);
  const emph = new Set(['claude-opus-5.5', 'gpt-6-astra']);
  const groupOf = Object.fromEntries(R.views.main.rows.map((r) => [r.model, r.group]));
  const lw = W < 480 ? 120 : 140, rw = 40, top = 24, rh = 20, n = rows.length, H = top + n * rh + 26;
  const x = lin(0, 100, lw, W - rw);
  const svg = svgEl(W, H, `Share of right answers that are grounded, from ${rows[0].share_pct}% (${rows[0].name}) to ${rows[n - 1].share_pct}% (${rows[n - 1].name}).`);
  xAxis(svg, x, [0, 25, 50, 75, 100], top - 6, H - 20, (t) => `${t}%`);
  const marks = [];
  rows.forEach((r, i) => {
    const y = top + i * rh;
    const em = emph.has(r.model);
    const prop = groupOf[r.model] === 'proprietary';
    svg.append(text(lw - 8, y + rh / 2, `${r.name}${prop ? ' *' : ''}`, em ? 't-name' : 't-name t-dim', 'end'));
    svg.append(hbar(x(0), y + 4, x(r.share_pct), rh - 8, em ? 'f-ver' : 'f-muted'));
    svg.append(text(x(r.share_pct) + 6, y + rh / 2, `${r.share_pct}%`, em ? 't-val' : 't-tick'));
    const m = hit(0, y, W, rh, `${r.name}: ${r.share_pct}%`, () => ttv(`${r.share_pct}%`, `${r.name}: right answers that are grounded`,
      prop ? `Its right answers on the ${evalOn(R, true)}` : `Its right answers on ${evalOn(R, false)}`));
    marks.push(m); svg.append(m);
  });
  roving(marks);
  return [legend([['dt2', '--teal', 'Claude-Opus-5.5 and GPT-6 Astra'], ['ast', '--ink', `* proprietary VLMs, on the ${evalOn(R, true)}; the others on ${evalOn(R, false)}`]]), svg,
    dataTable(['Model', 'Evaluated on', 'Grounded share of right answers (%)'], rows.map((r) => [r.name, groupOf[r.model] === 'proprietary' ? evalOn(R, true) : evalOn(R, false), String(r.share_pct)]))];
}

/* ------------------------------------------------------------------ finding 4: where the chain breaks (Fig. 5), a tall segmented bar */
function fig5(R, W) {
  const d = R.charts.fig5_first_break_pooled_open;
  const H = 120, top = 40, bh = 28;
  const x = lin(0, 100, 0, W);
  const svg = svgEl(W, H, `First break of wrong open-weight episodes: ${d.rows.map((r) => `${r.label} ${fmt(r.share_pct)}%`).join(', ')}; ${fmt(d.before_any_tool_output_pct)}% before any tool output.`);
  let acc = 0;
  const marks = [];
  d.rows.forEach((r, i) => {
    const x0 = x(acc) + (i ? 1 : 0), x1 = x(acc + r.share_pct) - (i < d.rows.length - 1 ? 1 : 0);
    svg.append(s('rect', { x: x0, y: top, width: Math.max(1, x1 - x0), height: bh, rx: 4, class: `f-chain-${i + 1}` }));
    const label = `${fmt(r.share_pct)}%`;
    if (x1 - x0 > label.length * 7.4 + 14) svg.append(text(x0 + 8, top + bh / 2, label, 't-in', 'start', { style: { fill: labelOn(`--chain-${i + 1}`) } }));
    const m = hit(x0, top - 4, x1 - x0, bh + 8, `${r.label}: ${fmt(r.share_pct)}%`, () => ttv(`${fmt(r.share_pct)}%`, r.label, r.definition));
    marks.push(m); svg.append(m);
    acc += r.share_pct;
  });
  const b1 = x(d.rows[0].share_pct + d.rows[1].share_pct);
  svg.append(s('path', { d: `M${x(0) + 1} ${top - 6} V${top - 13} H${b1 - 1} V${top - 6}`, fill: 'none', class: 's-ink', 'stroke-width': 1.5 }));
  svg.append(text(x(0) + 2, top - 24, `${fmt(d.before_any_tool_output_pct)}% fail before any tool output`, 't-strong'));
  svg.append(text(0, top + bh + 22, W < 520 ? 'Share of wrong open-weight episodes' : 'Share of wrong open-weight episodes, by the first reason that matches', 't-note'));
  roving(marks);
  return [svg, legend(d.rows.map((r, i) => ['sw2', `--chain-${i + 1}`, `${r.label} ${fmt(r.share_pct)}%`])),
    dataTable(['First break', 'Share of wrong open-weight episodes (%)'], d.rows.map((r) => [r.label, fmt(r.share_pct)]))];
}

/* ------------------------------------------------------------------ finding 5: question only, frames, tools (Table 15) */
function table15(R, W) {
  const v = R.views.no_tool;
  const cols = v.columns;
  const label = (c) => v.column_meta[c].label;
  const prior = v.answer_prior.subset200;
  const emph = new Set(['claude-opus-5.5', 'gemma-4-31b-it']);
  const H = 300, l = 40, r = W < 520 ? 100 : 136, t = 26, b = 48;
  const x = lin(0, cols.length - 1, l + 28, W - r);
  const y = lin(0, 50, H - b, t);
  const svg = svgEl(W, H, `Ans Acc on the 200-task subset from the question alone, with the 32 frames, and as an agent, for ${v.rows.length} models; answer prior ${fmt(prior)}%.`);
  for (const tk of [0, 10, 20, 30, 40, 50]) {
    svg.append(s('line', { x1: l, x2: W - r + 12, y1: y(tk), y2: y(tk), class: 'gridline' }));
    svg.append(text(l - 8, y(tk), `${tk}%`, 't-tick', 'end'));
  }
  cols.forEach((c, i) => {
    const parts = label(c).split(' (');
    svg.append(text(x(i), H - b + 18, parts[0], 't-name t-sm', 'middle'));
    if (parts[1]) svg.append(text(x(i), H - b + 33, `(${parts[1]}`, 't-tick', 'middle'));
  });
  svg.append(s('line', { x1: l, x2: W - r + 12, y1: y(prior), y2: y(prior), class: 'refline refline--muted' }));
  svg.append(text(l + 4, y(prior) - 9, `answer prior ${fmt(prior)}%`, 't-note'));
  const order = v.rows.slice().sort((a, b2) => emph.has(a.model) - emph.has(b2.model));
  const marks = [];
  for (const row of order) {
    const em = emph.has(row.model);
    const pts = cols.map((c, i) => [x(i), y(row.values[c])]);
    svg.append(s('polyline', { points: pts.map((p) => p.join(',')).join(' '), fill: 'none', class: em ? 's-ink' : 's-faint', 'stroke-width': em ? 2 : 1.25 }));
    pts.forEach(([px, py], i) => {
      svg.append(s('circle', { cx: px, cy: py, r: em ? 4.5 : 3.2, class: `${em ? 'f-ink' : 'f-muted'} ring-sheet` }));
      const val = row.values[cols[i]];
      const m = hit(px - 12, py - 12, 24, 24, `${row.name}, ${label(cols[i])}: ${fmt(val)}%`, () => ttv(`${fmt(val)}%`, `${row.name} · ${label(cols[i])}`));
      marks.push(m); svg.append(m);
      if (em) svg.append(text(px, py - 12, fmt(val), 't-val', 'middle'));
    });
    if (em) svg.append(text(pts[pts.length - 1][0] + 10, pts[pts.length - 1][1] + (row.model === 'claude-opus-5.5' ? 0 : 2), row.name, 't-lab'));
  }
  roving(marks);
  return [svg, legend([['ln2', '--ink', 'Claude-Opus-5.5 and Gemma-4-31B'], ['ln2', '--mark-faint', `The other ${v.rows.length - 2} models of Table 15`]]),
    dataTable(['Model', ...cols.map(label)], v.rows.map((r2) => [r2.name, ...cols.map((c) => fmt(r2.values[c]))]))];
}

/* ------------------------------------------------------------------ finding 6: adverse events (Fig. 4c) */
function fig4c(R, W) {
  const d = R.charts.fig4c_adverse_events;
  const H = 260, l = 40, r = 8, t = 24, b = 50;
  const gw = (W - l - r) / d.groups.length;
  const y = lin(0, 100, H - b, t);
  const svg = svgEl(W, H, `Pooled open-weight accuracy: ${d.groups.map((g, i) => `${g} ${fmt(d.end_to_end[i])}% end to end, ${fmt(d.verified_evidence[i])}% from the verified evidence`).join('; ')}.`);
  for (const tk of [0, 25, 50, 75, 100]) {
    svg.append(s('line', { x1: l, x2: W - r, y1: y(tk), y2: y(tk), class: 'gridline' }));
    svg.append(text(l - 8, y(tk), `${tk}%`, 't-tick', 'end'));
  }
  const bw = Math.min(24, gw * 0.28);
  const marks = [];
  d.groups.forEach((g, i) => {
    const cx = l + gw * (i + 0.5);
    [['end', d.end_to_end[i], 'End to end'], ['ver', d.verified_evidence[i], 'From the verified evidence']].forEach(([k, v], j) => {
      const bx = cx + (j ? 1 : -bw - 1);
      svg.append(vcol(bx, y(0), y(v), bw, `f-${k}`));
      svg.append(text(bx + bw / 2, y(v) - 10, fmt(v), 't-val', 'middle'));
      const m = hit(bx - 2, y(v) - 20, bw + 4, y(0) - y(v) + 20, `${g}, ${k === 'end' ? 'end to end' : 'from the verified evidence'}: ${fmt(v)}%`, () => ttv(`${fmt(v)}%`, `${g} questions (n = ${fmtInt(d.n[i])})`, `${k === 'end' ? 'End to end' : 'From the verified evidence'}; ${d.group_definitions[g]}`));
      marks.push(m); svg.append(m);
    });
    svg.append(text(cx, H - b + 18, g, 't-name', 'middle'));
    svg.append(text(cx, H - b + 34, `n = ${fmtInt(d.n[i])}`, 't-tick', 'middle'));
  });
  roving(marks);
  return [svg, legend([['sw2', '--coral', 'End-to-end'], ['sw2', '--teal', 'From the verified evidence']]),
    dataTable(['Group', 'Questions', 'End-to-end (%)', 'Verified evidence (%)'], d.groups.map((g, i) => [g, fmtInt(d.n[i]), fmt(d.end_to_end[i]), fmt(d.verified_evidence[i])]))];
}

/* ------------------------------------------------------------------ finding 7: reasoning quality (Table 4) */
function reasoning(R, W) {
  const rows = R.views.main.rows;
  const metrics = ['EG', 'SWC', 'IAF', 'CFR'];
  const lw = 50, r = 14, t = 20, rh = 58, H = t + metrics.length * rh + 22;
  const x = lin(0, 100, lw, W - r);
  const lead = rows.find((q) => q.model === 'claude-opus-5.5');
  const svg = svgEl(W, H, `EG, SWC, IAF and CFR of the 17 agents; Claude-Opus-5.5 leads all four (${metrics.map((m) => `${m} ${fmt(lead.values[m])}`).join(', ')}).`);
  xAxis(svg, x, [0, 25, 50, 75, 100], t - 8, H - 20, (v) => String(v));
  const marks = [];
  metrics.forEach((mt, i) => {
    const cy = t + i * rh + rh / 2;
    svg.append(text(lw - 12, cy, mt, 't-strong t-mono', 'end'));
    svg.append(s('line', { x1: x(0), x2: x(100), y1: cy, y2: cy, class: 'axisline' }));
    for (const row of rows.slice().sort((a, b) => a.values[mt] - b.values[mt])) {
      const v = row.values[mt];
      const em = row.model === 'claude-opus-5.5' || (mt === 'EG' && row.model === 'glm-4.6v-flash');
      const prop = row.group === 'proprietary';
      svg.append(s('circle', { cx: x(v), cy, r: em ? 5.5 : 4, class: em ? 'f-ink ring-sheet' : prop ? 'f-hollow' : 'f-muted ring-sheet' }));
      const below = row.model === 'glm-4.6v-flash';
      if (em) svg.append(text(x(v), cy + (below ? 17 : -15), `${row.name}${prop ? ' *' : ''} ${fmt(v)}`, 't-lab', x(v) > W - 150 ? 'end' : 'middle'));
      const m = hit(x(v) - 6, cy - 12, 12, 24, `${row.name}, ${mt}: ${fmt(v)}`, () => ttv(fmt(v), `${row.name} · ${R.columns[mt].name}`,
        `Judge score, 0–100; on ${prop ? `the ${evalOn(R, true)}` : evalOn(R, false)}`));
      marks.push(m); svg.append(m);
    }
  });
  roving(marks);
  return [svg, legend([['dt2', '--ink', 'Claude-Opus-5.5 * (and GLM-4.6V-Flash on EG)'], ['ring2', '--mark-muted', 'Other proprietary VLMs *'], ['dt2', '--mark-muted', 'Other open-weight and medical VLMs'],
    ['ast', '--ink', `* on the ${evalOn(R, true)}; the others on ${evalOn(R, false)}`]]),
    dataTable(['Model', 'Evaluated on', ...metrics], rows.map((r2) => [r2.name, r2.group === 'proprietary' ? evalOn(R, true) : evalOn(R, false), ...metrics.map((m) => fmt(r2.values[m]))]))];
}

/* ------------------------------------------------------------------ finding 8: medical vs general open-weight models */
function medical(R, W) {
  const rows = R.views.main.rows.filter((r) => r.group !== 'proprietary');
  const groups = [['General open-weight', rows.filter((r) => r.group !== 'medical')], ['Medical', rows.filter((r) => r.group === 'medical')]];
  const narrow = W < 520;
  const lw = narrow ? 8 : 142, r = 18, t = narrow ? 34 : 28, rh = narrow ? 70 : 62, H = t + groups.length * rh + 24;
  const x = lin(15, 35, lw, W - r);
  const bestMed = groups[1][1].slice().sort((a, b) => b.values.Ans - a.values.Ans)[0];
  const svg = svgEl(W, H + 16, `Ans Acc of the general and medical open-weight models; best medical ${bestMed.name} ${fmt(bestMed.values.Ans)}%.`);
  xAxis(svg, x, [15, 20, 25, 30, 35], t - 14, H - 20, (v) => `${v}%`);
  svg.append(text((x(15) + x(35)) / 2, H + 8, 'End-to-end Ans Acc (%), all 1,905 tasks', 't-note', 'middle'));
  svg.append(s('line', { x1: x(bestMed.values.Ans), x2: x(bestMed.values.Ans), y1: t + 4, y2: t + rh * 2 - 4, class: 'refline refline--muted' }));
  const marks = [];
  groups.forEach(([lab, list], i) => {
    const cy = t + i * rh + rh / 2;
    if (narrow) svg.append(text(x(15), cy - 26, lab, 't-group'));
    else svg.append(text(lw - 12, cy, lab, 't-name', 'end'));
    svg.append(s('line', { x1: x(15), x2: x(35), y1: cy, y2: cy, class: 'axisline' }));
    list.forEach((row, j) => {
      const v = row.values.Ans;
      const em = row.model === bestMed.model;
      const jitter = ((j % 3) - 1) * 6;
      svg.append(s('circle', { cx: x(v), cy: cy + jitter, r: em ? 6 : 4.5, class: `${em ? 'f-ink' : 'f-muted'} ring-sheet` }));
      if (em) svg.append(text(x(v) + 9, cy - 16, `${row.name} ${fmt(v)}%`, 't-lab', 'start'));
      const m = hit(x(v) - 8, cy + jitter - 12, 16, 24, `${row.name}: ${fmt(v)}%`, () => ttv(`${fmt(v)}%`, `${row.name} · Ans Acc`, lab));
      marks.push(m); svg.append(m);
    });
  });
  roving(marks);
  return [svg, dataTable(['Model', 'Group', 'Ans Acc (%)'], rows.map((r2) => [r2.name, r2.group === 'medical' ? 'Medical' : 'General open-weight', fmt(r2.values.Ans)]))];
}

/* ------------------------------------------------------------------ finding 4: self-written tool responses (Table 18) */
function selfwritten(R, W) {
  const t = R.tables.table18;
  const rows = t.rows.filter((r) => r.group !== 'proprietary').sort((a, b) => b.values.self_written_pct - a.values.self_written_pct);
  const over = rows.filter((r) => r.values.self_written_pct > 80).length;
  const lw = W < 480 ? 112 : 132, rw = 46, top = 22, rh = 19, H = top + rows.length * rh + 24;
  const x = lin(0, 100, lw, W - rw);
  const svg = svgEl(W, H, `Share of failed calls with a self-written tool response, open-weight models: ${rows.map((r) => `${r.name} ${fmt(r.values.self_written_pct)}%`).join(', ')}.`);
  xAxis(svg, x, [0, 25, 50, 75, 100], top - 6, H - 20, (v) => `${v}%`);
  const marks = [];
  rows.forEach((r, i) => {
    const y = top + i * rh, v = r.values.self_written_pct, hi = v > 80;
    svg.append(text(lw - 8, y + rh / 2, r.name, hi ? 't-name' : 't-name t-dim', 'end'));
    if (v > 0) svg.append(hbar(x(0), y + 4, x(v), rh - 8, hi ? 'f-end' : 'f-muted'));
    svg.append(text(x(v) + 6, y + rh / 2, `${fmt(v)}%`, hi ? 't-val' : 't-tick'));
    const m = hit(0, y, W, rh, `${r.name}: ${fmt(v)}%`, () => ttv(`${fmt(v)}%`, `${r.name}: failed calls with a self-written response`, `${fmtInt(r.values.failed_n)} failed calls`));
    marks.push(m); svg.append(m);
  });
  svg.append(s('line', { x1: x(80), x2: x(80), y1: top - 10, y2: H - 20, class: 'refline' }));
  svg.append(text(x(80) - 5, top - 14, `80% · ${over} of ${rows.length} models above`, 't-note', 'end'));
  roving(marks);
  return [h('p', { class: 'chart__title' }, 'Failed calls with a self-written tool response'), svg,
    dataTable(['Model', 'Self-written (%)', 'Failed calls'], rows.map((r) => [r.name, fmt(r.values.self_written_pct), fmtInt(r.values.failed_n)]))];
}

const CHARTS = { dumbbell, numberline, fig4a, fig10, fig12a, fig5, table15, fig4c, reasoning, medical, selfwritten };
