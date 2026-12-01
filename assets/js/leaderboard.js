/* Leaderboard: Tables 4, 14, 10 and 15 exactly as printed in the paper (values from data/results.json, which copies them from the
   paper's tables). Best / second marks skip the few-episode ABS cells (paper Supp. C.2). Ans Acc and the sorted column are shaded
   (bins computed over all rows of the view); filters hide rows but never repaint. */
import { $, $$, h, icon, fetchJSON, fmt, fmtInt, reduced, bindTip, ttv, errorPanel } from './util.js';

const MODE_OF = { Inst: 'proc', Tool: 'proc', Arg: 'proc', Summ: 'proc', EG: 'judge', SWC: 'judge', IAF: 'judge', CFR: 'judge', ABS: 'judge', SCR: 'judge',
  T: 'end', P: 'end', S: 'end', M: 'end', Ans: 'end', blind: 'end', video_only: 'end', agent: 'end' };
const MODE_LABEL = { proc: 'process_level', judge: 'surgical_reasoning', end: 'end_to_end' };
const FEW = 30;

export async function mount(el) {
  let R, C;
  try {
    [R, C] = await Promise.all([fetchJSON('data/results.json'), fetchJSON('data/content.json')]);
  } catch (e) {
    el.dataset.ready = '1';
    el.replaceChildren(errorPanel('The leaderboard could not be loaded.', () => { el.dataset.mounted = ''; mount(el); }));
    return;
  }
  el.style.minHeight = '';
  const L = C.leaderboard;
  const views = [
    { id: 'main', data: R.views.main, copy: L.views.find((v) => v.id === 'main') },
    { id: 'subset200', data: R.views.subset200, copy: L.views.find((v) => v.id === 'subset') },
    { id: 'second_judge', data: R.views.second_judge, copy: L.views.find((v) => v.id === 'judge2') },
    { id: 'no_tool', data: R.views.no_tool, copy: L.views.find((v) => v.id === 'baselines') },
  ];
  const groups = R.groups;
  const groupLabel = Object.fromEntries(groups.map((g) => [g.id, g.label]));
  /* the ABS caveat of the view on screen, with that table's own episode counts (second judge: the Qwen3.5-27B counts) */
  const caveatOf = (v, judge = 'qwen') => (v.data.caveats || []).find((c) => c.column === 'ABS' && (v.id !== 'second_judge' || c.judge === judge));
  const NARROW = window.matchMedia('(max-width: 1180px)');
  const state = { view: 'main', sort: null, dir: 0, keep: true, hidden: new Set(), colset: NARROW.matches ? 'end' : 'all', primary: false };

  /* ------------------------------------------------ controls */
  const tabs = h('div', { class: 'tabs', role: 'tablist', 'aria-label': 'Leaderboard views' },
    views.map((v) => h('button', { class: 'tab', type: 'button', role: 'tab', id: `lbtab-${v.id}`, 'aria-selected': String(v.id === state.view), 'aria-controls': 'lb-panel', tabindex: v.id === state.view ? '0' : '-1', 'data-view': v.id },
      h('span', null, v.copy.label), h('small', null, v.copy.table))));
  tabs.addEventListener('click', (e) => { const b = e.target.closest('[data-view]'); if (b) setView(b.dataset.view); });
  tabs.addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const i = views.findIndex((v) => v.id === state.view);
    const n = views[(i + (e.key === 'ArrowRight' ? 1 : views.length - 1)) % views.length].id;
    setView(n); $(`#lbtab-${n}`).focus();
  });
  const groupChips = h('div', { class: 'lb__groups', role: 'group', 'aria-label': 'Model groups shown' },
    groups.map((g) => h('button', { class: 'fchip', type: 'button', 'aria-pressed': 'true', 'data-group': g.id }, g.label)));
  groupChips.addEventListener('click', (e) => {
    const b = e.target.closest('[data-group]'); if (!b) return;
    const on = b.getAttribute('aria-pressed') !== 'true';
    if (!on && groups.filter((g) => !state.hidden.has(g.id)).length === 1) return; // keep at least one group
    b.setAttribute('aria-pressed', String(on));
    if (on) state.hidden.delete(b.dataset.group); else state.hidden.add(b.dataset.group);
    applyFilter();
  });
  const keep = h('label', { class: 'switch' }, h('input', { type: 'checkbox', checked: true }), h('span', { class: 'switch__ui', 'aria-hidden': 'true' }), h('span', null, 'Keep groups'));
  keep.querySelector('input').addEventListener('change', (e) => { state.keep = e.target.checked; render(true); });
  const primary = h('label', { class: 'switch', hidden: true }, h('input', { type: 'checkbox' }), h('span', { class: 'switch__ui', 'aria-hidden': 'true' }), h('span', null, 'Show the primary judge'));
  primary.querySelector('input').addEventListener('change', (e) => { state.primary = e.target.checked; render(false); });
  const colsets = [['end', 'End-to-end'], ['proc', 'Process-level'], ['judge', 'Surgical reasoning'], ['all', 'All']];
  const colset = h('div', { class: 'seg lb__colset', role: 'group', 'aria-label': 'Columns shown' },
    colsets.map(([k, lab]) => h('button', { type: 'button', 'aria-pressed': String(k === state.colset), 'data-cols': k }, lab)));
  colset.addEventListener('click', (e) => {
    const b = e.target.closest('[data-cols]'); if (!b) return;
    state.colset = b.dataset.cols;
    $$('button', colset).forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
    table.dataset.colset = state.colset;
    hint();
  });
  const evalOn = (grp) => R.models.find((m) => (grp === 'proprietary' ? m.group === 'proprietary' : m.group !== 'proprietary'))?.evaluated_on || '';
  /* which tasks a row is on: Tables 4 and 10 mix the two sets; Tables 14 and 15 put every row on the subset */
  const mixed = (v) => v.id === 'main' || v.id === 'second_judge';
  const groupNote = h('p', { class: 'lb__caption lb__note', hidden: true });
  const noteText = (v) => (mixed(v) ? `Ranked across groups: proprietary rows are on the ${evalOn('proprietary')}, the others on ${evalOn('open')}.`
    : `Ranked across groups: all rows are on the ${evalOn('proprietary')}.`);
  const legend = h('ul', { class: 'legend lb__legend', 'aria-label': 'Colour scale' });
  const caption = h('p', { class: 'lb__caption' });
  const captionMore = h('div', { class: 'more__in' });
  const hintEl = h('p', { class: 'lb__hint' }, 'Scroll for more ', icon('right'));
  const scroll = h('div', { class: 'scroller lb__scroll', id: 'lb-panel', role: 'tabpanel', tabindex: '0', 'aria-label': 'Leaderboard table' });
  let table = h('table');
  const notes = h('details', { class: 'more' }, h('summary', null, h('span', null, 'About this table'), icon('chev')), captionMore);

  el.replaceChildren(
    h('div', { class: 'lb__top' }, tabs, h('div', { class: 'lb__controls' }, groupChips, keep, primary)),
    h('div', { class: 'lb__meta' }, caption, legend, colset),
    groupNote, hintEl, scroll,
    h('div', { class: 'lb__foot' }, h('p', { class: 'lb__sort' }, L.sort_hint, ' Best bold, second underlined; ', icon('warn'), ' few episodes, not ranked.'), notes));

  /* ------------------------------------------------ helpers */
  function viewOf(id) { return views.find((v) => v.id === id); }
  function cols(v) { return v.data.columns.filter((c) => !c.endsWith('_n')); }
  function value(v, row, col, judge) {
    if (v.id === 'second_judge') return row.values[judge || 'qwen'][col];
    return row.values[col];
  }
  function countOf(v, row, col, judge) {
    const nc = v.data.count_columns?.[col];
    if (!nc) return null;
    return v.id === 'second_judge' ? row.values[judge || 'qwen'][nc] : row.values[nc];
  }
  function bins(v) {
    const out = {};
    for (const c of cols(v)) {
      const vals = v.data.rows.map((r) => value(v, r, c)).filter((x) => x != null);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      out[c] = (x) => (hi === lo ? 3 : 1 + Math.floor((4.999 * (x - lo)) / (hi - lo)));
    }
    return out;
  }
  function marks(v, which) {
    const m = v.id === 'second_judge' ? v.data[which].qwen : v.data[which];
    return m || {};
  }
  function colMeta(c, v) {
    if (v.id === 'no_tool') return { label: L.baseline_columns[c] || v.data.column_meta[c].label, name: v.data.column_meta[c].name, decimals: v.data.column_meta[c].decimals };
    return R.columns[c];
  }

  const shaded = (v, c) => c === 'Ans' || c === 'agent' || c === state.sort;
  function renderLegend(v) {
    const cs = cols(v).filter((c) => shaded(v, c));
    legend.replaceChildren(...cs.map((c) => h('li', null,
      h('span', null, colMeta(c, v).label),
      h('span', { class: 'ramp', 'aria-hidden': 'true' }, [1, 2, 3, 4, 5].map((i) => h('i', { class: `h--${MODE_OF[c]}-${i}` }))))),
    h('li', null, h('span', { class: 'muted' }, state.sort ? 'shade: lower to higher' : 'shade: lower to higher; sort a column to shade it')));
  }

  /* ------------------------------------------------ table */
  function orderedRows(v) {
    let rows = v.data.rows.slice();
    if (state.sort && state.dir) {
      const k = state.sort, d = state.dir;
      rows.sort((a, b) => d * (value(v, b, k) - value(v, a, k)) || v.data.rows.indexOf(a) - v.data.rows.indexOf(b));
    }
    if (state.keep) {
      const gi = (r) => groups.findIndex((g) => g.id === r.group);
      rows = rows.map((r, i) => [r, i]).sort((a, b) => gi(a[0]) - gi(b[0]) || a[1] - b[1]).map((x) => x[0]);
    }
    return rows;
  }

  function header(v) {
    const cs = cols(v);
    const thead = h('thead');
    if (v.id === 'main' || v.id === 'subset200') {
      const g = [['proc', 'process_level', 4], ['judge', 'surgical_reasoning', 6], ['end', 'end_to_end', 5]];
      const sub = { proc: '', judge: 'reasoning quality · behaviour', end: 'category F1 · Ans Acc' };
      thead.append(h('tr', { class: 'lbt__g' }, h('th', { class: 'lbt__corner', rowspan: '2', scope: 'col' }, 'Model'),
        g.map(([m, k, n]) => h('th', { colspan: String(n), scope: 'colgroup', class: `g--${m}`, 'data-mode': m }, L.column_groups[k], sub[m] ? h('small', null, sub[m]) : null))));
    } else if (v.id === 'second_judge') {
      thead.append(h('tr', { class: 'lbt__g' }, h('th', { class: 'lbt__corner', rowspan: '2', scope: 'col' }, 'Model'),
        h('th', { colspan: String(cs.length), scope: 'colgroup', class: 'g--judge', 'data-mode': 'judge' }, `${L.column_groups.surgical_reasoning} · second judge, Qwen3.5-27B`,
          h('small', null, state.primary ? 'second line: primary judge, Gemini 2.5 Flash Lite (Table 4)' : 'reasoning quality · behaviour'))));
    } else {
      thead.append(h('tr', { class: 'lbt__g' }, h('th', { class: 'lbt__corner', rowspan: '2', scope: 'col' }, 'Model'),
        h('th', { colspan: String(cs.length), scope: 'colgroup', class: 'g--end', 'data-mode': 'end' }, 'Ans Acc on the 200-task subset', h('small', null, 'no tools vs agent'))));
    }
    const tr = h('tr', { class: 'lbt__c' });
    for (const c of cs) {
      const meta = colMeta(c, v);
      const sorted = state.sort === c && state.dir;
      const th = h('th', { scope: 'col', 'aria-sort': sorted ? (state.dir > 0 ? 'descending' : 'ascending') : 'none', 'data-mode': MODE_OF[c], 'data-col': c });
      const b = h('button', { type: 'button', 'aria-label': `${meta.name || meta.label}: sort` }, meta.label, icon('sort'));
      bindTip(b, () => ttv(meta.label, meta.name, meta.measures));
      b.addEventListener('click', () => cycleSort(c));
      th.append(b);
      tr.append(th);
    }
    thead.append(tr);
    return thead;
  }

  function cell(v, row, c, bin, best, second) {
    const meta = colMeta(c, v);
    const x = value(v, row, c);
    const m = MODE_OF[c];
    const isBest = (best[c] || []).includes(row.model), isSecond = !isBest && (second[c] || []).includes(row.model);
    const n = countOf(v, row, c);
    const few = c === 'ABS' && n != null && n < FEW;
    const caveat = few ? caveatOf(v) : null;
    const td = h('td', { class: [shaded(v, c) ? `h--${m}-${bin[c](x)}` : '', c === 'Ans' || c === 'agent' ? 'c-ans' : '', c === state.sort ? 'is-sorted' : '', isBest && 'is-best', isSecond && 'is-second', few && 'is-few'].filter(Boolean).join(' '), 'data-mode': m });
    if (few) td.append(icon('warn'));
    td.append(h('span', { class: 'v' }, fmt(x, meta.decimals ?? 1)));
    if (n != null) td.append(h('sub', { class: 'n' }, h('span', { class: 'sr-only' }, 'n = '), fmtInt(n)));
    if (few) td.append(h('span', { class: 'sr-only' }, ' (few episodes, not ranked)'));
    if (isBest) td.append(h('span', { class: 'sr-only' }, ' (best)'));
    if (isSecond) td.append(h('span', { class: 'sr-only' }, ' (second best)'));
    if (v.id === 'second_judge' && state.primary) {
      const g = row.values.gemini[c], gn = row.values.gemini[v.data.count_columns?.[c]];
      td.append(h('span', { class: 'v2' }, fmt(g, 1), gn != null ? h('sub', { class: 'n' }, h('span', { class: 'sr-only' }, 'n = '), fmtInt(gn)) : null));
    }
    bindTip(td, () => {
      const more = [];
      if (n != null) more.push(`n = ${fmtInt(n)} episodes`);
      if (few && caveat) more.push(caveat.text);
      if (isBest) more.push('Best in this column'); else if (isSecond) more.push('Second best in this column');
      if (v.id === 'second_judge') more.push(`Primary judge (Table 4): ${fmt(row.values.gemini[c], 1)}`);
      return ttv(fmt(x, meta.decimals ?? 1), `${row.name} · ${meta.name || meta.label}`, more.join(' · '));
    });
    if (few) td.tabIndex = 0;
    return td;
  }

  function body(v) {
    const cs = cols(v);
    const bin = bins(v), best = marks(v, 'best'), second = marks(v, 'second');
    const tbody = h('tbody');
    let g = null;
    for (const row of orderedRows(v)) {
      if (state.keep && row.group !== g) {
        g = row.group;
        const pill = g === 'proprietary' && mixed(v) ? h('span', { class: 'tag' }, `evaluated on the ${evalOn('proprietary')}`) : null;
        tbody.append(h('tr', { class: 'lbt__grp', 'data-group': g }, h('th', { colspan: String(cs.length + 1), scope: 'colgroup' }, h('span', null, groupLabel[g], pill))));
      }
      const name = h('th', { class: 'c-name', scope: 'row' }, row.name, !state.keep ? h('small', null, groupLabel[row.group]) : null);
      const tr = h('tr', { class: 'lbt__row', 'data-model': row.model, 'data-group': row.group }, name, cs.map((c) => cell(v, row, c, bin, best, second)));
      tbody.append(tr);
    }
    return tbody;
  }

  function foot(v) {
    const cs = cols(v);
    if (v.id === 'second_judge') {
      const sp = v.data.spearman;
      return h('tfoot', null, h('tr', null, h('th', { class: 'c-name', scope: 'row' }, 'Spearman ρ between the two judges'),
        cs.map((c) => h('td', { 'data-mode': 'judge' }, fmt(sp.values[c], sp.decimals)))),
      h('tr', null, h('td', { colspan: String(cs.length + 1), class: 'muted', style: { 'text-align': 'left' } }, `${sp.label.replace("Spearman's rho", 'Spearman’s ρ')}; ${sp.provenance}.`)));
    }
    if (v.id === 'no_tool') {
      const ap = v.data.answer_prior;
      return h('tfoot', null, h('tr', null, h('th', { class: 'c-name', scope: 'row' }, 'Answer prior (no model, no video)'),
        h('td', { colspan: String(cs.length), style: { 'text-align': 'left' } }, `${fmt(ap.subset200, ap.decimals)}% on the subset · ${fmt(ap.all_tasks, ap.decimals)}% on all questions`)));
    }
    return null;
  }

  function render(animate) {
    const v = viewOf(state.view);
    const before = new Map();
    if (animate && !reduced()) $$('tr[data-model]', table).forEach((tr) => before.set(tr.dataset.model, tr.getBoundingClientRect().top));
    const t = h('table', { class: `lbt lbt--${v.id}${v.id === 'no_tool' || v.id === 'second_judge' ? ' lbt--narrow' : ''}`, 'data-colset': v.id === 'main' || v.id === 'subset200' ? state.colset : 'all' },
      h('caption', { class: 'sr-only' }, `${v.copy.table}. ${v.copy.caption}`), header(v), body(v), foot(v));
    scroll.replaceChildren(t);
    table = t;
    caption.replaceChildren(h('b', null, v.copy.table), ` · ${v.copy.label}`);
    const cav = caveatOf(v);
    captionMore.replaceChildren(h('p', null, h('b', null, `${v.copy.table}. `), v.copy.caption),
      h('ul', { class: 'notes' }, [cav ? cav.text : null, ...L.notes].filter(Boolean).map((n) => h('li', null, n))));
    primary.hidden = v.id !== 'second_judge';
    colset.style.display = v.id === 'main' || v.id === 'subset200' ? '' : 'none';
    groupNote.textContent = noteText(v);
    groupNote.hidden = state.keep;
    renderLegend(v);
    applyFilter();
    if (before.size) {
      $$('tr[data-model]', table).forEach((tr) => {
        const b = before.get(tr.dataset.model);
        if (b == null) return;
        const dy = b - tr.getBoundingClientRect().top;
        if (Math.abs(dy) > 1) {
          tr.style.transform = `translateY(${dy}px)`;
          tr.style.transition = 'none';
          requestAnimationFrame(() => requestAnimationFrame(() => { tr.style.transition = ''; tr.style.transform = ''; }));
        }
      });
    } else if (animate && !reduced()) wave();
    hint();
  }
  function wave() {
    $$('tbody tr[data-model]', table).forEach((tr, ri) => $$('td', tr).forEach((td, ci) => {
      td.style.animationDelay = `${ci * 12 + ri * 8}ms`;
      td.classList.add('is-wave');
    }));
  }
  function applyFilter() {
    $$('tr[data-group]', table).forEach((tr) => tr.classList.toggle('is-hidden', state.hidden.has(tr.dataset.group)));
  }
  function cycleSort(c) {
    if (state.sort !== c) { state.sort = c; state.dir = 1; }
    else if (state.dir === 1) state.dir = -1;
    else { state.sort = null; state.dir = 0; }
    render(true);
    $(`th[data-col="${c}"] button`, table)?.focus({ preventScroll: true });     // the header was rebuilt: keep keyboard focus on it
  }
  function setView(id) {
    if (id === state.view) return;
    state.view = id; state.sort = null; state.dir = 0;
    $$('[data-view]', tabs).forEach((b) => { const on = b.dataset.view === id; b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; });
    render(true);
  }
  function hint() { requestAnimationFrame(() => hintEl.classList.toggle('is-on', scroll.scrollWidth > scroll.clientWidth + 2)); }
  window.addEventListener('resize', hint, { passive: true });
  render(false);
  el.dataset.ready = '1';
}
