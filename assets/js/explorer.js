/* Explorer: the 200-task subset with all 17 agents plus the questions of the paper's figures (open-weight models only there).
   Per-question data are computed from the released runs (data/explorer); scores follow the benchmark's answer scorer.
   Sample picker (data/samples.json): poster cards with the 17 agents' results in Table 4 order, a search box, Shuffle,
   previous / next and a "Show" selector (Paper examples, Agents disagree, No agent right, All questions). No question-type
   labels or filters. State lives in the URL hash: #explorer?q=KEY&left=MODEL&right=MODEL[&tab=verified][&show=VIEW]. */
import { $, $$, h, s, icon, fetchJSON, fmt, fmtInt, tsec, win, durWords, dash, reduced, bindTip, ttv, toolChip,
  slugOf, idOf, stateBadge, errorPanel, debounce, catNameByLetter } from './util.js';
import { laneTimeline, loupeRange } from './timeline.js';
import { managed, srcTime, setToggle } from './video.js';

let X = null;
let pendingHash = null;

export function route(hash) {
  if (!X) { pendingHash = hash; return null; }
  return X.applyHash(hash || '');
}

const JUDGE_KEYS = ['EG', 'SWC', 'IAF', 'CFR', 'ABS', 'SCR'];
const CODE = { r: ['ok', 'Right'], w: ['bad', 'Wrong'], n: ['none', 'No final answer'], x: ['na', 'Not evaluated'] };

export async function mount(el) {
  let I, M, C, SA, VJ;
  try {
    [I, M, C, SA, VJ] = await Promise.all([fetchJSON('data/explorer/index.json'), fetchJSON('data/media.json'), fetchJSON('data/content.json'),
      fetchJSON('data/samples.json'), fetchJSON('data/video.json')]);
  } catch (e) {
    el.dataset.ready = '1';
    el.replaceChildren(errorPanel('The explorer could not be loaded.', () => { el.dataset.mounted = ''; mount(el); }));
    return;
  }
  el.style.minHeight = '';
  const ui = C.explorer.ui;
  const models = SA.models.map((id) => I.models.find((m) => m.id === id));
  const MODEL = Object.fromEntries(models.map((m) => [m.id, m]));
  const groups = [];
  for (const m of models) if (!groups.some((g) => g.id === m.group)) groups.push({ id: m.group, label: m.group_label });
  const Q = I.questions;
  const QK = Object.fromEntries(Q.map((q) => [q.key, q]));
  const SM = SA.samples;
  const CLIP = Object.fromEntries(VJ.clips.map((c) => [c.id, c]));
  const qcache = new Map();
  const loadQ = (key) => { if (!qcache.has(key)) { const p = fetchJSON(`data/explorer/q/${encodeURIComponent(key)}.json`); qcache.set(key, p); p.catch(() => qcache.delete(key)); } return qcache.get(key); };

  const st = { q: null, left: null, right: null, tab: 'end', view: 'paper', search: '', mobile: 'left' };
  const defaults = (q) => (q && q.subset ? ['claude-opus-5.5', 'gemma-4-31b-it'] : ['gemma-4-31b-it', 'qwen3.8-27b']);
  const evaluated = (q, id) => q && q.m[id] != null;

  /* ================================================ sample picker */
  const viewSel = h('select', { class: 'select', 'aria-label': 'Show' }, Object.entries(SA.view_labels).map(([k, lab]) => h('option', { value: k }, lab)));
  const search = h('input', { type: 'search', class: 'search__in', placeholder: 'Search the questions', 'aria-label': 'Search the questions', autocomplete: 'off', spellcheck: 'false' });
  const clear = h('button', { class: 'search__x', type: 'button', 'aria-label': 'Clear the search', hidden: true }, icon('x'));
  const shuffle = h('button', { class: 'pill pill--quiet', type: 'button' }, 'Shuffle');
  const prev = h('button', { class: 'iconbtn iconbtn--line', type: 'button', 'aria-label': 'Previous sample' }, icon('prev'));
  const next = h('button', { class: 'iconbtn iconbtn--line', type: 'button', 'aria-label': 'Next sample' }, icon('next'));
  const count = h('p', { class: 'pick__count', 'aria-live': 'polite' });
  const strip = h('ul', { class: 'pick__strip', 'aria-label': 'Samples' });
  const moreBtn = h('button', { class: 'pill pill--quiet pick__more', type: 'button', hidden: true }, 'Show more');
  const picker = h('section', { class: 'pick', 'aria-label': 'Pick a sample' },
    h('div', { class: 'pick__bar' },
      h('label', { class: 'pick__show' }, h('span', null, 'Show'), viewSel),
      h('div', { class: 'search' }, icon('search'), search, clear),
      h('div', { class: 'pick__nav' }, shuffle, prev, next), count),
    strip, moreBtn);

  const PHONE = window.matchMedia('(max-width: 640px)');
  let phoneLimit = 8;
  function currentList() {
    if (st.search) {
      const t = st.search.toLowerCase();
      return SA.views.all.filter((k) => { const sm = SM[k]; return k.includes(t) || sm.q.toLowerCase().includes(t) || (sm.title || '').toLowerCase().includes(t) || String(QK[k]?.gold || '').toLowerCase().includes(t); });
    }
    return SA.views[st.view] || SA.views.paper;
  }
  function dots(sm) {
    const n = sm.results.length;
    const svg = s('svg', { class: 'dots', width: n * 9, height: 9, viewBox: `0 0 ${n * 9} 9`, 'aria-hidden': 'true' });
    [...sm.results].forEach((c, i) => svg.append(s('rect', { x: i * 9 + 0.5, y: 0.5, width: 8, height: 8, rx: 2, class: `dot dot--${c}` })));
    return svg;
  }
  function card(key) {
    const sm = SM[key];
    const strip8 = h('span', { class: 'scard__strip', style: { 'background-image': `url(${sm.strip.src})` } });
    const b = h('button', { class: 'scard', type: 'button', 'data-key': key, 'aria-pressed': String(key === st.q),
      'aria-label': `${sm.title ? `${sm.title}: ` : ''}${sm.q} ${sm.meta}`, title: `Frames: ${sm.source}` },
      h('span', { class: 'scard__img' }, h('img', { src: sm.poster.src, width: String(sm.poster.w), height: String(sm.poster.h), alt: '', loading: 'lazy', decoding: 'async' }), strip8,
        sm.figure ? h('span', { class: 'scard__fig' }, sm.figure) : null, h('span', { class: 'scard__src' }, sm.source)),
      h('span', { class: 'scard__t' }, sm.title || sm.q),
      h('span', { class: 'scard__m' }, `${sm.kind} · `, h('span', { class: 'nw' }, sm.dur)),
      h('span', { class: 'scard__r' }, dots(sm), h('span', null, `${sm.right} of ${sm.evaluated} right`)));
    b.addEventListener('click', () => selectQuestion(key, { push: true, scroll: true }));
    return h('li', null, b);
  }
  function drawStrip() {
    const list = currentList();
    const limit = PHONE.matches ? phoneLimit : list.length;
    const shown = list.slice(0, limit);
    if (!list.length) {
      strip.replaceChildren(h('li', { class: 'pick__empty' }, h('p', null, ui.no_match || 'No question matches the search.'), h('button', { class: 'pill pill--quiet', type: 'button', onclick: () => { search.value = ''; st.search = ''; clear.hidden = true; drawStrip(); search.focus(); } }, 'Clear the search')));
    } else strip.replaceChildren(...shown.map(card));
    moreBtn.hidden = shown.length >= list.length;
    moreBtn.textContent = `Show more (${fmtInt(list.length - shown.length)})`;
    count.textContent = st.search ? `${fmtInt(list.length)} match${list.length === 1 ? '' : 'es'}` : `${fmtInt(list.length)} sample${list.length === 1 ? '' : 's'}`;
    markStrip(false);
  }
  function markStrip(scrollTo = true) {
    $$('.scard', strip).forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.key === st.q)));
    if (!scrollTo || PHONE.matches) return;
    const cur = $(`.scard[data-key="${CSS.escape(st.q || '')}"]`, strip);
    if (cur) {
      const li = cur.parentElement;
      const l = li.offsetLeft - strip.offsetLeft, r = l + li.offsetWidth;
      if (l < strip.scrollLeft || r > strip.scrollLeft + strip.clientWidth) strip.scrollTo({ left: Math.max(0, l - 24), behavior: reduced() ? 'auto' : 'smooth' });
    }
  }
  viewSel.addEventListener('change', () => { st.view = viewSel.value; phoneLimit = 8; strip.scrollLeft = 0; drawStrip(); writeHash(false); });
  search.addEventListener('input', debounce(() => { st.search = search.value.trim(); clear.hidden = !st.search; phoneLimit = 8; strip.scrollLeft = 0; drawStrip(); }, 140));
  clear.addEventListener('click', () => { search.value = ''; st.search = ''; clear.hidden = true; drawStrip(); search.focus(); });
  moreBtn.addEventListener('click', () => { phoneLimit += 8; drawStrip(); });
  function step(d) {
    const list = currentList();
    if (!list.length) return;
    const i = list.indexOf(st.q);
    const k = list[(i + d + list.length) % list.length];
    if (PHONE.matches && list.indexOf(k) >= phoneLimit) { phoneLimit = list.indexOf(k) + 1; drawStrip(); }
    selectQuestion(k, { push: true });
  }
  prev.addEventListener('click', () => step(-1));
  next.addEventListener('click', () => step(1));
  shuffle.addEventListener('click', () => {
    const list = currentList().filter((k) => k !== st.q);
    if (!list.length) return;
    const k = list[Math.floor(Math.random() * list.length)];
    if (PHONE.matches && currentList().indexOf(k) >= phoneLimit) { phoneLimit = currentList().indexOf(k) + 1; drawStrip(); }
    selectQuestion(k, { push: true });
  });
  PHONE.addEventListener('change', drawStrip);

  /* ================================================ main panel */
  const main = h('div', { class: 'ex__main', id: 'ex-main' });
  el.replaceChildren(picker, main);
  drawStrip();

  let renderToken = 0, player = null;
  async function selectQuestion(key, { push = false, scroll = false, keepModels = true, write = true } = {}) {
    const q = QK[key];
    if (!q) return;
    const prevKey = st.q;
    st.q = key;
    const [dl, dr] = defaults(q);
    if (!keepModels || !evaluated(q, st.left)) st.left = evaluated(q, dl) ? dl : models.find((m) => evaluated(q, m.id)).id;
    if (!keepModels || !evaluated(q, st.right) || st.right === st.left) st.right = evaluated(q, dr) && dr !== st.left ? dr : models.find((m) => evaluated(q, m.id) && m.id !== st.left).id;
    if (write) writeHash(push && prevKey !== key);
    markStrip(true);
    await renderMain();
    if (scroll) main.scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'start' });
  }
  function writeHash(push) {
    const p = new URLSearchParams();
    if (st.q) p.set('q', st.q);
    if (st.left) p.set('left', slugOf(st.left));
    if (st.right) p.set('right', slugOf(st.right));
    if (st.tab !== 'end') p.set('tab', 'verified');
    if (st.view !== 'paper') p.set('show', st.view);
    const hash = `#explorer?${p.toString()}`;
    if (location.hash === hash) return;
    // a first action in the explorer keeps the reader's earlier position (e.g. #results) in the history
    if (push || !location.hash.startsWith('#explorer')) history.pushState(null, '', hash); else history.replaceState(null, '', hash);
  }

  async function renderMain() {
    const token = ++renderToken;
    const key = st.q;
    main.classList.add('is-loading');
    main.setAttribute('aria-busy', 'true');
    let qd;
    try { qd = await loadQ(key); } catch (e) {
      if (token !== renderToken) return;
      main.classList.remove('is-loading');
      main.removeAttribute('aria-busy');
      main.replaceChildren(errorPanel('This question could not be loaded.', () => renderMain()));
      return;
    }
    if (token !== renderToken) return;
    main.classList.remove('is-loading');
    main.removeAttribute('aria-busy');
    if (player) { player.pause(); player = null; }
    main.replaceChildren(...buildMain(qd));
  }
  /* rebuild the panel and give keyboard focus back to the control that asked for it (focusSel: its selector in the new panel) */
  function rerender(qd, focusSel = null) {
    const y = window.scrollY;
    if (player) { player.pause(); player = null; }
    main.replaceChildren(...buildMain(qd));
    window.scrollTo({ top: y });
    if (focusSel) $(focusSel, main)?.focus({ preventScroll: true });
  }

  function buildMain(qd) {
    const qi = QK[qd.key];
    const sm = SM[qd.key];
    const ev = qd.timeline.evidence;
    const fq = C.explorer.figure_questions.find((x) => x.key === qd.key);
    const meta = [`Key ${qd.key}`, sm.figure, qd.subset ? ui.subset : 'outside the 200-task subset', `${qd.video.kind} · ${durWords(qd.video.duration)}`, qi.source].filter(Boolean);
    const head = h('header', { class: 'qhead' },
      h('div', { class: 'qhead__l' },
        h('p', { class: 'qhead__meta' }, meta.join(' · ')),
        sm.title ? h('p', { class: 'qhead__title' }, sm.title) : null,
        h('h3', { class: 'qhead__q' }, qd.question)),
      h('div', { class: 'gold' }, h('p', { class: 'gold__k' }, 'Clinician-verified answer'), h('p', { class: 'gold__a' }, dash(qd.gold.answer)),
        h('p', { class: 'gold__rule' }, dash(qd.gold.rule)),
        ev ? h('p', { class: 'gold__rule' }, `${ui.evidence_window}: ${win(ev)} (${fmt(qd.timeline.evidence_pct, 1)}% of the video).`) : null,
        !qd.subset ? h('p', { class: 'gold__rule' }, fq ? fq.note : ui.not_evaluated_note) : null));
    const stage = buildStage(qd);
    const mkSelect = (side) => {
      const sel = h('select', { class: 'select', 'aria-label': `${side === 'left' ? 'Left' : 'Right'} agent` }, groups.map((g) => h('optgroup', { label: g.label },
        models.filter((m) => m.group === g.id).map((m) => {
          const ok = qd.models[m.id] && qd.models[m.id].evaluated !== false;
          return h('option', { value: m.id, disabled: !ok, selected: st[side] === m.id }, ok ? m.name : `${m.name} (not evaluated)`);
        }))));
      sel.addEventListener('change', () => {
        st[side] = sel.value;
        if (st.left === st.right) { const other = side === 'left' ? 'right' : 'left'; st[other] = models.find((m) => qd.models[m.id]?.evaluated !== false && m.id !== sel.value).id; }
        writeHash(false); rerender(qd, `select[aria-label="${side === 'left' ? 'Left' : 'Right'} agent"]`);
      });
      return h('label', { class: 'side' }, h('span', null, side === 'left' ? 'Left' : 'Right'), sel);
    };
    const swap = h('button', { class: 'iconbtn iconbtn--line', type: 'button', 'aria-label': 'Swap the agents', title: 'Swap the agents' }, icon('swap'));
    swap.addEventListener('click', () => { [st.left, st.right] = [st.right, st.left]; writeHash(false); rerender(qd, '.ex__controls .sides > button'); });
    const tabs = h('div', { class: 'tabs', role: 'tablist', 'aria-label': 'Evaluation mode' },
      [['end', 'End-to-end'], ['verified', 'With verified evidence']].map(([k, t]) => {
        const b = h('button', { class: `tab tab--${k}`, type: 'button', role: 'tab', id: `ex-tab-${k}`, 'aria-controls': 'ex-cards', 'aria-selected': String(st.tab === k), tabindex: st.tab === k ? '0' : '-1' }, t);
        b.addEventListener('click', () => { if (st.tab === k) return; st.tab = k; writeHash(false); rerender(qd, '.modebar .tab[aria-selected="true"]'); });
        b.addEventListener('keydown', (e) => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { st.tab = st.tab === 'end' ? 'verified' : 'end'; writeHash(false); rerender(qd); $('.modebar .tab[aria-selected="true"]', main)?.focus(); } });
        return b;
      }));
    const msw = h('div', { class: 'seg mobile-switch', role: 'group', 'aria-label': 'Panel shown' }, [['left', 'Left'], ['right', 'Right'], ['ref', 'Reference']].map(([k, t]) => {
      const b = h('button', { type: 'button', 'aria-pressed': String(st.mobile === k) }, t);
      b.addEventListener('click', () => { st.mobile = k; $$('button', msw).forEach((x) => x.setAttribute('aria-pressed', String(x === b))); syncMobile(cards); });
      return b;
    }));
    const controls = h('div', { class: 'ex__controls' }, h('div', { class: 'sides' }, mkSelect('left'), swap, mkSelect('right')), h('div', { class: 'modebar' }, tabs, msw));
    const cards = h('div', { class: 'cards2', id: 'ex-cards', role: 'tabpanel', 'aria-labelledby': `ex-tab-${st.tab}` }, buildCard(qd, 'left'), buildCard(qd, 'right'), buildReference(qd));
    syncMobile(cards);
    const notes = h('details', { class: 'more' }, h('summary', null, h('span', null, 'How to read the scores'), icon('chev')),
      h('div', { class: 'more__in' }, h('ul', { class: 'notes' }, C.explorer.notes.map((n) => h('li', null, n)))));
    return [head, stage, controls, cards, notes];
  }
  function syncMobile(cards) {
    $$('[data-panel]', cards).forEach((p) => p.classList.toggle('is-mhidden', p.dataset.panel !== st.mobile));
  }

  function spriteTile(mv, j, label) {
    return h('span', { class: 'sprite-tile', role: 'img', 'aria-label': label,
      style: { 'background-image': `url(${mv.strip})`, 'background-size': `${mv.tiles.n * 100}% 100%`, 'background-position': `${(100 * j) / (mv.tiles.n - 1)}% 0`, 'aspect-ratio': `${mv.tiles.w} / ${mv.tiles.h}` } });
  }
  function callsOf(m, side) {
    return (m.calls || []).map((c, i) => ({ c, idx: i + 1, id: `call-${side}-${i + 1}` }));
  }
  function markTip(name, c, idx) {
    return () => [h('b', null, `${name} · call ${idx}`), h('span', { class: 'tt-m tt-mono' }, `${c.tool || 'no valid tool call'}${c.window ? ` · ${win(c.window)}` : ''}`),
      h('span', { class: 'tt-m' }, c.failed ? `Failed: ${c.error || 'tool error'}` : (c.hit ? 'Output · reached the evidence window' : 'Output')),
      c.output ? h('span', { class: 'tt-out' }, dash(String(c.output).slice(0, 180)) + (String(c.output).length > 180 ? '…' : '')) : null];
  }
  function buildStage(qd) {
    const mv = M.videos[qd.video.path];
    const ev = qd.timeline.evidence;
    const sm = SM[qd.key];
    const inEv = (t) => ev && t >= ev[0] - 1e-6 && t <= ev[1] + 1e-6;
    const D = qd.timeline.duration;
    const tiles = mv ? h('ol', { class: 'fstrip' }, mv.times.map((t, j) => {
      const li = h('li', { class: `ftile${inEv(t) ? ' is-evid' : ''}` }, spriteTile(mv, j, `Input frame ${mv.frames[j] + 1} of 32, ${fmt(t, 1)} s`),
        h('span', { class: 'ftile__t' }, h('b', null, `${fmt(t, 1)} s`), h('span', { class: 'ftile__i' }, ` · ${mv.frames[j] + 1}`)));
      li.addEventListener('mouseenter', () => $$('.lane__ticks .tl__tick', stageEl).forEach((x) => x.classList.toggle('is-near', +x.dataset.i === mv.frames[j])));
      li.addEventListener('mouseleave', () => $$('.lane__ticks .tl__tick.is-near', stageEl).forEach((x) => x.classList.remove('is-near')));
      return li;
    })) : null;
    const ref = { name: 'Reference', title: ui.verified, short: 'Reference', ref: true,
      calls: qd.reference.steps.map((s2, i) => ({ tool: s2.tool, w: s2.window, failed: false, hit: !!s2.hit, idx: i + 1,
        tip: () => [h('b', null, `Reference · step ${i + 1}`), h('span', { class: 'tt-m tt-mono' }, `${s2.tool}${s2.window ? ` · ${win(s2.window)}` : ''}`), s2.output ? h('span', { class: 'tt-out' }, dash(String(s2.output).slice(0, 180)) + (String(s2.output).length > 180 ? '…' : '')) : null],
        onClick: () => flash(`ref-${i + 1}`) })) };
    const lane = (side) => {
      const id = st[side];
      const m = qd.models[id];
      const name = MODEL[id].name;
      if (!m || m.evaluated === false) return { name, short: name, calls: [], empty: ui.not_evaluated };
      return { name, short: name, empty: ui.no_tool_call, calls: callsOf(m, side).filter(({ c }) => !c.format_error).map(({ c, idx, id: cid }) => ({ tool: c.tool, w: c.other_video ? null : c.window, failed: c.failed, hit: c.hit, idx, tip: markTip(name, c, idx), onClick: () => flash(cid) })) };
    };
    const lanes = [ref, lane('left'), lane('right')];
    const label = `Timeline of the ${durWords(D)} ${qd.video.kind}: where the verified trajectory and the two agents looked, against the verified evidence window ${win(ev)}.`;
    const tl = laneTimeline({ duration: D, lanes, evidence: ev, inputTimes: qd.timeline.input_frames, stripTimes: mv ? mv.times : [], label });
    const playhead = h('span', { class: 'tl__head', hidden: true });
    $('.lane__track--ref', tl)?.closest('.lanes')?.append(playhead);
    tl.prepend(h('div', { class: 'tl__labels' }, h('span', null, `${ui.timeline} · ${durWords(D)}`), h('span', null, `32 input frames, ${fmt(D / 32, 1)} s apart`)));
    let loupe = null;
    if (ev && qd.timeline.evidence_pct != null && qd.timeline.evidence_pct < 3) {
      const [a, b] = loupeRange(ev, D, qd.timeline.input_frames);
      const near = qd.timeline.input_frames.map((t, i) => [t, i]).filter(([t]) => t >= a && t <= b);
      loupe = h('div', { class: 'loupe' }, h('p', { class: 'loupe__lbl' }, `Loupe · ${tsec(a)}–${tsec(b)} s`),
        laneTimeline({ duration: D, t0: a, t1: b, lanes, evidence: ev, inputTimes: qd.timeline.input_frames, stripTimes: [], compact: true, label: `Zoom on ${tsec(a)}–${tsec(b)} s` }),
        h('p', { class: 'stage__note' }, near.length ? `Input frames in this range: ${near.map(([t, i]) => `${i + 1} (${fmt(t, 1)} s)`).join(', ')}. ` : 'No input frame falls in this range. ',
          `${ui.evidence_window} ${win(ev)}, ${fmt(qd.timeline.evidence_pct, 1)}% of the video.`));
    }
    // the evidence clip (when the site has one for this question)
    let viewer = null, playBtn = null;
    const clip = sm && sm.clip ? CLIP[sm.clip] : null;
    if (clip) {
      const vid = h('video', { muted: true, playsinline: true, loop: true, preload: 'none', poster: clip.poster, width: String(clip.width), height: String(clip.height), 'aria-label': clip.alt },
        h('source', { src: clip.src, type: clip.type }));
      vid.muted = true;
      const tEl = h('b', null, `${tsec(clip.source_window[0])} s`);
      const toggle = h('button', { class: 'pill pill--stage', type: 'button', 'data-act': 'toggle' }, icon('pause'), icon('play'), h('span', null, 'Play'));
      viewer = h('div', { class: 'viewer', hidden: true },
        h('div', { class: 'viewer__v' }, vid, h('p', { class: 'vtime' }, tEl, h('span', null, clip.speed > 1 ? `${clip.speed}×` : 'real time'))),
        h('div', { class: 'viewer__bar' }, toggle, h('p', { class: 'viewer__cap' }, dash(clip.caption), ' ', h('span', { class: 'credit' }, clip.credit))));
      playBtn = h('button', { class: 'pill pill--amber', type: 'button', 'aria-expanded': 'false' }, icon('play'), h('span', null, 'Play the evidence window'));
      playBtn.addEventListener('click', () => {
        const open = viewer.hidden;
        viewer.hidden = !open;
        playBtn.setAttribute('aria-expanded', String(open));
        playBtn.querySelector('span').textContent = open ? 'Hide the clip' : 'Play the evidence window';
        playBtn.querySelector('svg').replaceWith(icon(open ? 'x' : 'play'));
        if (open) {
          if (!player) {
            player = managed(vid, { button: toggle, auto: false, threshold: 0.2, onFrame: (t) => {
              const src = srcTime(clip.timemap, t);
              tEl.textContent = `${src.toFixed(1)} s`;
              playhead.hidden = viewer.hidden;
              playhead.style.left = `calc(var(--lane-label) + 10px + (100% - var(--lane-label) - 60px) * ${Math.max(0, Math.min(1, src / D))})`;
            } });
          }
          player.play();
        } else if (player) { player.pause(); playhead.hidden = true; }
      });
    }
    const cap = h('div', { class: 'stage__bar' }, h('p', { class: 'stage__cap' }, `8 of the ${qd.timeline.input_frames.length} frames the agents saw`, h('span', { class: 'credit' }, ` · Frames: ${qd.video.source || QK[qd.key].source}`)), playBtn);
    const sw = (cls, lab) => h('li', null, h('i', { class: cls, 'aria-hidden': 'true' }), lab);
    const key = h('ul', { class: 'legend legend--stage tl__legend', 'aria-label': 'Timeline key' },
      ['t', 'p', 's', 'm', 'k'].map((L) => sw(`lg mk--${L}`, catOf(L))), sw('lg lg--fail mk--x', 'failed call'), sw('lg lg--hit mk--x', 'reached the evidence window'),
      sw('lg lg--sq mk--x', 'no time window'));
    const stageEl = h('section', { class: 'stage ex__stage', 'aria-label': 'What the agents saw and where they looked' }, viewer, tiles, cap, tl, loupe, key);
    return stageEl;
  }
  const catOf = (L) => catNameByLetter(L);
  function flash(id) {
    const node = document.getElementById(id);
    if (!node) return;
    if (window.matchMedia('(max-width: 899px)').matches) {
      const panel = node.closest('[data-panel]');
      if (panel && panel.classList.contains('is-mhidden')) {
        st.mobile = panel.dataset.panel;
        syncMobile(panel.parentElement);
        $$('.mobile-switch button', main).forEach((b, i) => b.setAttribute('aria-pressed', String(['left', 'right', 'ref'][i] === st.mobile)));
      }
    }
    node.closest('details')?.setAttribute('open', '');
    node.scrollIntoView({ behavior: reduced() ? 'auto' : 'smooth', block: 'center' });
    node.classList.add('is-flash');
    setTimeout(() => node.classList.remove('is-flash'), 650);
  }

  function stateOf(m) {
    if (!m || m.evaluated === false) return ['na', ui.not_evaluated];
    if (m.score === 1) return ['ok', ui.right];
    if (!m.answered) return ['none', ui.no_answer];
    return ['bad', ui.wrong];
  }
  function outcomeChip(m) {
    if (!m.outcome) return null;
    const right = ['G', 'F', 'N'].includes(m.outcome);
    const chainN = { a: 1, b: 2, c: 3, d: 4, e: 5 }[m.outcome];
    return h('span', { class: `badge ${m.outcome === 'G' ? 'badge--ok' : right ? 'badge--partial' : 'badge--muted'}`, title: right ? 'How the right answer relates to the verified evidence' : 'Where the chain breaks' },
      right ? null : h('i', { class: 'sw', style: { background: `var(--chain-${chainN})` } }), m.outcome_label);
  }
  function clampBlock(cls, content, lines) {
    return h('p', { class: `${cls} clamp clamp--${lines}` }, content);
  }
  function moreToggle(container) {
    const btn = h('button', { class: 'more-btn', type: 'button', 'aria-expanded': 'false' }, 'Show more');
    btn.addEventListener('click', () => { const open = container.classList.toggle('is-open'); btn.textContent = open ? 'Show less' : 'Show more'; btn.setAttribute('aria-expanded', String(open)); });
    requestAnimationFrame(() => { const cl = $$('.clamp', container); if (!cl.some((x) => x.scrollHeight > x.clientHeight + 2)) btn.remove(); });
    return btn;
  }
  function argsText(c) {
    if (c.args && typeof c.args === 'object') return Object.entries(c.args).map(([k, v]) => `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join(', ');
    return c.args_raw || '';
  }
  function callItem(c, idx, id) {
    if (c.format_error) {
      const li = h('li', { class: 'call call--fmt', id },
        h('div', { class: 'call__h' }, h('span', { class: 'call__n' }, idx), h('span', { class: 'state state--none' }, icon('none'), 'No valid tool call'), h('span', { class: 'call__st call__st--none' }, 'not counted as a call')),
        c.thought ? clampBlock('call__th', dash(c.thought), 3) : null,
        c.self_written ? h('p', { class: 'call__self' }, icon('pen'), ui.self_written) : null);
      li.append(moreToggle(li));
      return li;
    }
    const status = c.failed ? h('span', { class: 'call__st call__st--bad' }, c.error || 'tool error') : h('span', { class: 'call__st call__st--ok' }, 'output');
    const li = h('li', { class: `call${c.failed ? ' call--fail' : ''}`, id },
      h('div', { class: 'call__h' }, h('span', { class: 'call__n' }, idx), toolChip(c.tool || (c.error === 'not a valid tool name' ? 'unknown tool' : 'no tool'), { fail: c.failed, xs: true }),
        c.window ? h('span', { class: 'winchip' }, win(c.window)) : null, c.hit ? h('span', { class: 'call__hit', title: 'This call reached the verified evidence window' }, 'evidence') : null, status),
      c.thought ? clampBlock('call__th', dash(c.thought), 3) : null,
      argsText(c) ? clampBlock('call__args', argsText(c), 2) : null,
      c.failed ? (c.error_msg ? clampBlock('call__out', [h('span', { class: 'lbl' }, 'Error'), c.error_msg], 3) : null)
        : (c.output ? clampBlock('call__out', [h('span', { class: 'lbl' }, 'Output'), dash(c.output)], 4) : null),
      c.self_written ? h('p', { class: 'call__self' }, icon('pen'), ui.self_written) : null,
      c.other_video ? h('p', { class: 'call__self' }, 'This call names another video file.') : null);
    li.append(moreToggle(li));
    return li;
  }
  function judgeBlock(m) {
    const j = m.judge || {};
    const rows = JUDGE_KEYS.map((k) => {
      const v = j[k];
      const na = v == null;
      return h('div', { class: `jrow${na ? ' jrow--na' : ''}` }, h('abbr', { title: C.metrics.items.find((x) => x.key === k)?.name || k }, k),
        h('span', { class: 'jbar', 'aria-hidden': 'true' }, na ? null : h('i', { style: { width: `${v}%` } })), h('span', { class: 'jrow__v' }, na ? ui.not_applicable : fmt(v, Number.isInteger(v) ? 0 : 1)));
    });
    return h('div', { class: 'judge' }, h('div', { class: 'judge__h' }, h('p', { class: 'lbl' }, ui.judge), h('p', { class: 'credit' }, 'Gemini 2.5 Flash Lite')), rows);
  }
  function buildCard(qd, side) {
    const id = st[side];
    const meta = MODEL[id];
    const m = qd.models[id];
    const [sk, sw] = stateOf(m);
    const head = h('header', { class: 'mcard__head' }, h('div', null, h('p', { class: 'mcard__side' }, side === 'left' ? 'Left' : 'Right'), h('h4', { class: 'mcard__name' }, meta.name), h('p', { class: 'mcard__grp' }, meta.group_label)),
      h('div', { class: 'mcard__badges' }, stateBadge(sk, sw), m && m.evaluated !== false && st.tab === 'end' ? outcomeChip(m) : null));
    const cardEl = h('article', { class: 'mcard', 'data-panel': side, 'aria-label': meta.name }, head);
    if (!m || m.evaluated === false) { cardEl.append(h('p', { class: 'mcard__na' }, `${ui.not_evaluated}: ${ui.not_evaluated_note}`)); return cardEl; }
    if (st.tab === 'verified') {
      const v = m.verified_evidence || {};
      const vk = v.score === 1 ? ['ok', ui.right] : (v.answer ? ['bad', ui.wrong] : ['none', ui.no_answer]);
      head.querySelector('.mcard__badges').replaceChildren(stateBadge(vk[0], vk[1]));
      const summ = C.metrics.items.find((x) => x.key === 'Summ');
      cardEl.append(h('p', { class: 'mcard__sum' }, `${summ.name} (${summ.abbr}): ${summ.line}`),
        h('div', { class: 'mcard__body' }, h('div', { class: 'answer' }, h('span', { class: 'lbl' }, 'Answer after the complete verified history'), h('p', null, v.answer ? dash(v.answer) : ui.no_answer)),
          h('p', { class: 'credit' }, `End to end, the same agent is ${sk === 'ok' ? 'right' : sk === 'none' ? 'without a final answer' : 'wrong'} on this question.`)));
      return cardEl;
    }
    const sum = [`${fmtInt(m.n_calls)} tool call${m.n_calls === 1 ? '' : 's'}`, `${fmtInt(m.n_failed)} failed`];
    if (m.n_format_errors) sum.push(`${fmtInt(m.n_format_errors)} repl${m.n_format_errors === 1 ? 'y' : 'ies'} without a valid tool call`);
    sum.push(m.reached_evidence ? 'reached the evidence window' : 'did not reach the evidence window');
    const calls = callsOf(m, side);
    const callList = calls.length ? h('ol', { class: 'calls', 'aria-label': ui.tool_calls }, calls.map(({ c, idx, id: cid }) => callItem(c, idx, cid))) : h('p', { class: 'state state--none' }, icon('none'), ui.no_tool_call);
    cardEl.append(h('p', { class: 'mcard__sum' }, sum.join(' · ')),
      h('div', { class: 'mcard__body' },
        h('div', { class: 'answer' }, h('span', { class: 'lbl' }, ui.answer), h('p', null, m.answered && m.answer ? dash(m.answer) : ui.no_answer)),
        judgeBlock(m), callList));
    return cardEl;
  }
  function buildReference(qd) {
    const ev = qd.timeline.evidence;
    const steps = qd.reference.steps.map((s2, i) => {
      const isEv = !!s2.defines_evidence;
      const args = s2.args ? Object.entries(s2.args).map(([k, v]) => `${k}: ${typeof v === 'string' ? v : JSON.stringify(v)}`).join(', ') : '';
      const li = h('li', { class: `rstep${isEv ? ' is-evid' : ''}`, id: `ref-${i + 1}` }, h('span', { class: 'rstep__n', title: isEv ? 'This step defines the evidence window' : null }, i + 1),
        h('div', null, h('div', { class: 'call__h' }, toolChip(s2.tool, { xs: true }), s2.window ? h('span', { class: 'winchip' }, win(s2.window)) : null, isEv ? h('span', { class: 'call__hit' }, 'evidence window') : null),
          s2.thought ? clampBlock('call__th', dash(s2.thought), 3) : null, args ? clampBlock('call__args', args, 2) : null,
          s2.output ? clampBlock('call__out', [h('span', { class: 'lbl' }, 'Output'), dash(s2.output)], 4) : null));
      li.querySelector('div').append(moreToggle(li));
      return li;
    });
    return h('section', { class: 'refp', 'data-panel': 'ref', 'aria-label': ui.verified },
      h('header', { class: 'refp__h' }, h('h4', null, ui.verified), h('p', { class: 'credit' }, `${steps.length} steps, then the answer · one valid path among several`)),
      h('ol', { class: 'rsteps' }, steps, h('li', { class: 'rstep rstep--ans' }, h('span', { class: 'rstep__n' }, icon('check')),
        h('div', null, h('p', { class: 'lbl' }, `Verified ${ui.answer.toLowerCase()}`), h('p', { class: 'rstep__a' }, dash(qd.reference.answer))))));
  }

  /* ================================================ hash routing */
  function applyHash(hash, { write = true } = {}) {
    const p = new URLSearchParams(String(hash).replace(/^#explorer\??/, ''));
    st.tab = p.get('tab') === 'verified' ? 'verified' : 'end';
    const view = p.get('show');
    st.view = SA.views[view] ? view : 'paper';
    viewSel.value = st.view;
    drawStrip();
    let key = p.get('q');
    if (!QK[key]) {
      const list = (SA.views[st.view] || []).filter((k) => QK[k]);
      key = st.view !== 'paper' && list.length ? list[0]
        : (I.try_these.find((t) => QK[t.key]?.subset) || {}).key || SA.views.paper.find((k) => QK[k]) || Q[0].key;
    }
    const q = QK[key];
    const l = idOf(p.get('left') || ''), r = idOf(p.get('right') || '');
    st.left = MODEL[l] && evaluated(q, l) ? l : null;
    st.right = MODEL[r] && evaluated(q, r) && r !== st.left ? r : null;
    return selectQuestion(key, { push: false, keepModels: true, write });
  }
  X = { applyHash };
  el.dataset.ready = '1';
  // on mount the URL is rewritten only when it already points at the explorer (a deep link); otherwise the state stays in memory
  // until the reader acts in the explorer, so links to other sections keep their hash
  const start = pendingHash || location.hash || '';
  applyHash(start, { write: start.startsWith('#explorer') });
  pendingHash = null;
}
