/* Worked examples (paper Figs. 14-17, labelled collectively): the clip of the moment that matters, the figure's eight evenly spaced
   frames of the video (not the agents' input frames), where the verified trajectory and three agents looked, the verified steps
   and what each agent did. The clip plays while it is on screen; the playhead on the timeline follows its source time
   (data/video.json) and the step under it shows its output (every output is also in the timeline's tooltips). */
import { $, $$, h, icon, fetchJSON, fmt, fmtInt, tsec, win, durWords, dash, toolChip, stateBadge, slugOf, errorPanel } from './util.js';
import { laneTimeline } from './timeline.js';
import { managed, srcTime } from './video.js';

export async function mount(el) {
  let K, C, M, VJ;
  try { [K, C, M, VJ] = await Promise.all([fetchJSON('data/cases.json'), fetchJSON('data/content.json'), fetchJSON('data/media.json'), fetchJSON('data/video.json')]); } catch (e) {
    el.dataset.ready = '1';
    el.replaceChildren(errorPanel('The worked examples could not be loaded.', () => { el.dataset.mounted = ''; mount(el); }));
    return;
  }
  el.style.minHeight = '';
  const copy = Object.fromEntries(C.cases.items.map((it) => [it.key, it]));
  const ui = C.explorer.ui;
  const CLIP = Object.fromEntries(VJ.clips.map((c) => [c.id, c]));
  let cur = 0, player = null;
  const tabs = h('div', { class: 'ctabs', role: 'tablist', 'aria-label': 'Worked examples' });
  const panel = h('div', { class: 'case', role: 'tabpanel', id: 'case-panel', tabindex: '-1' });
  K.cases.forEach((c, i) => {
    const it = copy[c.key];
    const b = h('button', { class: 'ctab', type: 'button', role: 'tab', id: `casetab-${c.key}`, 'aria-controls': 'case-panel', 'aria-selected': String(i === 0), tabindex: i === 0 ? '0' : '-1' },
      h('span', { class: 'ctab__t' }, it.title));
    b.addEventListener('click', () => select(i));
    b.addEventListener('keydown', (e) => {
      if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
      const j = (i + (e.key === 'ArrowRight' ? 1 : K.cases.length - 1)) % K.cases.length;
      select(j); $(`#casetab-${K.cases[j].key}`).focus();
    });
    tabs.append(b);
  });
  el.replaceChildren(tabs, panel);
  el.dataset.ready = '1';

  function select(i) {
    cur = i;
    $$('[role="tab"]', tabs).forEach((b, j) => { b.setAttribute('aria-selected', String(j === i)); b.tabIndex = j === i ? 0 : -1; });
    panel.setAttribute('aria-labelledby', `casetab-${K.cases[i].key}`);
    if (player) { player.pause(); player = null; }
    panel.classList.toggle('has-now', false);
    panel.replaceChildren(...render(K.cases[i]));
  }

  function render(c) {
    const it = copy[c.key];
    const D = c.video.duration;
    const mv = M.videos[c.video.path];
    const clip = CLIP[VJ.index.examples[c.key]];
    // where everyone looked
    const refLane = { name: 'Reference', title: ui.verified, short: 'Reference', ref: true,
      calls: c.verified.steps.map((s2, i) => ({ tool: s2.tool, w: s2.window, idx: i + 1, hit: false,
        tip: () => [h('b', null, `Reference · step ${s2.n}`), h('span', { class: 'tt-m tt-mono' }, `${s2.tool}${s2.window ? ` · ${win(s2.window)}` : ''}`), h('span', { class: 'tt-out' }, dash(s2.output))] })) };
    const agentLanes = c.agents.map((a) => ({ name: a.name, short: a.name,
      calls: a.steps.filter((x) => !x.format_error).map((x, i) => ({ tool: x.tool === '(not a tool)' ? null : x.tool, w: x.window, failed: x.failed, hit: x.hit, idx: i + 1,
        tip: () => [h('b', null, `${a.name} · call ${i + 1}`), h('span', { class: 'tt-m tt-mono' }, `${x.tool}${x.window ? ` · ${win(x.window)}` : ''}`),
          h('span', { class: 'tt-m' }, x.failed ? `Failed: ${x.error || 'tool error'}` : (x.hit ? 'Output · reached the evidence window' : 'Output')), x.output ? h('span', { class: 'tt-out' }, dash(String(x.output).slice(0, 180))) : null] })) }));
    const tl = laneTimeline({ duration: D, lanes: [refLane, ...agentLanes], evidence: c.evidence_window, inputTimes: mv ? mv.input_times : [], stripTimes: [],
      label: `Where the verified trajectory and the three agents looked in the ${durWords(D)} ${c.video.kind}; verified evidence window ${win(c.evidence_window)}.` });
    const playhead = h('span', { class: 'tl__head', hidden: true });
    $('.lanes', tl)?.append(playhead);
    tl.prepend(h('div', { class: 'tl__labels' }, h('span', null, `Where they looked · ${durWords(D)}`), h('span', null, `${ui.evidence_window} ${win(c.evidence_window)}`)));
    // the clip
    let media = null;
    if (clip) {
      const vid = h('video', { muted: true, playsinline: true, loop: true, preload: 'none', poster: clip.poster, width: String(clip.width), height: String(clip.height), 'aria-label': clip.alt },
        h('source', { src: clip.src, type: clip.type }));
      vid.muted = true;
      const tEl = h('b', null, `${tsec(clip.source_window[0])} s`);
      const toggle = h('button', { class: 'pill pill--stage', type: 'button', 'data-act': 'toggle' }, icon('pause'), icon('play'), h('span', null, 'Pause'));
      media = h('div', { class: 'case__video' }, h('div', { class: 'viewer__v' }, vid, h('p', { class: 'vtime' }, tEl, h('span', null, clip.speed > 1 ? `${clip.speed}×` : 'real time'))),
        h('div', { class: 'viewer__bar' }, toggle, h('p', { class: 'viewer__cap' }, h('span', { class: 'credit', title: clip.credit }, `Video: ${clip.source_dataset} · ${win(clip.source_window)}${clip.speed > 1 ? `, ${clip.speed}×` : ''}`))));
      requestAnimationFrame(() => {
        player = managed(vid, { button: toggle, threshold: 0.35, onFrame: (t) => {
          const src = srcTime(clip.timemap, t);
          tEl.textContent = `${src.toFixed(1)} s`;
          playhead.hidden = false;
          playhead.style.left = `calc(var(--lane-label) + 10px + (100% - var(--lane-label) - 60px) * ${Math.max(0, Math.min(1, src / D))})`;
          panel.classList.add('has-now');
          $$('.cstep', panel).forEach((li) => {
            const w = li.dataset.win ? li.dataset.win.split(',').map(Number) : null;
            li.classList.toggle('is-now', !!w && src >= w[0] && src <= w[1] && w[1] - w[0] < D * 0.9);
          });
        } });
      });
    }
    const even = c.frames.filter((f) => f.kind === 'evenly_spaced');
    const frames = h('div', { class: 'case__frames' }, h('p', { class: 'lbl lbl--stage' }, 'Eight evenly spaced frames of the video'),
      h('ol', { class: 'fstrip fstrip--img' }, even.map((f) => h('li', { class: `ftile${f.in_evidence_window ? ' is-evid' : ''}` },
        h('img', { src: f.thumb, width: '480', height: String(Math.round((480 * f.h) / f.w)), alt: f.alt, loading: 'lazy', decoding: 'async' }),
        h('span', { class: 'ftile__t' }, h('b', null, `${fmt(f.t, 1)} s`))))));
    tl.title = 'Ticks: the 32 frames the agents saw. Lanes: the time windows each call looked at.';
    const stage = h('div', { class: 'case__stage stage' }, media, frames, tl,
      c.video.source === 'Cataract-LMM' ? h('p', { class: 'stage__note' }, 'Frames cropped to remove burned-in text.') : null);
    // the verified steps and the three agents
    const vsteps = h('ol', { class: 'csteps' }, it.steps.map((s2, i) => {
      const vs = c.verified.steps[i];
      return h('li', { class: 'cstep', 'data-win': vs.window ? vs.window.join(',') : '' }, h('span', { class: 'cstep__n' }, s2.n),
        h('div', null, h('p', { class: 'cstep__goal' }, s2.goal), h('p', { class: 'cstep__out' }, toolChip(vs.tool, { xs: true }), vs.window ? h('span', { class: 'winchip' }, win(vs.window)) : null,
          h('span', { class: 'cstep__o' }, s2.output))));
    }));
    const agents = h('ul', { class: 'agents3' }, c.agents.map((a) => {
      const kind = a.score === 1 ? ['ok', ui.right] : (!a.answered ? ['none', ui.no_answer] : ['bad', ui.wrong]);
      return h('li', { class: 'arow' }, h('span', { class: 'arow__n' }, a.name), stateBadge(kind[0], kind[1]));
    }));
    const others = c.agents.map((a) => slugOf(a.model));
    const head = h('div', { class: 'case__head' },
      h('p', { class: 'case__meta' }, `${c.figure.replace('Figures', 'Figs.')} · ${it.video} · ${it.source}`),
      h('h3', { class: 'case__q' }, `“${it.question}”`));
    const text = h('div', { class: 'case__text' },
      h('div', { class: 'gold gold--compact' }, h('p', { class: 'gold__k' }, 'Reference answer'), h('p', { class: 'gold__a' }, it.reference)),
      h('p', { class: 'lbl' }, ui.verified), vsteps,
      h('p', { class: 'lbl' }, ui.agents), agents,
      h('details', { class: 'more' }, h('summary', null, h('span', null, 'More'), icon('chev')),
        h('div', { class: 'more__in' }, h('p', null, h('b', null, `${C.cases.labels.tests}. `), it.tests), h('p', null, it.agents), it.footnote ? h('p', { class: 'note' }, it.footnote) : null)),
      h('a', { class: 'pill pill--outline pill--onpaper', href: `#explorer?q=${c.key}&left=${others[0]}&right=${others[1]}` }, 'Open in the explorer', icon('right')));
    return [head, stage, text];
  }
  select(0);
}
