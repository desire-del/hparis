/* PRISM front end. Renders precomputed Task 2 results (window.PRISM_DATA, written by
   scripts/prism_export.py). No model runs in the browser; every number shown is read
   from the export or aggregated exactly from its counts and sums.
   Layout rule: each card = a title that states the answer, one chart, one sentence. */
(function () {
  'use strict';
  const D = window.PRISM_DATA;
  if (!D || !window.Plotly) {
    document.body.insertAdjacentHTML('afterbegin', '<div style="padding:12px 16px;background:#FEF3C7;color:#78350F">' +
      (D ? 'The chart library could not be loaded (internet connection needed for Plotly).' : 'data/prism-data.js is missing: run scripts/prism_export.py.') + '</div>');
    if (!D) return;
  }

  // ------------------------------------------------------------------ constants
  const SRC = D.meta.sources;
  const SRC_LABEL = Object.fromEntries(SRC.map(s => [s, D.meta.analyzed.by_source[s].label]));
  const SRC_SHORT = { assemblee: 'Assemblée', senat: 'Sénat', uk_commons: 'UK Commons', us_congress: 'US Congress' };
  const SRC_COLOR = { assemblee: '#184f95', senat: '#9085e9', uk_commons: '#eb6834', us_congress: '#1baf7a' };
  const SRC_SYM = { assemblee: 'circle', senat: 'square', uk_commons: 'diamond', us_congress: 'triangle-up' };
  const C = { navy: '#18334C', topic: '#4C83C3', topic2: '#86ABD9', source: '#278B77', time: '#D97706', resid: '#9575CD',
    base: '#94A3B8', fmt: '#64748B', inter: '#5B6B82', expct: '#334E68', grid: '#EEF2F6', border: '#E2E8F0', muted: '#64748B', ink: '#0F1E2E' };
  const DIV = [[0, '#104281'], [0.18, '#3987e5'], [0.36, '#9ec5f4'], [0.5, '#f0efec'], [0.64, '#f2a7a6'], [0.82, '#e34948'], [1, '#9e2726']];
  const SEQ = [[0, '#f4f8fd'], [0.2, '#cde2fb'], [0.4, '#86b6ef'], [0.6, '#3987e5'], [0.8, '#1c5cab'], [1, '#0d366b']];
  const CAT4 = ['#2a78d6', '#eb6834', '#1baf7a', '#6250d6'];
  const T = D.topics.global;
  const K = T.length;
  const SHORT = D.topics.short_id;
  const TNAME = T.map(t => t.name);
  const PER = D.meta.periods;
  const EDGES = D.meta.period_edges;
  const AXU = { valence: 'Valence', arousal: 'Arousal' };
  const E = D.explained;
  const N = D.meta.analyzed.n;
  const INST = (D.robustness && D.robustness.instruments) || {};
  // topics ordered by pooled share, interjections last (used by every topic chart)
  const TORDER = T.map(t => t.id).filter(i => i !== SHORT).sort((a, b) => T[b].n - T[a].n).concat([SHORT]);

  // ------------------------------------------------------------------ helpers
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const ok = x => x !== null && x !== undefined && isFinite(x);
  const f = (x, d = 2) => ok(x) ? x.toFixed(d) : '–';
  const sg = (x, d = 2) => ok(x) ? (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(d) : '–';
  const pc = (x, d = 0) => ok(x) ? (100 * x).toFixed(d) + ' %' : '–';
  const it = x => ok(x) ? Math.round(x).toLocaleString('en-US') : '–';
  const ord = p => { const n = Math.max(1, Math.min(99, Math.round(100 * p))); const s = (n % 100 >= 11 && n % 100 <= 13) ? 'th' : ({ 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th'); return n + s; };
  const periodOf = y => { for (let i = 0; i < EDGES.length - 1; i++) if (y >= EDGES[i] && y < EDGES[i + 1]) return i; return -1; };
  const opts = (sel, items, val) => { sel.innerHTML = items.map(([v, l]) => `<option value="${v}">${esc(l)}</option>`).join(''); if (val !== undefined) sel.value = String(val); };
  const html = (id, h) => { const el = $(id); if (el) el.innerHTML = h; };
  const low = s => s.charAt(0).toLowerCase() + s.slice(1);
  function seg(id, cb) {
    const el = $(id);
    el.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      el.querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      cb(b.dataset.v);
    });
  }
  function setSeg(id, v) { $(id).querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x.dataset.v === v))); }
  function tabs(id, cb) {
    const el = $(id);
    el.addEventListener('click', e => {
      const b = e.target.closest('button'); if (!b) return;
      el.querySelectorAll('button').forEach(x => x.setAttribute('aria-selected', String(x === b)));
      cb(b.dataset.t);
    });
  }
  function rankCorr(a, b) {
    const rk = v => { const o = v.map((x, i) => [x, i]).sort((p, q) => p[0] - q[0]); const r = Array(v.length); o.forEach((p, i) => { r[p[1]] = i; }); return r; };
    const ra = rk(a), rb = rk(b), n = a.length, m = (n - 1) / 2;
    let sab = 0, saa = 0, sbb = 0;
    for (let i = 0; i < n; i++) { sab += (ra[i] - m) * (rb[i] - m); saa += (ra[i] - m) ** 2; sbb += (rb[i] - m) ** 2; }
    return sab / Math.sqrt(saa * sbb);
  }
  const instWithin = (ax, src) => Object.values(INST).map(o => o[ax] && o[ax].shift_share_full && o[ax].shift_share_full[src]).filter(Boolean).map(v => v[2]);

  // ------------------------------------------------------------------ plotly
  const FONT = { family: 'Inter, system-ui, -apple-system, sans-serif', size: 12, color: '#334155' };
  const AX = { gridcolor: C.grid, zerolinecolor: '#CBD5E1', linecolor: C.border, tickcolor: C.border, automargin: true, title: { font: { size: 12, color: C.muted }, standoff: 8 } };
  function lay(o) {
    const out = Object.assign({ font: FONT, paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', margin: { l: 56, r: 14, t: 10, b: 44 },
      hoverlabel: { bgcolor: '#fff', bordercolor: C.border, font: { family: FONT.family, color: C.ink, size: 12 }, align: 'left' },
      showlegend: false, legend: { orientation: 'h', y: 1.08, x: 0, font: { size: 11.5 } }, hovermode: 'closest' }, o);
    for (const k of Object.keys(o).concat(['xaxis', 'yaxis'])) if (/^[xy]axis\d*$/.test(k)) out[k] = Object.assign({}, AX, o[k] || {}, { title: Object.assign({}, AX.title, (o[k] || {}).title || {}) });
    return out;
  }
  const CFG = { displayModeBar: false, responsive: true };
  function draw(id, data, layout) {
    const el = $(id); if (!window.Plotly) return;
    if (el.querySelector('.empty')) el.innerHTML = '';
    Plotly.react(el, data, lay(layout), CFG);
  }
  function fresh(id) { const el = $(id); if (window.Plotly) Plotly.purge(el); el.innerHTML = ''; }
  function empty(id, msg) { fresh(id); $(id).innerHTML = `<div class="empty" style="height:100%">${esc(msg)}</div>`; }
  const cbar = t => ({ thickness: 10, len: 0.7, title: { text: t, side: 'top', font: { size: 11 } }, outlinewidth: 0, tickfont: { size: 10.5 } });

  // ------------------------------------------------------------------ exact aggregation of (source, topic, year) cells
  function agg(ax, filt, key) {
    const o = ax === 'valence' ? 4 : 6, m = new Map();
    for (const r of D.cells) {
      if (filt && !filt(r)) continue;
      const k = key(r); let a = m.get(k);
      if (!a) { a = { n: 0, s: 0, q: 0 }; m.set(k, a); }
      a.n += r[3]; a.s += r[o]; a.q += r[o + 1];
    }
    for (const a of m.values()) { a.m = a.s / a.n; a.sd = a.n > 1 ? Math.sqrt(Math.max(0, (a.q - a.n * a.m * a.m) / (a.n - 1))) : NaN; a.se = a.sd / Math.sqrt(a.n); }
    return m;
  }
  function filt({ src = 'all', topic = 'all', period = 'all' }) {
    const si = src === 'all' ? -1 : SRC.indexOf(src), tp = topic === 'all' ? -1 : +topic, pe = period === 'all' ? -1 : +period;
    return r => (si < 0 || r[0] === si) && (tp < 0 || r[1] === tp) && (pe < 0 || periodOf(r[2]) === pe);
  }

  // ================================================================== OVERVIEW
  function renderOverview() {
    const m = D.meta, c = m.corpus || {}, bs = m.analyzed.by_source;
    const total = (c.train || 0) + (c.test || 0);
    const nFr = SRC.filter(s => bs[s].lang === 'fr').length;
    const kp = [
      [it(N), 'speeches analysed', total ? `of ${f(total / 1e6, 2)} M in the dataset` : '', total ? `The test split: a random 30 % of the ${it(total)} speeches, stratified by parliament and year, the only split with emotion predictions.` : ''],
      [String(SRC.length), 'parliaments', `${nFr} French · ${SRC.length - nFr} English-speaking`, SRC.map(s => SRC_LABEL[s]).join(', ')],
      [String(K - 1), 'global topics', `+ ${D.topics.local[SRC[0]].length - 2} local topics per chamber`, 'Speeches under 6 words form an extra category.'],
      [`${m.analyzed.y0}–${m.analyzed.y1}`, 'coverage', 'varies by chamber', SRC.map(s => `${SRC_SHORT[s]} ${bs[s].y0}–${bs[s].y1}`).join(' · ')],
    ];
    html('kpis', kp.map(([v, l, d, t]) => `<div class="kpi" title="${esc(t)}"><div class="v">${esc(v)}</div><div class="l">${esc(l)}</div><div class="d">${esc(d)}</div></div>`).join(''));
    html('findings', [findingKind(), findingAgenda(), findingMislead()].filter(Boolean).map((x, i) =>
      `<a class="finding" href="${x.href}"><div class="tag">Finding ${i + 1}</div><h3>${x.h}</h3><div class="big">${x.big}</div><div class="cap">${x.cap}</div><div class="i">${x.i} →</div></a>`).join(''));
  }

  function findingKind() {
    const sh = E.arousal.shapley_r2 || {};
    const topic = (sh['global topic'] || 0) + (sh['local topic'] || 0), par = sh.parliament || 0, yr = sh.time || 0;
    const prof = (D.profile.arousal || []).filter(p => p.id !== SHORT).sort((a, b) => a.z - b.z);
    if (!ok(topic) || !prof.length) return null;
    const dt = D.robustness && D.robustness.dict_topics && D.robustness.dict_topics.arousal;
    const dict = dt && dt.shapley_r2 ? dt.shapley_r2['global topic'] : null;
    return {
      h: ok(dict) && dict < 0.25 * topic ? 'Emotion follows the kind of speech, not the policy domain' : 'Emotion follows the kind of speech, not the chamber or the era',
      big: pc(topic),
      cap: `of arousal variation is explained by topic. Parliament: ${pc(par, 1)}, year: ${pc(yr, 1)}${ok(dict) ? `, policy themes: ${pc(dict, 1)}` : ''}.`,
      i: `${TNAME[prof[prof.length - 1].id]} are the most activated, ${low(TNAME[prof[0].id])} the calmest`,
      href: '#dynamics',
    };
  }

  function findingAgenda() {
    const ax = 'arousal', rows = [];
    for (const s of SRC) { const w = D.shift_share[ax][s].windows.full; if (w && w.ci_total && (w.ci_total[0] > 0 || w.ci_total[1] < 0)) rows.push({ s, w }); }
    if (!rows.length) return null;
    rows.sort((a, b) => Math.abs(b.w.total) - Math.abs(a.w.total));
    const top = rows.slice(0, 2), a = top[0], b = top[1];
    const same = r => Math.sign(r.w.within) === Math.sign(r.w.total) && Math.sign(r.w.composition) === Math.sign(r.w.total);
    const nWithin = top.filter(r => Math.abs(r.w.within) > Math.abs(r.w.composition)).length, up = top.every(r => r.w.total > 0);
    const names = top.map(r => SRC_SHORT[r.s]).join(' and ');
    const h = nWithin === top.length ? (up ? `${names} became more activated on the same topics` : `${names} changed tone on the same topics`) : 'Agenda and tone both move parliamentary arousal';
    if (!same(a)) return { h, big: `${sg(a.w.within)} SD`, cap: `within-topic change in ${SRC_SHORT[a.s]} arousal (${a.w.p0} → ${a.w.p1}).`, i: 'Agenda vs tone decomposition', href: '#decomposition' };
    return {
      h, big: pc(a.w.within / a.w.total),
      cap: `of the rise in ${SRC_SHORT[a.s]} arousal (${sg(a.w.total)} SD, ${a.w.p0} → ${a.w.p1}) happens within the same topics` + (b && same(b) ? `. ${SRC_SHORT[b.s]}: ${pc(b.w.within / b.w.total)}.` : '.'),
      i: 'Same issues, debated with more intensity', href: '#decomposition',
    };
  }

  function findingMislead() {
    const c = [];
    for (const ax of ['arousal', 'valence']) for (const s of SRC) {
      const w = D.shift_share[ax][s].windows.full;
      if (!w || !w.ci_within || !w.ci_composition) continue;
      const sigW = w.ci_within[0] > 0 || w.ci_within[1] < 0, sigC = w.ci_composition[0] > 0 || w.ci_composition[1] < 0;
      if (sigW && sigC && Math.sign(w.within) !== Math.sign(w.composition)) c.push({ ax, s, w });
    }
    if (!c.length) return null;
    c.sort((p, q) => Math.abs(q.w.within) - Math.abs(p.w.within));
    const pick = []; for (const x of c) if (!pick.some(p => p.s === x.s) && pick.length < 2) pick.push(x);
    const a = pick[0], b = pick[1];
    return {
      h: 'Raw trends mislead, in both directions',
      big: `${sg(a.w.within)} SD`,
      cap: `within-topic change in ${SRC_SHORT[a.s]} ${a.ax}, behind a raw change of ${sg(a.w.total)}` + (b ? `. ${SRC_SHORT[b.s]} ${b.ax}: raw ${sg(b.w.total)}, within topics ${sg(b.w.within)}.` : '.'),
      i: 'Raw averages can hide or invert a change in tone', href: '#decomposition',
    };
  }

  // ================================================================== TOPICS
  const tp = { level: 'global', sel: TORDER[0], locSrc: 'uk_commons', locSel: null, evoSrc: 'us_congress', evo: [] };
  const localOrder = s => { const L = D.topics.local[s], kl = L.length; return L.map(t => t.id).filter(j => j < kl - 2).sort((a, b) => L[b].n - L[a].n).concat([kl - 2, kl - 1]); };

  function topicTitle() {
    const j = D.topics.jsd_pairs; if (!j) return 'Topic shares by parliament';
    const e = Object.entries(j).sort((a, b) => a[1] - b[1]);
    const far = SRC.map(s => [s, e.filter(([p]) => p.split('-').includes(s)).reduce((a, x) => a + x[1], 0)]).sort((a, b) => b[1] - a[1])[0][0];
    const [a, b] = e[0][0].split('-');
    return `${SRC_SHORT[a]} and ${SRC_SHORT[b]} share almost the same agenda; ${SRC_SHORT[far]} stands apart`;
  }

  function renderTopicCard() {
    fresh('chTopic');
    if (tp.level === 'global') {
      html('thTitle', esc(topicTitle()));
      const z = TORDER.map(i => SRC.map((s, j) => 100 * T[i].n_src[j] / D.meta.analyzed.by_source[s].n));
      const cd = TORDER.map(i => SRC.map((s, j) => T[i].n_src[j]));
      const r = TORDER.indexOf(tp.sel);
      draw('chTopic', [{ type: 'heatmap', x: SRC.map(s => SRC_SHORT[s]), y: TORDER.map(i => TNAME[i]), z, customdata: cd, colorscale: SEQ, zmin: 0, zmax: Math.max(...z.flat()), xgap: 2, ygap: 2,
        texttemplate: '%{z:.1f}', textfont: { size: 11.5 }, colorbar: cbar('%'),
        hovertemplate: '<b>%{y}</b><br>%{x}<br>%{z:.1f} % of the parliament\'s speeches<br>%{customdata:,} speeches<extra></extra>' }],
      { margin: { l: 10, r: 10, t: 8, b: 30 }, yaxis: { autorange: 'reversed', showgrid: false, ticks: '' }, xaxis: { showgrid: false, ticks: '' },
        shapes: [{ type: 'rect', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: r - 0.5, y1: r + 0.5, line: { color: C.navy, width: 2 } }] });
      html('thTake', 'Share of each parliament\'s speeches (columns sum to 100 %). Click a row to see the topic.');
      renderTopicDetail();
    } else {
      const s = tp.locSrc, L = D.topics.local[s], nS = D.meta.analyzed.by_source[s].n, order = localOrder(s);
      if (tp.locSel === null || !L[tp.locSel]) tp.locSel = order[0];
      html('thTitle', `${esc(SRC_LABEL[s])}: its own topics, and where they fall among the global ones`);
      const r = order.indexOf(tp.locSel);
      draw('chTopic', [{ type: 'heatmap', x: TORDER.map(i => TNAME[i]), y: order.map(j => `${L[j].name} · ${f(100 * L[j].n / nS, 1)} %`),
        z: order.map(j => TORDER.map(i => L[j].align[i] === null ? null : 100 * L[j].align[i])), colorscale: SEQ, zmin: 0, zmax: 100, xgap: 1, ygap: 1, colorbar: cbar('%'),
        hovertemplate: '<b>%{y}</b> → %{x}<br>%{z:.0f} % of the local topic\'s speeches<extra></extra>' }],
      { margin: { l: 10, r: 10, t: 8, b: 10 }, yaxis: { autorange: 'reversed', showgrid: false, ticks: '' }, xaxis: { tickangle: -40, showgrid: false, ticks: '', tickfont: { size: 10.5 } },
        shapes: [{ type: 'rect', xref: 'paper', x0: 0, x1: 1, yref: 'y', y0: r - 0.5, y1: r + 0.5, line: { color: C.navy, width: 2 } }] });
      html('thTake', 'Each row (a local topic and its share of speeches) sums to 100 %. Click a row to see its words.');
      renderLocalDetail();
    }
    const el = $('chTopic');
    if (el.on) el.on('plotly_click', ev => {
      const i = ev.points[0].pointIndex[0];
      if (tp.level === 'global') tp.sel = TORDER[i]; else tp.locSel = localOrder(tp.locSrc)[i];
      renderTopicCard();
    });
  }

  function renderTopicDetail() {
    const t = T[tp.sel];
    const shares = SRC.map((s, j) => [s, t.n_src[j] / D.meta.analyzed.by_source[s].n]).sort((a, b) => b[1] - a[1]);
    const ex = D.meta.has_text && t.examples ? t.examples[shares[0][0]] : null;
    html('topicDetail', `<div class="fade">
      <div class="lab">Global topic</div><h3>${esc(t.name)}</h3>
      <div class="stats"><div><b>${it(t.n)}</b>speeches</div><div><b>${pc(t.n / N, 1)}</b>of all</div><div><b>${esc(SRC_SHORT[shares[0][0]])}</b>most frequent</div></div>
      ${t.kw_en.length ? `<div class="lab">Words · English</div><div>${t.kw_en.slice(0, 8).map(w => `<span class="kw">${esc(w)}</span>`).join('')}</div>` : ''}
      ${t.kw_fr.length ? `<div class="lab">Words · French</div><div>${t.kw_fr.slice(0, 8).map(w => `<span class="kw">${esc(w)}</span>`).join('')}</div>` : ''}
      ${ex ? `<div class="lab">Example (names masked)</div><blockquote>${esc(ex)}<cite>${esc(SRC_LABEL[shares[0][0]])}</cite></blockquote>` : ''}</div>`);
  }

  function renderLocalDetail() {
    const s = tp.locSrc, L = D.topics.local[s], t = L[tp.locSel], nS = D.meta.analyzed.by_source[s].n;
    const best = t.align.map((v, i) => [i, v || 0]).sort((a, b) => b[1] - a[1])[0];
    const lc = (D.local_cells[s] || {})[t.id];
    html('topicDetail', `<div class="fade">
      <div class="lab">Local topic · ${esc(SRC_SHORT[s])}</div><h3>${esc(t.name)}</h3>
      <div class="stats"><div><b>${pc(t.n / nS, 1)}</b>of its speeches</div><div><b>${lc ? sg(lc.a) : '–'}</b>mean arousal (z)</div></div>
      ${t.kw.length ? `<div class="lab">Words</div><div>${t.kw.slice(0, 10).map(w => `<span class="kw">${esc(w)}</span>`).join('')}</div>` : ''}
      <div class="lab">Main global topic</div><div>${esc(TNAME[best[0]])} <span class="muted">(${pc(best[1])} of its speeches)</span></div></div>`);
  }

  function defaultEvo(s) {
    return D.topics.changes[s].pts.map((v, i) => [i, Math.abs(v)]).filter(x => x[0] !== SHORT).sort((a, b) => b[1] - a[1]).slice(0, 3).map(x => x[0]);
  }
  function renderEvo() {
    $('evoTopics').innerHTML = TORDER.map(i => `<button class="chip" data-t="${i}" aria-pressed="${tp.evo.includes(i)}">${esc(TNAME[i])}</button>`).join('');
    const s = tp.evoSrc, yc = D.topics.year_counts[s];
    const rows = yc.years.map((y, k) => [y, yc.counts[k], yc.counts[k].reduce((a, b) => a + b, 0)]).filter(r => r[2] >= 200);
    const traces = tp.evo.map((i, slot) => ({
      type: 'scatter', mode: 'lines+markers', name: TNAME[i], x: rows.map(r => r[0]), y: rows.map(r => 100 * r[1][i] / r[2]), customdata: rows.map(r => [r[1][i], r[2]]),
      line: { color: CAT4[slot % 4], width: 2 }, marker: { size: 5 },
      hovertemplate: `<b>${esc(TNAME[i])}</b> · %{x}<br>%{y:.1f} % of speeches (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>`,
    }));
    if (!traces.length) empty('chTopicEvo', 'Select at least one topic.');
    else draw('chTopicEvo', traces, { showlegend: true, yaxis: { title: { text: 'share of speeches (%)' }, rangemode: 'tozero' }, margin: { l: 56, r: 14, t: 30, b: 34 } });
    const ch = D.topics.changes[s];
    const top = ch.pts.map((v, i) => [i, v]).filter(x => x[0] !== SHORT).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    html('evoTitle', `${esc(SRC_LABEL[s])}: ${esc(low(TNAME[top[0][0]]))} ${sg(top[0][1], 1)} points since ${ch.p0}`);
    html('evoTake', `Next largest shifts to ${ch.p1}: ${top.slice(1, 3).map(([i, v]) => `${esc(TNAME[i])} ${sg(v, 1)} pts`).join(', ')}.`);
  }

  function initTopics() {
    opts($('locSrc'), SRC.map(s => [s, SRC_LABEL[s]]), tp.locSrc);
    $('locSrc').addEventListener('change', e => { tp.locSrc = e.target.value; tp.locSel = null; renderTopicCard(); });
    tabs('topicTabs', t => { tp.level = t; $('locSrcWrap').classList.toggle('hidden', t !== 'local'); renderTopicCard(); });
    renderTopicCard();
    opts($('evoSrc'), SRC.map(s => [s, SRC_LABEL[s]]), tp.evoSrc);
    tp.evo = defaultEvo(tp.evoSrc);
    $('evoSrc').addEventListener('change', e => { tp.evoSrc = e.target.value; tp.evo = defaultEvo(e.target.value); renderEvo(); });
    $('evoTopics').addEventListener('click', e => {
      const b = e.target.closest('.chip'); if (!b) return; const i = +b.dataset.t, a = tp.evo, k = a.indexOf(i);
      if (k >= 0) a.splice(k, 1); else { a.push(i); if (a.length > 4) a.shift(); }
      renderEvo();
    });
    renderEvo();
  }

  // ================================================================== EMOTIONAL DYNAMICS (one card, four tabs)
  const dyn = { ax: 'arousal', src: 'uk_commons', topic: 'all', period: 'all', tab: 'ts' };
  const trendOf = (ax, s) => [(E[ax].trend_raw || []).find(t => t.source === s), (E[ax].trend_constant_mix || []).find(t => t.source === s && t.series === 'constant_mix')];

  function periodShape(xref) {
    if (dyn.period === 'all') return [];
    const p = +dyn.period;
    return [{ type: 'rect', xref: xref || 'x', yref: 'paper', x0: EDGES[p] - 0.5, x1: Math.min(EDGES[p + 1], 2027) - 0.5, y0: 0, y1: 1, fillcolor: 'rgba(24,51,76,0.07)', line: { width: 0 }, layer: 'below' }];
  }

  function seriesTraces(s, ax, xa, ya, legend) {
    const S = D.series[ax][s], si = SRC.indexOf(s);
    const cell = agg(ax, r => r[0] === si, r => r[2]);
    const rows = S.years.map((y, k) => ({ y, raw: S.raw[k], cm: S.cm[k], n: S.n[k] })).filter(r => r.n >= 300);
    const band = rows.map(r => 1.96 * cell.get(r.y).se);
    const x = rows.map(r => r.y);
    return [
      { type: 'scatter', x, y: rows.map((r, k) => r.raw - band[k]), mode: 'lines', line: { width: 0 }, hoverinfo: 'skip', showlegend: false, xaxis: xa, yaxis: ya },
      { type: 'scatter', x, y: rows.map((r, k) => r.raw + band[k]), mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: 'rgba(24,51,76,0.10)', hoverinfo: 'skip', showlegend: false, xaxis: xa, yaxis: ya },
      { type: 'scatter', x, y: rows.map(r => r.raw), mode: 'lines+markers', name: 'Raw mean (95 % CI)', line: { color: C.navy, width: 2 }, marker: { size: 4 }, showlegend: legend, xaxis: xa, yaxis: ya,
        customdata: rows.map(r => [r.n, r.cm]), hovertemplate: `<b>${SRC_SHORT[s]} · %{x}</b><br>raw %{y:+.3f} z<br>topic mix constant %{customdata[1]:+.3f} z<br>%{customdata[0]:,} speeches<extra></extra>` },
      { type: 'scatter', x, y: rows.map(r => r.cm), mode: 'lines', name: 'Topic mix held constant', line: { color: C.topic, width: 2, dash: 'dash' }, showlegend: legend, xaxis: xa, yaxis: ya, hoverinfo: 'skip' },
    ];
  }

  function dynTS() {
    const ax = dyn.ax;
    if (dyn.topic === 'all' && dyn.src !== 'all') {
      const [tr, cm] = trendOf(ax, dyn.src);
      draw('chDyn', seriesTraces(dyn.src, ax, 'x', 'y', true), { showlegend: true, margin: { l: 60, r: 14, t: 30, b: 34 }, yaxis: { title: { text: `mean ${ax} (z)` } }, shapes: periodShape() });
      if (!tr || !cm) { html('dynTitle', `${AXU[ax]} over time · ${esc(SRC_LABEL[dyn.src])}`); html('dynTake', ''); return; }
      const sig = Math.abs(tr.slope_decade) > 1.96 * tr.se_decade;
      const reading = !sig ? 'no clear trend' : Math.sign(cm.slope_decade) !== Math.sign(tr.slope_decade) ? 'the agenda hides an opposite trend'
        : Math.abs(cm.slope_decade) >= 0.5 * Math.abs(tr.slope_decade) ? 'and most of it survives a constant agenda' : 'mostly through agenda change';
      html('dynTitle', `${esc(SRC_LABEL[dyn.src])}: ${ax} ${sg(tr.slope_decade)} SD per decade, ${reading}`);
      html('dynTake', `With the topic mix held constant: ${sg(cm.slope_decade)} SD per decade (raw trend 95 % CI ${sg(tr.slope_decade - 1.96 * tr.se_decade)} to ${sg(tr.slope_decade + 1.96 * tr.se_decade)}).`);
      return;
    }
    if (dyn.topic === 'all') {
      const traces = [], ann = [], L = { grid: { rows: 1, columns: 4, pattern: 'independent', xgap: 0.06 } };
      SRC.forEach((s, k) => {
        const xa = k ? 'x' + (k + 1) : 'x', ya = k ? 'y' + (k + 1) : 'y';
        traces.push(...seriesTraces(s, ax, xa, ya, k === 0));
        L[k ? 'xaxis' + (k + 1) : 'xaxis'] = { tickfont: { size: 10.5 }, nticks: 4 };
        L[k ? 'yaxis' + (k + 1) : 'yaxis'] = { matches: k ? 'y' : undefined, showticklabels: k === 0, title: { text: k ? '' : `mean ${ax} (z)` } };
        ann.push({ text: `<b>${SRC_SHORT[s]}</b>`, xref: xa + ' domain', yref: 'paper', x: 0, y: 1.0, xanchor: 'left', yanchor: 'bottom', showarrow: false, font: { size: 12, color: C.ink } });
      });
      const sh = dyn.period === 'all' ? [] : SRC.map((s, k) => periodShape(k ? 'x' + (k + 1) : 'x')[0]);
      draw('chDyn', traces, Object.assign(L, { showlegend: true, legend: { orientation: 'h', y: 1.2, x: 1, xanchor: 'right', font: { size: 11.5 } }, annotations: ann, margin: { l: 56, r: 10, t: 40, b: 30 }, shapes: sh }));
      const up = SRC.filter(s => { const [tr] = trendOf(ax, s); return tr && tr.slope_decade > 1.96 * tr.se_decade; }).map(s => SRC_SHORT[s]);
      html('dynTitle', `${AXU[ax]} over time in the four parliaments${up.length ? `: rising in ${up.join(' and ')}` : ''}`);
      html('dynTake', 'Trend per decade, raw → topic mix constant (SD): ' + SRC.map(s => { const [tr, cm] = trendOf(ax, s); return tr && cm ? `${SRC_SHORT[s]} ${sg(tr.slope_decade)} → ${sg(cm.slope_decade)}` : ''; }).filter(Boolean).join(' · ') + '.');
      return;
    }
    const top = +dyn.topic, srcs = dyn.src === 'all' ? SRC : [dyn.src], traces = [];
    srcs.forEach(s => {
      const si = SRC.indexOf(s), m = agg(ax, r => r[0] === si && r[1] === top, r => r[2]);
      const ys = [...m.keys()].sort((a, b) => a - b).filter(y => m.get(y).n >= 30);
      if (!ys.length) return;
      if (srcs.length === 1) {
        traces.push({ type: 'scatter', x: ys, y: ys.map(y => m.get(y).m - 1.96 * m.get(y).se), mode: 'lines', line: { width: 0 }, hoverinfo: 'skip' });
        traces.push({ type: 'scatter', x: ys, y: ys.map(y => m.get(y).m + 1.96 * m.get(y).se), mode: 'lines', line: { width: 0 }, fill: 'tonexty', fillcolor: 'rgba(24,51,76,0.10)', hoverinfo: 'skip' });
      }
      traces.push({ type: 'scatter', mode: 'lines+markers', name: SRC_SHORT[s], x: ys, y: ys.map(y => m.get(y).m), customdata: ys.map(y => m.get(y).n),
        line: { color: srcs.length > 1 ? SRC_COLOR[s] : C.navy, width: 2 }, marker: { size: 5, symbol: SRC_SYM[s] }, hovertemplate: `<b>${SRC_SHORT[s]} · %{x}</b><br>mean %{y:+.3f} z<br>%{customdata:,} speeches<extra></extra>` });
    });
    html('dynTitle', `${AXU[dyn.ax]} of “${esc(TNAME[top])}” over time`);
    if (!traces.length) { empty('chDyn', 'Fewer than 30 speeches per year on this topic here.'); html('dynTake', ''); return; }
    draw('chDyn', traces, { showlegend: srcs.length > 1, margin: { l: 60, r: 14, t: 30, b: 34 }, yaxis: { title: { text: `mean ${ax} (z)` } }, shapes: periodShape() });
    html('dynTake', 'Relative to each parliament\'s average (0). Years with fewer than 30 speeches on the topic are hidden.');
  }

  function dynTopicSource() {
    const ax = dyn.ax, m = agg(ax, filt({ period: dyn.period }), r => r[0] + '|' + r[1]);
    const z = [], txt = [], cd = [];
    TORDER.forEach(i => {
      const zr = [], tr = [], cr = [];
      SRC.forEach((s, j) => {
        const c = m.get(j + '|' + i);
        if (!c || c.n < 50) { zr.push(null); tr.push(''); cr.push(c ? c.n : 0); return; }
        zr.push(c.m); tr.push(f(c.m) + (c.n < 200 ? ' ◦' : '')); cr.push(c.n);
      });
      z.push(zr); txt.push(tr); cd.push(cr);
    });
    const vmax = Math.min(1.5, Math.max(0.3, ...z.flat().filter(ok).map(Math.abs)));
    const shapes = [];
    if (dyn.src !== 'all') { const c = SRC.indexOf(dyn.src); shapes.push({ type: 'rect', xref: 'x', yref: 'paper', x0: c - 0.5, x1: c + 0.5, y0: 0, y1: 1, line: { color: C.navy, width: 2 } }); }
    if (dyn.topic !== 'all') { const r = TORDER.indexOf(+dyn.topic); shapes.push({ type: 'rect', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: r - 0.5, y1: r + 0.5, line: { color: C.navy, width: 2 } }); }
    draw('chDyn', [{ type: 'heatmap', x: SRC.map(s => SRC_SHORT[s]), y: TORDER.map(i => TNAME[i]), z, text: txt, customdata: cd, texttemplate: '%{text}', textfont: { size: 11 },
      colorscale: DIV, zmid: 0, zmin: -vmax, zmax: vmax, xgap: 2, ygap: 2, hoverongaps: false, colorbar: cbar('z'),
      hovertemplate: `<b>%{y}</b><br>%{x}<br>mean ${ax} %{z:+.3f} z<br>%{customdata:,} speeches<extra></extra>` }],
    { margin: { l: 10, r: 10, t: 8, b: 30 }, yaxis: { autorange: 'reversed', showgrid: false, ticks: '' }, xaxis: { showgrid: false, ticks: '' }, plot_bgcolor: '#F1F5F9', shapes });
    const p = E[ax].topic_profile_corr, rho = (a, b) => p && p[a] && p[a][b];
    const cross = [rho('assemblee', 'uk_commons'), rho('assemblee', 'us_congress'), rho('senat', 'uk_commons'), rho('senat', 'us_congress')].filter(ok);
    html('dynTitle', p ? `Same topic ranking within a language (ρ ${f(rho('assemblee', 'senat'))} French, ${f(rho('uk_commons', 'us_congress'))} English), weaker across (${f(Math.min(...cross))}–${f(Math.max(...cross))})` : 'Topic × parliament');
    const prof = (D.profile[ax] || []).slice().sort((a, b) => b.z - a.z);
    html('dynTake', (prof.length ? `Highest ${ax}: ${esc(TNAME[prof[0].id])} (${sg(prof[0].z)}); lowest: ${esc(TNAME[prof[prof.length - 1].id])} (${sg(prof[prof.length - 1].z)}). ` : '') + 'Blank: under 50 speeches; ◦: 50–199.');
  }

  function dynTopicTime() {
    const ax = dyn.ax, m = agg(ax, filt({ src: dyn.src }), r => r[1] + '|' + r[2]);
    const years = [...new Set(D.cells.filter(filt({ src: dyn.src })).map(r => r[2]))].sort((a, b) => a - b);
    const z = TORDER.map(i => years.map(y => { const c = m.get(i + '|' + y); return c && c.n >= 30 ? c.m : null; }));
    const cd = TORDER.map(i => years.map(y => { const c = m.get(i + '|' + y); return c ? c.n : 0; }));
    const vmax = Math.min(1.5, Math.max(0.3, ...z.flat().filter(ok).map(Math.abs)));
    const shapes = periodShape();
    if (dyn.topic !== 'all') { const r = TORDER.indexOf(+dyn.topic); shapes.push({ type: 'rect', xref: 'paper', yref: 'y', x0: 0, x1: 1, y0: r - 0.5, y1: r + 0.5, line: { color: C.navy, width: 2 } }); }
    draw('chDyn', [{ type: 'heatmap', x: years, y: TORDER.map(i => TNAME[i]), z, customdata: cd, colorscale: DIV, zmid: 0, zmin: -vmax, zmax: vmax, xgap: 1, ygap: 2, hoverongaps: false, colorbar: cbar('z'),
      hovertemplate: `<b>%{y}</b> · %{x}<br>mean ${ax} %{z:+.3f} z<br>%{customdata:,} speeches<extra></extra>` }],
    { margin: { l: 10, r: 10, t: 8, b: 30 }, yaxis: { autorange: 'reversed', showgrid: false, ticks: '' }, xaxis: { showgrid: false, ticks: '', dtick: 2 }, plot_bgcolor: '#F1F5F9', shapes });
    const y0 = years[0], y1 = years[years.length - 1] === 2026 ? years[years.length - 2] : years[years.length - 1];
    const span = (i, a, b) => { let n = 0, s = 0; for (let y = a; y <= b; y++) { const c = m.get(i + '|' + y); if (c) { n += c.n; s += c.s; } } return n >= 100 ? s / n : null; };
    const ch = TORDER.filter(i => i !== SHORT).map(i => [i, span(i, y0, y0 + 3), span(i, y1 - 3, y1)]).filter(x => ok(x[1]) && ok(x[2])).map(x => [x[0], x[2] - x[1]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    const scope = dyn.src === 'all' ? 'All parliaments' : SRC_LABEL[dyn.src];
    if (!ch.length) { html('dynTitle', `${esc(scope)}: ${dyn.ax} by topic and year`); html('dynTake', ''); return; }
    const st = ch[ch.length - 1];
    html('dynTitle', `${esc(scope)}: the largest change is in “${esc(TNAME[ch[0][0]])}” (${sg(ch[0][1])} SD)`);
    html('dynTake', `${y0}–${y0 + 3} vs ${y1 - 3}–${y1}. Most stable: ${esc(TNAME[st[0]])} (${sg(st[1])}). Blank: under 30 speeches.`);
  }

  function dynVA() {
    const fv = agg('valence', filt({ period: dyn.period }), r => r[0] + '|' + r[1]);
    const fa = agg('arousal', filt({ period: dyn.period }), r => r[0] + '|' + r[1]);
    const srcs = dyn.src === 'all' ? SRC : [dyn.src], single = srcs.length === 1;
    let maxn = 1; for (const c of fv.values()) maxn = Math.max(maxn, c.n);
    const traces = srcs.map(s => {
      const j = SRC.indexOf(s), pts = TORDER.map(i => [i, fv.get(j + '|' + i), fa.get(j + '|' + i)]).filter(p => p[1] && p[1].n >= 50);
      const sel = p => dyn.topic !== 'all' && p[0] === +dyn.topic;
      return { type: 'scatter', mode: single ? 'markers+text' : 'markers', name: SRC_SHORT[s], x: pts.map(p => p[1].m), y: pts.map(p => p[2].m),
        text: single ? pts.map(p => TNAME[p[0]]) : undefined, textposition: 'top center', textfont: { size: 10.5, color: '#334155' }, cliponaxis: false,
        customdata: pts.map(p => [TNAME[p[0]], p[1].n]),
        marker: { size: pts.map(p => 7 + 22 * Math.sqrt(p[1].n / maxn)), color: single ? pts.map(p => sel(p) ? C.navy : C.topic) : SRC_COLOR[s], symbol: SRC_SYM[s],
          opacity: pts.map(p => dyn.topic === 'all' || sel(p) ? 0.9 : 0.3), line: { color: '#fff', width: 1.5 } },
        hovertemplate: `<b>%{customdata[0]}</b> · ${SRC_SHORT[s]}<br>valence %{x:+.2f} z · arousal %{y:+.2f} z<br>%{customdata[1]:,} speeches<extra></extra>` };
    });
    const xs = traces.flatMap(t => t.x), ys = traces.flatMap(t => t.y);
    if (!xs.length) { empty('chDyn', 'No topic has at least 50 speeches for this selection.'); html('dynTitle', 'Topics on valence and arousal'); html('dynTake', ''); return; }
    const rng = (a, l, r) => { const lo = Math.min(...a, 0), hi = Math.max(...a, 0), d = (hi - lo) || 1; return [lo - l * d, hi + r * d]; };
    draw('chDyn', traces, { showlegend: !single, legend: { orientation: 'h', y: 1.08, x: 0 }, margin: { l: 56, r: 30, t: 30, b: 44 },
      xaxis: { title: { text: 'valence (z) → more pleasant' }, zeroline: true, zerolinecolor: '#94A3B8', range: rng(xs, 0.22, 0.22) },
      yaxis: { title: { text: 'arousal (z) → more activated' }, zeroline: true, zerolinecolor: '#94A3B8', range: rng(ys, 0.1, 0.16) } });
    const pv = D.profile.valence, pa = D.profile.arousal, vOf = id => (pv.find(p => p.id === id) || {}).z;
    const warm = pa.filter(p => p.z > 0.1 && vOf(p.id) > 0.1 && p.id !== SHORT).map(p => TNAME[p.id]);
    html('dynTitle', warm.length ? `High arousal is not anger: ${esc(warm.map(low).join(', '))} ${warm.length > 1 ? 'are' : 'is'} activated and positive` : 'Topics on valence and arousal');
    html('dynTake', 'Each point averages at least 50 speeches; size shows how many.' + (single ? '' : ' Shapes identify parliaments.'));
  }

  function renderDyn() {
    fresh('chDyn');
    ({ ts: dynTS, tsh: dynTopicSource, tt: dynTopicTime, va: dynVA })[dyn.tab]();
  }

  function initDyn() {
    opts($('dynSrc'), [['all', 'All parliaments']].concat(SRC.map(s => [s, SRC_LABEL[s]])), dyn.src);
    opts($('dynTopic'), [['all', 'All topics']].concat(TORDER.map(i => [i, TNAME[i]])), dyn.topic);
    const have = new Set(D.cells.map(r => periodOf(r[2])));
    opts($('dynPeriod'), [['all', 'All years']].concat(PER.map((p, i) => [i, p]).filter(x => have.has(x[0]))), dyn.period);
    seg('dynAxis', v => { dyn.ax = v; renderDyn(); });
    tabs('dynTabs', t => { dyn.tab = t; renderDyn(); });
    $('dynSrc').addEventListener('change', e => { dyn.src = e.target.value; renderDyn(); });
    $('dynTopic').addEventListener('change', e => { dyn.topic = e.target.value; renderDyn(); });
    $('dynPeriod').addEventListener('change', e => { dyn.period = e.target.value; renderDyn(); });
    renderDyn();
  }

  // ================================================================== DECOMPOSITION
  const ss = { src: 'uk_commons', ax: 'arousal', win: 'full', p0: null, p1: null, tab: 'wf', r2tab: 'shap' };

  function ssRecord() {
    const e = D.shift_share[ss.ax][ss.src];
    if (ss.win !== 'custom') { const w = e.windows[ss.win]; return w ? Object.assign({ lab0: w.p0, lab1: w.p1 }, w) : null; }
    if (ss.p0 === null || ss.p1 === null || +ss.p0 >= +ss.p1) return { error: 'Choose a first period earlier than the second.' };
    const r = e.pairs[`${ss.p0}-${ss.p1}`];
    return r ? Object.assign({ lab0: PER[ss.p0], lab1: PER[ss.p1] }, r) : { error: 'Not enough speeches (at least 500 per period) for this pair.' };
  }

  function renderSS() {
    fresh('chSS');
    const r = ssRecord();
    if (!r || r.error) { empty('chSS', r ? r.error : 'Not available.'); html('ssTitle', ''); html('ssTake', ''); return; }
    const I = r.initial, F = I + r.composition + r.within, tot = r.total, c = r.composition, w = r.within;
    const bt = r.by_topic, ids = Object.keys(bt).map(Number);
    const src = SRC_SHORT[ss.src], hasCI = !!r.ci_total;
    const nullTot = hasCI ? (r.ci_total[0] <= 0 && r.ci_total[1] >= 0) : Math.abs(tot) < 0.02;
    const sameSign = Math.sign(c) === Math.sign(tot) && Math.sign(w) === Math.sign(tot);
    if (ss.tab === 'wf') {
      const ci = k2 => r['ci_' + k2] ? `<br>95 % CI ${sg(r['ci_' + k2][0], 3)} to ${sg(r['ci_' + k2][1], 3)}` : '';
      const val = [I, c, w, F], base = [0, I, I + c, 0];
      const lines = [[0, I], [1, I + c], [2, F]].map(([k2, y]) => ({ type: 'line', xref: 'x', yref: 'y', x0: k2 + 0.36, x1: k2 + 0.64, y0: y, y1: y, line: { color: '#94A3B8', width: 1, dash: 'dot' } }));
      draw('chSS', [{ type: 'bar', x: [`${r.lab0}`, 'Agenda<br>change', 'Same topics,<br>new tone', `${r.lab1}`], y: val, base, marker: { color: [C.base, C.topic, C.time, C.navy] }, width: 0.6,
        text: val.map((v, k2) => k2 === 0 || k2 === 3 ? f(v, 2) : sg(v, 2)), textposition: 'outside', cliponaxis: false, hoverinfo: 'text',
        hovertext: [`Mean ${ss.ax} ${r.lab0}: ${sg(I, 3)} z`, `Agenda composition effect ${sg(c, 3)} z${ci('composition')}`, `Within-topic effect ${sg(w, 3)} z${ci('within')}`, `Mean ${ss.ax} ${r.lab1}: ${sg(F, 3)} z<br>total ${sg(tot, 3)}${ci('total')}`] }],
      { margin: { l: 60, r: 14, t: 18, b: 50 }, yaxis: { title: { text: `mean ${ss.ax} (z)` }, zeroline: true, zerolinecolor: '#94A3B8' }, shapes: lines, bargap: 0.3 });
      html('ssTitle', nullTot ? `${src}, ${ss.ax}: no clear overall change` + (Math.sign(c) !== Math.sign(w) && Math.abs(c) > 0.02 && Math.abs(w) > 0.02 ? ', two effects cancel out' : '')
        : sameSign ? `${src}, ${ss.ax}: ${sg(tot)} SD, ${pc(w / tot)} of it on the same topics` : `${src}, ${ss.ax}: agenda and tone pull in opposite directions`);
      const iw = ss.win === 'full' ? instWithin(ss.ax, ss.src) : [];
      html('ssTake', `Agenda change ${sg(c)}, same topics with a new tone ${sg(w)}` + (r.ci_within ? ` (95 % CI ${sg(r.ci_within[0])} to ${sg(r.ci_within[1])})` : '') +
        (iw.length > 1 ? `; same direction for ${iw.filter(v => Math.sign(v) === Math.sign(w)).length} of ${iw.length} emotion models` : '') + '. The bars add up to the measured change.');
    } else {
      ids.sort((a, b) => (Math.abs(bt[b][0]) + Math.abs(bt[b][1])) - (Math.abs(bt[a][0]) + Math.abs(bt[a][1])));
      const cd = ids.map(i => [100 * bt[i][2], 100 * bt[i][3], bt[i][4], bt[i][5]]);
      const ht = name => `<b>%{y}</b><br>${name}: %{x:+.3f} z<br>share %{customdata[0]:.1f} % → %{customdata[1]:.1f} %<br>topic mean %{customdata[2]:+.2f} → %{customdata[3]:+.2f} z<extra></extra>`;
      draw('chSS', [
        { type: 'bar', orientation: 'h', name: 'Agenda change', y: ids.map(i => TNAME[i]), x: ids.map(i => bt[i][0]), marker: { color: C.topic }, customdata: cd, hovertemplate: ht('agenda change') },
        { type: 'bar', orientation: 'h', name: 'Same topics, new tone', y: ids.map(i => TNAME[i]), x: ids.map(i => bt[i][1]), marker: { color: C.time }, customdata: cd, hovertemplate: ht('new tone') },
      ], { barmode: 'group', showlegend: true, legend: { orientation: 'h', y: 1.0, yanchor: 'bottom', x: 0 }, margin: { l: 10, r: 14, t: 40, b: 40 }, bargap: 0.25, bargroupgap: 0.05,
        yaxis: { autorange: 'reversed', showgrid: false, ticks: '', tickfont: { size: 11 } }, xaxis: { title: { text: 'contribution (z)' }, zeroline: true, zerolinecolor: '#64748B' } });
      const tw = ids.slice().sort((a, b) => Math.abs(bt[b][1]) - Math.abs(bt[a][1]))[0], tc = ids.slice().sort((a, b) => Math.abs(bt[b][0]) - Math.abs(bt[a][0]))[0];
      html('ssTitle', `${src}: the new tone comes mostly from “${esc(TNAME[tw])}”`);
      html('ssTake', `Largest agenda contribution: ${esc(TNAME[tc])} (${sg(bt[tc][0], 3)}). Hover a bar for the topic's share and mean in each period.`);
    }
  }

  function renderR2() {
    fresh('chR2');
    const ax = ss.ax, R = E[ax];
    if (ss.r2tab === 'shap') {
      const s = R.shapley_r2 || {};
      const main = ok(R.r2_main_oof) ? R.r2_main_oof : R.r2_main_holdout, full = ok(R.r2_main_oof) ? R.r2_full_oof : R.r2_full_holdout;
      const items = [['Global topic', s['global topic'], C.topic], ['Local topic', s['local topic'], C.topic2], ['Parliament', s.parliament, C.source], ['Year', s.time, C.time],
        ['Format', s.format, C.fmt], ['Interactions', ok(full) && ok(main) ? full - main : null, C.inter]].filter(x => ok(x[1]));
      draw('chR2', [{ type: 'bar', orientation: 'h', y: items.map(x => x[0]), x: items.map(x => 100 * x[1]), marker: { color: items.map(x => x[2]) },
        text: items.map(x => sg(100 * x[1], 1)), textposition: 'outside', cliponaxis: false, hovertemplate: '<b>%{y}</b><br>%{x:+.2f} points of out-of-sample R²<extra></extra>' }],
      { margin: { l: 10, r: 40, t: 8, b: 40 }, yaxis: { autorange: 'reversed', showgrid: false, ticks: '' }, xaxis: { title: { text: 'variance explained (R² points, %)' }, zeroline: true, zerolinecolor: '#64748B', rangemode: 'tozero' }, bargap: 0.3 });
      const topic = (s['global topic'] || 0) + (s['local topic'] || 0);
      html('r2Title', `Topics explain ${pc(topic)} of ${ax}; parliament and year ${pc((s.parliament || 0) + (s.time || 0), 1)}`);
      html('r2Take', (ok(full) && full >= 0 ? `<div class="bar2" title="explained vs not explained"><i style="width:${100 * full}%"></i></div>` : '') +
        `All context together: <b>${pc(full)}</b> explained out of sample, ${pc(ok(full) ? 1 - full : NaN)} not explained by context.`);
    } else {
      const traces = SRC.map(s => {
        const S = D.series[ax][s], rows = S.ced_years.map((y, i) => [y, S.ced_sd[i], S.ced_n[i]]).filter(r => r[2] >= 300);
        return { type: 'scatter', mode: 'lines+markers', name: SRC_SHORT[s], x: rows.map(r => r[0]), y: rows.map(r => r[1]), customdata: rows.map(r => r[2]),
          line: { color: SRC_COLOR[s], width: 2 }, marker: { size: 5, symbol: SRC_SYM[s] }, hovertemplate: `<b>${SRC_SHORT[s]} · %{x}</b><br>SD of CED %{y:.4f}<br>%{customdata:,} speeches<extra></extra>` };
      });
      draw('chR2', traces, { showlegend: true, legend: { orientation: 'h', y: 1.12, x: 0 }, margin: { l: 60, r: 14, t: 30, b: 34 }, yaxis: { title: { text: 'SD of CED' }, rangemode: 'tozero' } });
      const tr = E[ax].ced_sd_trend || [], sig = t => Math.abs(t.slope_decade) > 1.96 * t.se_decade;
      const upS = tr.filter(t => sig(t) && t.slope_decade > 0).map(t => SRC_SHORT[t.source]), dnS = tr.filter(t => sig(t) && t.slope_decade < 0).map(t => SRC_SHORT[t.source]);
      html('r2Title', upS.length ? `Speeches grow more heterogeneous beyond their context in ${upS.join(', ')}` : 'No rise in heterogeneity once context is accounted for');
      html('r2Take', (dnS.length ? `Slight decline in ${dnS.join(', ')}. ` : '') + 'Spread of the speech-level deviation (CED) per year.');
    }
  }

  function initSS() {
    opts($('ssSrc'), SRC.map(s => [s, SRC_LABEL[s]]), ss.src);
    const fillWin = () => {
      const e = D.shift_share[ss.ax][ss.src], items = [];
      if (e.windows.full) items.push(['full', `${e.windows.full.p0} → ${e.windows.full.p1} (first vs last years)`]);
      if (e.windows.common) items.push(['common', `${e.windows.common.p0} → ${e.windows.common.p1} (common window)`]);
      items.push(['custom', 'Custom periods']);
      opts($('ssWin'), items, items.some(x => x[0] === ss.win) ? ss.win : items[0][0]); ss.win = $('ssWin').value;
      const per = e.periods.map(i => [i, PER[i]]);
      opts($('ssP0'), per); opts($('ssP1'), per);
      ss.p0 = per.some(p => String(p[0]) === String(ss.p0)) ? ss.p0 : (per.length ? per[0][0] : null);
      ss.p1 = per.some(p => String(p[0]) === String(ss.p1)) ? ss.p1 : (per.length ? per[per.length - 1][0] : null);
      if (ss.p0 !== null) $('ssP0').value = ss.p0;
      if (ss.p1 !== null) $('ssP1').value = ss.p1;
      $('ssCustom').classList.toggle('hidden', ss.win !== 'custom');
    };
    fillWin();
    $('ssSrc').addEventListener('change', e => { ss.src = e.target.value; fillWin(); renderSS(); });
    seg('ssAxis', v => { ss.ax = v; fillWin(); renderSS(); renderR2(); });
    $('ssWin').addEventListener('change', e => { ss.win = e.target.value; $('ssCustom').classList.toggle('hidden', ss.win !== 'custom'); renderSS(); });
    $('ssP0').addEventListener('change', e => { ss.p0 = e.target.value; renderSS(); });
    $('ssP1').addEventListener('change', e => { ss.p1 = e.target.value; renderSS(); });
    tabs('ssTabs', t => { ss.tab = t; renderSS(); });
    tabs('r2Tabs', t => { ss.r2tab = t; renderR2(); });
    renderSS(); renderR2();
  }

  // ================================================================== SPEECH EXPLORER
  const SP = D.speeches;
  const sp = { ax: 'arousal', src: 'all', topic: 'all', cat: 'all', sort: 'zced_desc', q: '', id: null, tab: 'wf' };
  const CATS = [['all', 'All examples'], ['hiraw_typical', 'High raw score, typical context'], ['midraw_unusual', 'Ordinary raw score, unusual context'],
    ['below_context', 'Below its expectation'], ['typical', 'Emotionally typical']];
  const COMP_LABEL = ['Global topic', 'Local topic', 'Parliament', 'Year', 'Format', 'Interactions'];
  const COMP_DESC = ['average effect of its global topic', 'extra effect of its parliament-specific topic', 'average level of its parliament',
    'average level of its year', 'length band, formula flag and language', 'topic × parliament, parliament × year, topic × period'];
  const COMP_COL = [C.topic, C.topic2, C.source, C.time, C.fmt, C.inter];
  const k = () => sp.ax[0];
  const hasTag = (s, cat) => cat === 'all' || (cat === 'typical' ? s.tags.includes('typical') : s.tags.includes(`${k()}_${cat}`));
  const localName = s => (D.topics.local[SRC[s.s]][s.l] || {}).name || '—';

  function spList() {
    const q = sp.q.trim().toLowerCase();
    const L = SP.filter(s => (sp.src === 'all' || SRC[s.s] === sp.src) && (sp.topic === 'all' || s.g === +sp.topic) && hasTag(s, sp.cat) && (!q || (s.text || '').toLowerCase().includes(q)));
    const key = { zced_desc: s => -s[k()].zced, zced_asc: s => s[k()].zced, abs: s => -Math.abs(s[k()].zced), raw_desc: s => -s[k()].pct, raw_asc: s => s[k()].pct }[sp.sort];
    return L.sort((a, b) => key(a) - key(b));
  }
  function badge(z) {
    const st = Math.abs(z) < 0.5 ? 'background:#F1F5F9;color:#475569' : z > 0 ? 'background:#FBE9E7;color:#9e2726' : 'background:#E3EEFB;color:#104281';
    return `<span class="badge" style="${st}" title="Contextual deviation (σ)">${sg(z, 1)}σ</span>`;
  }
  function renderList() {
    const L = spList();
    $('spCount').textContent = `${L.length} of ${SP.length} speeches`;
    $('spList').innerHTML = L.length ? L.map(s => `<button class="item" data-id="${s.id}" aria-current="${s.id === sp.id}">
      <div class="m"><span>${esc(SRC_SHORT[SRC[s.s]])} · ${s.year} · ${esc(TNAME[s.g])}</span>${badge(s[k()].zced)}</div>
      <div class="t">${esc(s.text || `Speech #${s.id} (${s.nw} words)`)}</div></button>`).join('') : '<div class="empty" style="margin:12px">No speech matches these filters.</div>';
    if (L.length && !L.some(s => s.id === sp.id)) selectSpeech(L[0].id, false);
  }
  function selectSpeech(id, scroll) {
    sp.id = id;
    document.querySelectorAll('#spList .item').forEach(b => b.setAttribute('aria-current', String(+b.dataset.id === id)));
    if (scroll) { const el = document.querySelector(`#spList .item[data-id="${id}"]`); if (el) el.scrollIntoView({ block: 'nearest' }); }
    renderSpeech();
  }

  function speechReading(s) {
    const e = s[k()], p = e.pct, z = e.zced;
    const lvl = p >= 0.95 ? 'Very high' : p >= 0.75 ? 'High' : p > 0.25 ? 'Ordinary' : p > 0.05 ? 'Low' : 'Very low';
    const dev = Math.abs(z) < 0.5 ? 'as expected for its context' : Math.abs(z) < 2 ? `somewhat ${z > 0 ? 'above' : 'below'} its context` : `unusually ${z > 0 ? 'high' : 'low'} for its context`;
    return `<b>${lvl} raw ${sp.ax}, ${dev}</b> (${sg(z, 1)} σ).` +
      (p >= 0.9 && Math.abs(z) < 0.5 ? ' A raw ranking would flag it; context says it is normal.' : p > 0.25 && p < 0.75 && z >= 2 ? ' A raw ranking would miss it.' : '');
  }

  function renderSpeech() {
    const s = SP.find(x => x.id === sp.id);
    if (!s) { html('spDetail', '<div class="empty">Select a speech.</div>'); return; }
    const e = s[k()], ax = sp.ax, src = SRC[s.s];
    html('spDetail', `<div class="fade">
      <div class="speech-meta"><b>Speech #${s.id}</b><span>${esc(SRC_LABEL[src])} · ${s.year}</span><span>${esc(TNAME[s.g])}</span><span class="muted">local: ${esc(localName(s))}</span></div>
      <div class="speech-text">${s.text ? esc(s.text) : '<span class="muted">Excerpt not published in this build.</span>'}</div>
      <div class="metrics">
        <div class="metric"><div class="l">Predicted ${ax}</div><div class="v">${f(e.y, 3)}</div><div class="d">${ord(e.pct)} percentile in its parliament</div></div>
        <div class="metric"><div class="l">Expected from context</div><div class="v">${f(e.exp, 3)}</div><div class="d">topic, parliament, year, format</div></div>
        <div class="metric ced"><div class="l">Deviation (CED)</div><div class="v">${sg(e.ced, 3)}</div><div class="d">${sg(e.zced, 1)} σ vs comparable speeches</div></div>
      </div>
      <p class="reading">${speechReading(s)}</p>
      <p class="def">CED = predicted − expected score. It describes the text against its context, not the speaker.</p></div>`);
    renderSpeechChart();
  }

  function renderSpeechChart() {
    const s = SP.find(x => x.id === sp.id); if (!s) return;
    const e = s[k()], ax = sp.ax, src = SRC[s.s];
    fresh('chSp');
    if (sp.tab === 'wf') {
      const parts = [e.c[0], e.c[1], e.c[2], e.c[3], e.c[4], e.c[5] + e.c[6] + e.c[7]];
      const ctx = parts.reduce((a, b) => a + b, 0), fin = ctx + e.ced;   // built from the bars: adds up exactly
      const base = [], val = [], hov = []; let run = 0;
      parts.forEach((v, i) => { base.push(run); val.push(v); run += v; hov.push(`<b>${COMP_LABEL[i]}</b>: ${sg(v, 4)}<br>${COMP_DESC[i]}`); });
      base.push(0, ctx, 0); val.push(ctx, e.ced, fin);
      hov.push(`<b>Expected from context</b>: ${f(e.exp, 4)}`, `<b>Deviation (CED)</b>: ${sg(e.ced, 4)}`, `<b>Predicted ${ax}</b>: ${f(e.y, 4)}`);
      const lo = Math.min(0, ...base.map((b, i) => Math.min(b, b + val[i]))), hi = Math.max(0, ...base.map((b, i) => Math.max(b, b + val[i]))), pad = (hi - lo) * 0.18 || 0.01;
      draw('chSp', [{ type: 'bar', x: COMP_LABEL.concat(['Expected', 'Deviation', 'Predicted']), y: val, base, width: 0.66, marker: { color: COMP_COL.concat([C.expct, C.resid, C.navy]) },
        text: val.map(v => sg(v, 3)), textposition: 'outside', cliponaxis: false, textfont: { size: 11 }, hovertext: hov, hoverinfo: 'text' }],
      { margin: { l: 64, r: 10, t: 22, b: 40 }, yaxis: { title: { text: `vs global baseline (${f(e.base, 3)})` }, zeroline: true, zerolinecolor: '#64748B', range: [lo - pad, hi + pad] }, xaxis: { tickfont: { size: 11 } } });
      const main = COMP_LABEL.map((l, i) => [l, parts[i]]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))[0];
      html('spTitle', `Context predicts ${sg(ctx, 3)} (mostly its ${low(main[0])}); the speech adds ${sg(e.ced, 3)}`);
    } else {
      const dist = D.dist[ax], h = dist.h[`${s.s}|${s.g}`];
      if (!h) { empty('chSp', 'No comparison available.'); return; }
      const ed = dist.edges, ctr = ed.slice(0, -1).map((x, i) => (x + ed[i + 1]) / 2), nTot = h.reduce((a, b) => a + b, 0);
      let below = 0; h.forEach((c, i) => { if (ed[i + 1] <= e.y) below += c; else if (ed[i] < e.y) below += c * (e.y - ed[i]) / (ed[i + 1] - ed[i]); });
      const ymax = Math.max(...h);
      draw('chSp', [{ type: 'bar', x: ctr, y: h, marker: { color: '#CBD5E1' }, width: (ed[1] - ed[0]) * 0.92, hovertemplate: `${ax} %{x:.3f}<br>%{y:,} speeches<extra></extra>` }],
      { margin: { l: 56, r: 12, t: 26, b: 44 }, xaxis: { title: { text: `predicted ${ax}` } }, yaxis: { title: { text: 'speeches' }, rangemode: 'tozero' },
        shapes: [{ type: 'line', x0: e.y, x1: e.y, yref: 'paper', y0: 0, y1: 1, line: { color: C.navy, width: 2.5 } }, { type: 'line', x0: e.exp, x1: e.exp, yref: 'paper', y0: 0, y1: 1, line: { color: C.resid, width: 2, dash: 'dash' } }],
        annotations: [{ x: e.y, y: ymax, yref: 'y', text: 'this speech', showarrow: false, yanchor: 'bottom', xanchor: e.y > e.exp ? 'left' : 'right', font: { size: 11, color: C.navy } },
          { x: e.exp, y: ymax * 0.82, yref: 'y', text: 'expected', showarrow: false, yanchor: 'bottom', xanchor: e.y > e.exp ? 'right' : 'left', font: { size: 11, color: '#6B4FA8' } }] });
      html('spTitle', `${ord(below / nTot)} percentile among ${it(nTot)} ${SRC_SHORT[src]} speeches on “${esc(TNAME[s.g])}”`);
    }
  }

  function renderExamples() {
    const used = new Set();
    const pick = cat => { const L = SP.filter(s => hasTag(s, cat)).sort((a, b) => a.s - b.s); const x = L.find(s => !used.has(s.s)) || L[0]; if (x) used.add(x.s); return x; };
    const ex = [['hiraw_typical', 'High raw, typical context'], ['midraw_unusual', 'Ordinary raw, unusual context'], ['below_context', 'Below expectation'], ['typical', 'Typical']]
      .map(([c, l]) => [c, l, pick(c)]).filter(x => x[2]);
    html('examples', '<span class="lbl">Try:</span>' + ex.map(([c, l, s]) => `<button class="chip" data-id="${s.id}" data-cat="${c}">${esc(l)}</button>`).join(''));
  }

  function initExplorer() {
    const r = E.arousal.top5_ced_mid_raw;
    html('spStat', ok(r) ? `${pc(r)} of the speeches most unusual for their context look ordinary on raw scores.` : '');
    opts($('spSrc'), [['all', 'All parliaments']].concat(SRC.map(s => [s, SRC_SHORT[s]])), 'all');
    opts($('spTopic'), [['all', 'All topics']].concat(TORDER.filter(i => i !== SHORT).map(i => [i, TNAME[i]])), 'all');
    opts($('spCat'), CATS, 'all');
    opts($('spSort'), [['zced_desc', 'CED high → low'], ['zced_asc', 'CED low → high'], ['abs', '|CED| largest'], ['raw_desc', 'Raw score high → low'], ['raw_asc', 'Raw score low → high']], sp.sort);
    seg('spAxis', v => { sp.ax = v; renderExamples(); renderList(); renderSpeech(); });
    tabs('spTabs', t => { sp.tab = t; renderSpeechChart(); });
    $('spSrc').addEventListener('change', e => { sp.src = e.target.value; renderList(); });
    $('spTopic').addEventListener('change', e => { sp.topic = e.target.value; renderList(); });
    $('spCat').addEventListener('change', e => { sp.cat = e.target.value; renderList(); });
    $('spSort').addEventListener('change', e => { sp.sort = e.target.value; renderList(); });
    let tm; $('spSearch').addEventListener('input', e => { clearTimeout(tm); tm = setTimeout(() => { sp.q = e.target.value; renderList(); }, 150); });
    $('spList').addEventListener('click', e => { const b = e.target.closest('.item'); if (b) selectSpeech(+b.dataset.id, false); });
    $('examples').addEventListener('click', e => {
      const b = e.target.closest('.chip'); if (!b) return;
      sp.src = 'all'; sp.topic = 'all'; sp.q = ''; sp.cat = b.dataset.cat; $('spSrc').value = 'all'; $('spTopic').value = 'all'; $('spSearch').value = ''; $('spCat').value = sp.cat;
      sp.id = +b.dataset.id; renderList(); selectSpeech(+b.dataset.id, true);
    });
    renderExamples();
    const first = SP.find(s => hasTag(s, 'midraw_unusual')) || SP[0];
    sp.id = first ? first.id : null;
    renderList(); renderSpeech();
  }
  function openSpeech(id) {
    sp.ax = 'arousal'; setSeg('spAxis', 'arousal'); renderExamples();
    sp.src = 'all'; sp.topic = 'all'; sp.cat = 'all'; sp.q = ''; $('spSrc').value = 'all'; $('spTopic').value = 'all'; $('spCat').value = 'all'; $('spSearch').value = '';
    sp.id = id; renderList(); selectSpeech(id, true); $('explorer').scrollIntoView();
  }

  // ================================================================== RESEARCH
  function renderResearch() {
    const m = D.meta, lb = m.instrument.lb_ccc || [];
    $('pipeN').textContent = `${it(N)} speeches, ${SRC.length} parliaments, ${m.analyzed.y0}–${m.analyzed.y1}`;
    $('pipeModel').textContent = `our Task 1 model, not retrained${ok(lb[0]) ? ` · CCC ${f(lb[0])} / ${f(lb[1])}` : ''}`;
    renderRobust();
    const a = SP.filter(s => s.tags.includes('a_midraw_unusual') && s.text && SRC[s.s] === 'uk_commons').sort((x, y) => y.a.zced - x.a.zced)[0]
      || SP.filter(s => s.tags.includes('a_midraw_unusual') && s.text).sort((x, y) => y.a.zced - x.a.zced)[0];
    html('usecase', `<b>Use case.</b> A journalist checks whether “the Commons has never been so heated”. PRISM shows the rise is real and happens <a href="#decomposition">on the same topics</a>, then points to speeches that are unusual for their context` +
      (a ? `, such as <a href="#explorer" data-open="${a.id}">speech #${a.id}</a>, ordinary on raw scores` : '') + '. A sentiment tool would only show the raw curve.');
    $('usecase').addEventListener('click', e => { const l = e.target.closest('[data-open]'); if (!l) return; e.preventDefault(); openSpeech(+l.dataset.open); });
    const mats = D.materials || [];
    html('materials', mats.length ? mats.map(x => `<a href="${esc(x.href)}" ${/^https?:/.test(x.href) ? 'target="_blank" rel="noopener"' : ''}><b>${esc(x.label)}</b><span>${esc(x.desc)}</span></a>`).join('') : '<span class="muted">No public material linked in this build.</span>');
    $('footMeta').textContent = `Results exported ${m.generated} · instrument “${m.instrument.name}” · speech-level, no speaker data`;
  }

  function renderRobust() {
    const R = D.robustness || {}, names = Object.keys(INST);
    const ciOK = SRC.some(s => D.shift_share.arousal[s].windows.full && D.shift_share.arousal[s].windows.full.ci_total);
    const badges = [[ciOK, 'Bootstrap confidence intervals'], [ok(E.valence.r2_full_oof), 'Out-of-sample context model'], [!!E.arousal.topic_profile_corr, 'Replicated across chambers'],
      [!!(R.method_comparison && R.method_comparison.global), 'Topic method & stability'], [!!R.sensitivity, 'Window & sample sensitivity'],
      [names.length > 1, `${names.length} emotion models`], [false, 'Human annotation']];
    let h = '<div class="badges">' + badges.map(([y, l]) => `<span class="badge-r ${y ? 'y' : 'n'}">${y ? '✓' : '✗'} ${esc(l)}</span>`).join('') + '</div>';
    if (names.length > 1) {
      const ref = INST.final || INST[names[0]], ids = Object.keys(ref.arousal.topic_z);
      const ukAll = names.every(n => { const v = (INST[n].arousal.shift_share_full || {}).uk_commons; return v && v[2] > 0; });
      h += `<p class="small">Arousal under each frozen model${ukAll ? ': the within-topic rise in the UK Commons holds for every one' : ''}.</p><div style="overflow-x:auto"><table><thead><tr><th>Model</th><th class="n">LB CCC</th><th class="n">Topic ranking ρ</th><th class="n">UK, same topics</th><th class="n">US, same topics</th></tr></thead><tbody>` +
        names.map(n => {
          const o = INST[n], ssf = o.arousal.shift_share_full || {};
          const rho = rankCorr(ids.map(i => ref.arousal.topic_z[i]), ids.map(i => o.arousal.topic_z[i]));
          return `<tr><td>${esc(n)}${n === D.meta.instrument.name ? ' <span class="muted">(main)</span>' : ''}</td><td class="n">${o.lb_ccc && ok(o.lb_ccc[0]) ? f(o.lb_ccc[0]) + ' / ' + f(o.lb_ccc[1]) : 'n/a'}</td><td class="n">${f(rho)}</td>` +
            `<td class="n">${ssf.uk_commons ? sg(ssf.uk_commons[2]) : '–'}</td><td class="n">${ssf.us_congress ? sg(ssf.us_congress[2]) : '–'}</td></tr>`;
        }).join('') + '</tbody></table></div>';
    }
    html('robust', h);
  }

  // ================================================================== nav highlight
  function initNav() {
    const links = [...document.querySelectorAll('.nav li a')];
    if (!('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver(es => {
      es.forEach(e => { if (e.isIntersecting) links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + e.target.id)); });
    }, { rootMargin: '-45% 0px -50% 0px' });
    document.querySelectorAll('main section').forEach(s => io.observe(s));
  }

  // ================================================================== boot
  function safe(fn, name) { try { fn(); } catch (err) { console.error(name, err); } }
  renderOverview();
  if (window.Plotly) { safe(initTopics, 'topics'); safe(initDyn, 'dynamics'); safe(initSS, 'decomposition'); safe(initExplorer, 'explorer'); }
  safe(renderResearch, 'research');
  initNav();
})();
