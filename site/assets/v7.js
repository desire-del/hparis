/* PRISM — "Parliaments compared" card (international comparison).
   Reads only window.PRISM_DATA (series per parliament, standardised within each parliament,
   raw and constant-topic-mix). No model runs in the browser. */
(function () {
  'use strict';
  const D = window.PRISM_DATA;
  if (!D || !window.Plotly) return;
  const $ = id => document.getElementById(id);
  const SRC = D.meta.sources;
  const LABEL = { assemblee: 'Assemblée nationale (FR)', senat: 'Sénat (FR)', uk_commons: 'UK House of Commons', us_congress: 'US Congress' };
  const COLOR = { assemblee: '#184f95', senat: '#9085e9', uk_commons: '#eb6834', us_congress: '#1baf7a' };
  const ok = x => x !== null && x !== undefined && isFinite(x);
  const sg = (x, d = 2) => ok(x) ? (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(d) : '–';
  const state = { ax: 'arousal', kind: 'cm' };

  /** Count-weighted mean of a yearly series between two years (inclusive). */
  function wmean(s, key, a, b) {
    let w = 0, t = 0;
    s.years.forEach((y, i) => { if (y >= a && y <= b && ok(s[key][i])) { w += s.n[i]; t += s[key][i] * s.n[i]; } });
    return w ? t / w : null;
  }

  /** Centred 3-year moving average, count-weighted, to make the four trends readable. */
  function smooth(s, key) {
    return s.years.map((y, i) => {
      let w = 0, t = 0;
      for (let j = Math.max(0, i - 1); j <= Math.min(s.years.length - 1, i + 1); j++) {
        if (ok(s[key][j])) { w += s.n[j]; t += s[key][j] * s.n[j]; }
      }
      return w ? t / w : null;
    });
  }

  function chart() {
    const S = D.series[state.ax];
    $('intlTitle').textContent = state.ax === 'arousal'
      ? 'Arousal rises in three chambers out of four, the Sénat stays calm'
      : 'Valence moves less: UK Commons warmer, US Congress cooler since 2022';
    const traces = SRC.map(src => ({
      type: 'scatter', mode: 'lines', name: LABEL[src], x: S[src].years, y: smooth(S[src], state.kind),
      line: { color: COLOR[src], width: src === 'assemblee' ? 3.2 : 2.2, shape: 'spline' },
      hovertemplate: '%{x}: %{y:+.2f} SD<extra>' + LABEL[src] + '</extra>'
    }));
    const shapes = [2017, 2022].map(x => ({ type: 'line', x0: x, x1: x, yref: 'paper', y0: 0, y1: 1, line: { color: '#94A3B8', width: 1, dash: 'dot' } }));
    const ann = [{ x: 2022, yref: 'paper', y: 1.02, text: 'FR 16th legislature (2022)', showarrow: false, font: { size: 11, color: '#64748B' } }];
    Plotly.react($('chIntl'), traces, {
      margin: { l: 52, r: 12, t: 26, b: 40 }, font: { family: 'Inter, system-ui, sans-serif', size: 12, color: '#0F1E2E' },
      paper_bgcolor: 'rgba(0,0,0,0)', plot_bgcolor: 'rgba(0,0,0,0)', shapes, annotations: ann,
      xaxis: { gridcolor: '#EEF2F6', dtick: 4 },
      yaxis: { title: { text: (state.ax === 'arousal' ? 'Arousal' : 'Valence') + ' (z within parliament)' }, gridcolor: '#EEF2F6', zeroline: true, zerolinecolor: '#CBD5E1' },
      legend: { orientation: 'h', y: -0.16 }, hovermode: 'x unified'
    }, { displayModeBar: false, responsive: true });
  }

  function table() {
    const rows = SRC.map(src => {
      const s = D.series.arousal[src], v = D.series.valence[src];
      const y0 = s.years[0], y1 = s.years[s.years.length - 1];
      const dA = wmean(s, 'cm', y1 - 4, y1) - wmean(s, 'cm', y0, y0 + 4);
      const dV = wmean(v, 'cm', y1 - 4, y1) - wmean(v, 'cm', y0, y0 + 4);
      return `<tr><td><i style="background:${COLOR[src]}"></i>${LABEL[src]}</td><td class="num">${y0}–${y1}</td>` +
        `<td class="num"><b>${sg(dA)}</b></td><td class="num">${sg(dV)}</td></tr>`;
    }).join('');
    $('intlTable').innerHTML = '<thead><tr><th>Parliament</th><th>Years</th><th>Δ arousal</th><th>Δ valence</th></tr></thead><tbody>' + rows + '</tbody>';
    // Bicameral contrast, computed from the export (not typed by hand).
    const an = D.series.arousal.assemblee, se = D.series.arousal.senat;
    const dAn = wmean(an, 'cm', 2022, 2026) - wmean(an, 'cm', 2007, 2016);
    const dSe = wmean(se, 'cm', 2022, 2026) - wmean(se, 'cm', 2007, 2016);
    $('intlTake').innerHTML = `Same country, same language, opposite paths: at a constant topic mix, the <b>Assemblée nationale</b> moves <b>${sg(dAn)} SD</b> in arousal ` +
      `from 2007–2016 to 2022 onwards, while the <b>Sénat</b> moves <b>${sg(dSe)} SD</b>. The rise is an institutional story, not a language artefact.`;
  }

  function seg(id, key) {
    $(id).querySelectorAll('button').forEach(b => b.addEventListener('click', () => {
      state[key] = b.dataset.v;
      $(id).querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b)));
      chart();
    }));
  }

  if ($('chIntl')) { seg('intlAxis', 'ax'); seg('intlKind', 'kind'); chart(); table(); }
})();
