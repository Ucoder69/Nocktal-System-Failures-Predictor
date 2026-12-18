(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const state = { snap: null, servers: [], engine: null, zones: [], selectedId: null, addedId: null, token: '', endpoint: '',
                  retry: null, toastTimer: null, sig: {}, slots: new Map(), dots: new Map(), prev: new Map(), seenRows: new Set(), seenEvents: new Set(), firstChart: true, animateDetail: false, headline: '' };
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const tween = (el, to, { from = 0, dur = 900, fmt = (v) => String(Math.round(v)) } = {}) => {
    cancelAnimationFrame(el._raf);
    if (reduce || !Number.isFinite(from) || from === to) { el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const step = (t) => { const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3); el.textContent = fmt(from + (to - from) * e); if (k < 1) el._raf = requestAnimationFrame(step); };
    el._raf = requestAnimationFrame(step);
  };

  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const num = (v) => v != null && Number.isFinite(Number(v));
  const pct = (v, d = 1) => (num(v) ? `${(Number(v) * 100).toFixed(d)}%` : '—');
  const pct0 = (v) => (num(v) ? `${Math.round(Number(v) * 100)}%` : '—');
  const SIGNALS = { EXCEPTION_LOG_PATTERN: 'Exception log', CPU_LOAD_ANOMALY: 'CPU load', MEMORY_ANOMALY: 'Memory', DISK_ANOMALY: 'Disk',
                    POWER_ANOMALY: 'Power', TEMPERATURE_ANOMALY: 'Temperature', NETWORK_ANOMALY: 'Network' };
  const signalName = (k) => SIGNALS[k] || String(k || '').toLowerCase().replaceAll('_', ' ');
  const api = async (path, opts = {}) => {
    const res = await fetch(path, { headers: { 'Content-Type': 'application/json' }, ...opts });
    let body = {}; try { body = await res.json(); } catch { /* empty */ }
    if (!res.ok) throw new Error(body.detail || body.message || `Request failed (${res.status})`);
    return body;
  };
  const toast = (msg) => { const t = $('toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(state.toastTimer); state.toastTimer = setTimeout(() => t.classList.remove('show'), 2800); };
  const ago = (ts) => { if (!ts) return '—'; const s = Math.max(0, Date.now() / 1000 - ts); return s < 5 ? 'now' : s < 90 ? `${Math.round(s)} s ago` : s < 5400 ? `${Math.round(s / 60)} min ago` : new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }); };

  function buildZones(engine) {
    const t = engine.thresholds;
    const z = [{ key: 'ok', cls: 's-ok', name: 'Steady', lo: 0, hi: t.watch }, { key: 'watch', cls: 's-watch', name: 'Watch', lo: t.watch, hi: t.alert }];
    if (t.shutdown != null) { z.push({ key: 'alert', cls: 's-alert', name: 'Alert', lo: t.alert, hi: t.shutdown }); z.push({ key: 'crit', cls: 's-crit', name: 'Critical', lo: t.shutdown, hi: 1 }); }
    else z.push({ key: 'alert', cls: 's-alert', name: 'Alert', lo: t.alert, hi: 1 });
    return z;
  }
  const zoneIndex = (score) => { const Z = state.zones; for (let i = 0; i < Z.length; i++) if (score < Z[i].hi || i === Z.length - 1) return i; return 0; };
  const pos = (score) => { const Z = state.zones; if (!Z.length) return 0; const i = zoneIndex(score), z = Z[i]; return (i + clamp((score - z.lo) / (z.hi - z.lo))) / Z.length; };
  const ICON = { ok: 'i-ok', watch: 'i-watch', alert: 'i-alert', crit: 'i-critical', off: 'i-off' };

  function look(s) {
    const scored = num(s.score);
    const zone = scored ? state.zones[zoneIndex(s.score)] : null;
    if (!s.connected) return { key: 'off', cls: 's-off', label: s.status === 'AWAITING' ? 'Awaiting data' : 'Offline', icon: 'off', zone, awaiting: s.status === 'AWAITING' };
    if (!zone) return { key: 'off', cls: 's-off', label: 'Awaiting data', icon: 'off', zone: null, awaiting: true };
    return { key: zone.key, cls: zone.cls, label: zone.name, icon: zone.key, zone };
  }
  const badge = (l) => `<span class="badge ${l.cls}"><svg aria-hidden="true"><use href="#${ICON[l.icon]}"/></svg>${esc(l.label)}</span>`;

  function spark(values, w = 84, h = 26, cls = '') {
    const v = (values || []).map((x) => Number(x.score ?? x)).filter(Number.isFinite).slice(-28);
    if (v.length < 2) return `<svg class="spark" viewBox="0 0 ${w} ${h}" aria-hidden="true"></svg>`;
    const pts = v.map((s, i) => `${((i / (v.length - 1)) * (w - 6) + 3).toFixed(1)},${(h - 3 - pos(s) * (h - 6)).toFixed(1)}`);
    const last = pts[pts.length - 1].split(',');
    return `<svg class="spark ${cls}" viewBox="0 0 ${w} ${h}" aria-hidden="true"><polyline pathLength="1" points="${pts.join(' ')}" fill="none" stroke="var(--bc,var(--text2))" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/><circle cx="${last[0]}" cy="${last[1]}" r="3.2" fill="var(--bc,var(--text2))" stroke="var(--surface)" stroke-width="1.5"/></svg>`;
  }
  const miniScale = (score) => {
    const Z = state.zones;
    if (!num(score)) return '';
    return `<div class="mini-scale" style="--zones:${Z.length}">${Z.map((z) => `<i class="${z.cls}"></i>`).join('')}${num(score) ? `<b style="left:${(pos(score) * 100).toFixed(1)}%"></b>` : ''}</div>`;
  };

  const tip = $('tooltip');
  function showTip(html, x, y) {
    tip.innerHTML = html; tip.hidden = false;
    const r = tip.getBoundingClientRect();
    tip.style.left = `${Math.min(x + 14, innerWidth - r.width - 8)}px`;
    tip.style.top = `${Math.max(8, Math.min(y - r.height - 10, innerHeight - r.height - 8))}px`;
  }
  const hideTip = () => { tip.hidden = true; };

  function drawChart(el, series, { endLabels = true, animate = false } = {}) {
    series = series.filter((s) => s.values.length > 1);
    if (!series.length) { el.innerHTML = '<div class="chart-empty">Risk history appears here once a server has sent two or more readings.</div>'; return; }
    const W = Math.max(280, el.clientWidth), H = el.dataset.h ? Number(el.dataset.h) : 232;
    const L = 38, R = endLabels ? Math.min(104, W * 0.24) : 12, T = 10, B = 24, iw = W - L - R, ih = H - T - B;
    const N = Math.max(...series.map((s) => s.values.length));
    const X = (k) => L + (N <= 1 ? iw : (k / (N - 1)) * iw);
    const Y = (v) => T + (1 - pos(v)) * ih;
    const Z = state.zones;
    let g = '';
    Z.forEach((z, i) => {
      const y0 = T + (1 - (i + 1) / Z.length) * ih, hh = ih / Z.length;
      g += `<rect x="${L}" y="${y0}" width="${iw}" height="${hh}" fill="var(--zc)" opacity=".055" class="${z.cls}"/>`;
      g += `<text x="${L + 6}" y="${y0 + 13}">${esc(z.name)}</text>`;
    });
    g += `<line class="grid" x1="${L}" x2="${L + iw}" y1="${T + ih}" y2="${T + ih}"/><text x="${L - 8}" y="${T + ih + 4}" text-anchor="end">0%</text>`;
    Z.forEach((z, i) => {
      const yy = T + (1 - (i + 1) / Z.length) * ih;
      if (i < Z.length - 1) g += `<line class="ref" x1="${L}" x2="${L + iw}" y1="${yy}" y2="${yy}"/><text class="ref-label" x="${L - 8}" y="${yy + 4}" text-anchor="end">${(z.hi * 100).toFixed(z.hi < 0.1 ? 1 : 0)}%</text>`;
      else g += `<text x="${L - 8}" y="${yy + 4}" text-anchor="end">100%</text>`;
    });
    const ends = [];
    series.forEach((s) => {
      const off = N - s.values.length;
      const pts = s.values.map((v, i) => `${X(off + i).toFixed(1)},${Y(v).toFixed(1)}`);
      if (series.length === 1) g += `<polygon class="area" points="${X(off)},${T + ih} ${pts.join(' ')} ${X(off + s.values.length - 1)},${T + ih}" fill="${s.color}" opacity="0" style="fill-opacity:.12"/>`;
      g += `<polyline class="line" pathLength="1" points="${pts.join(' ')}" stroke="${s.color}"/>`;
      const lx = X(N - 1), ly = Y(s.values[s.values.length - 1]);
      g += `<circle class="end" cx="${lx}" cy="${ly}" r="4.5" fill="${s.color}"/>`;
      ends.push({ s, y: ly });
    });
    if (endLabels && series.length > 1) {
      let lastY = -99;
      ends.sort((a, b) => a.y - b.y).forEach((e) => { if (e.y - lastY >= 14) { lastY = e.y; g += `<text class="end-label" x="${X(N - 1) + 10}" y="${e.y + 4}">${esc(e.s.name.length > 14 ? e.s.name.slice(0, 13) + '…' : e.s.name)}</text>`; } });
    }
    g += `<text x="${L}" y="${H - 6}">older</text><text x="${L + iw}" y="${H - 6}" text-anchor="end">latest reading</text>`;
    g += '<line class="cursor" id="cur" y1="' + T + '" y2="' + (T + ih) + '" x1="-5" x2="-5" hidden/>';
    g += `<rect id="hit" x="${L}" y="${T}" width="${iw}" height="${ih}" fill="transparent"/>`;
    el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}" role="img" aria-label="Risk score over time">${g}</svg>`;
    el.classList.toggle('draw', animate && !reduce);
    const hit = el.querySelector('#hit'), cur = el.querySelector('#cur');
    hit.addEventListener('mousemove', (e) => {
      const r = hit.getBoundingClientRect();
      const k = Math.round(clamp((e.clientX - r.left) / r.width) * (N - 1));
      cur.setAttribute('x1', X(k)); cur.setAttribute('x2', X(k)); cur.removeAttribute('hidden');
      const rows = series.map((s) => { const i = k - (N - s.values.length); return i >= 0 ? `<div class="tt-row" style="--lc:${s.color}"><i></i>${esc(s.name)}<b>${pct(s.values[i])}</b></div>` : ''; }).join('');
      const back = N - 1 - k;
      showTip(`<div class="tt-title">${back === 0 ? 'Latest reading' : `${back} reading${back > 1 ? 's' : ''} earlier`}</div>${rows}`, e.clientX, e.clientY);
    });
    hit.addEventListener('mouseleave', () => { cur.setAttribute('hidden', ''); hideTip(); });
  }

  function renderHero(c) {
    const S = state.servers, total = S.length;
    const looks = S.map((s) => [s, look(s)]);
    const live = looks.filter(([s, l]) => s.connected && l.zone);
    const need = live.filter(([, l]) => l.key !== 'ok');
    let h1;
    if (!live.length) h1 = looks.some(([s]) => num(s.score)) ? 'No server is sending data right now.' : 'Waiting for the first readings.';
    else if (!need.length) h1 = live.length === 1 ? 'The connected server looks steady.' : `All ${live.length} connected servers look steady.`;
    else h1 = need.length === 1 ? 'One server needs a look.' : `${need.length} servers need a look.`;
    if (state.headline !== h1) {
      state.headline = h1;
      $('headline').innerHTML = h1.split(' ').map((w, i) => `<span class="w" style="--w:${i}">${esc(w)}</span>`).join(' ');
      $('headline').setAttribute('aria-label', h1);
    }
    $('eyebrow').textContent = `Fleet outlook · ${state.engine.horizon_hours} h · ${total} server${total === 1 ? '' : 's'}`;
    const top = live.slice().sort((a, b) => b[0].score - a[0].score)[0];
    $('subline').textContent = top && top[1].key !== 'ok'
      ? `Highest risk is ${top[0].name} at ${pct(top[0].score)}, in the ${top[1].zone.name.toLowerCase()} zone. Scores estimate whole-server failure risk over the next ${state.engine.horizon_hours} hours.`
      : `Scores estimate whole-server failure risk over the next ${state.engine.horizon_hours} hours. Nothing is above the watch level.`;
    let row = $('hero').querySelector('.chip-row');
    if (!row) { row = document.createElement('div'); row.className = 'chip-row'; $('subline').after(row); }
    const chip = (k, icon, label, n) => (n ? `<span class="count ${k}"><svg aria-hidden="true"><use href="#${icon}"/></svg><b>${n}</b> ${label}</span>` : '');
    const liveBy = (k) => live.filter(([, l]) => l.key === k).length;
    const off = looks.filter(([s]) => !s.connected).length;
    row.innerHTML = chip('ok', 'i-ok', 'steady', liveBy('ok')) + chip('watch', 'i-watch', 'watch', liveBy('watch')) + chip('alert', 'i-alert', 'alert', liveBy('alert')) +
                    chip('crit', 'i-critical', 'critical', liveBy('crit')) + chip('off', 'i-off', 'offline or waiting', off);
    renderLadder(looks, top);
  }

  function renderLadder(looks, top) {
    const lad = $('ladder'), Z = state.zones;
    const zsig = JSON.stringify(Z.map((z) => [z.name, z.lo, z.hi]));
    if (state.sig.zones !== zsig) {
      state.sig.zones = zsig;
      lad.innerHTML = `<div class="zones" style="--zones:${Z.length}">${Z.map((z, i) => `<div class="zone ${z.cls}" style="--zi2:${i}"></div>`).join('')}<span class="scan"></span></div>` +
        `<div class="zone-labels" style="--zones:${Z.length}">${Z.map((z, i) => `<div class="${z.cls}" style="--zi:var(--bc)"><b>${esc(z.name)}</b>${i === 0 ? `below ${pct(z.hi)}` : i === Z.length - 1 ? `${pct(z.lo)} and above` : `${pct(z.lo)} to ${pct(z.hi)}`}</div>`).join('')}</div>` +
        '<div class="dots" style="position:absolute;left:0;right:0;top:30px;height:104px"></div>';
      state.dots.clear();
    }
    const layer = lad.querySelector('.dots'), W = layer.clientWidth || 600, step = 18, band = 104;
    const items = looks.filter(([s]) => num(s.score)).map(([s, l]) => ({ s, l, x: pos(s.score) * W })).sort((a, b) => a.x - b.x);
    const lanes = [];
    items.forEach((it) => { let k = lanes.findIndex((end) => it.x - end >= step); if (k < 0) { k = lanes.length; lanes.push(-1e9); } lanes[k] = it.x; it.lane = k; });
    const nl = Math.min(lanes.length, 5);
    const seen = new Set();
    items.forEach((it) => {
      seen.add(it.s.id);
      let d = state.dots.get(it.s.id);
      if (!d) {
        d = document.createElement('button'); d.type = 'button'; d.className = 'dot'; d.dataset.id = it.s.id;
        d.addEventListener('click', () => openDetail(it.s.id));
        const show = (e) => { const s = state.servers.find((x) => x.id === d.dataset.id); if (!s) return; const r = d.getBoundingClientRect(); showTip(`<div class="tt-title">${esc(s.hostname || '')}</div><div class="tt-row"><b style="margin:0;padding:0 10px 0 0">${esc(s.name)}</b>${pct(s.score)}</div><div class="tt-title" style="margin:4px 0 0">${esc(look(s).label)}</div>`, r.left + r.width / 2, r.top); };
        d.addEventListener('mouseenter', show); d.addEventListener('focus', show); d.addEventListener('mouseleave', hideTip); d.addEventListener('blur', hideTip);
        layer.appendChild(d); state.dots.set(it.s.id, d);
      }
      d.className = `dot ${it.l.cls}${it.s.connected ? '' : ' off'}`;
      d.style.setProperty('--dc', 'var(--zc)');
      d.setAttribute('aria-label', `${it.s.name}: ${it.l.label}, ${pct(it.s.score)}`);
      const lane = Math.min(it.lane, 4);
      d.style.left = `${(pos(it.s.score) * 100).toFixed(2)}%`;
      d.style.top = `${band / 2 + (lane - (nl - 1) / 2) * 19}px`;
    });
    [...state.dots.keys()].forEach((id) => { if (!seen.has(id)) { state.dots.get(id).remove(); state.dots.delete(id); } });
    let lab = layer.querySelector('.dot-label');
    if (top && top[1].key !== 'ok' && state.dots.get(top[0].id)) {
      if (!lab) { lab = document.createElement('div'); lab.className = 'dot-label'; layer.appendChild(lab); }
      const d = state.dots.get(top[0].id);
      lab.textContent = top[0].name; lab.style.left = d.style.left; lab.style.top = d.style.top;
    } else if (lab) lab.remove();
  }

  function trendCell(pred) {
    if (!pred || pred.trend === 'insufficient' || !pred.trend) return '<span class="trend">—</span>';
    if (pred.trend === 'rising') return `<span class="trend up">▲ ${pred.trend_delta_pp > 0 ? '+' : ''}${pred.trend_delta_pp} pts</span>`;
    if (pred.trend === 'falling') return `<span class="trend down">▼ ${pred.trend_delta_pp} pts</span>`;
    return '<span class="trend">Steady</span>';
  }
  function renderRows() {
    const S = state.servers.slice().sort((a, b) => {
      const ra = a.connected ? 1 : 0, rb = b.connected ? 1 : 0;
      return rb - ra || (b.score ?? -1) - (a.score ?? -1) || a.name.localeCompare(b.name);
    });
    const sig = JSON.stringify(S.map((s) => [s.id, s.name, s.hostname, s.score, s.connected, s.status, s.prediction?.trend, s.prediction?.top_signal, s.history?.length, s.latest?.meta?.simulated]));
    if (state.sig.rows !== sig) {
      state.sig.rows = sig;
      let enterIdx = 0;
      $('rows').innerHTML = S.map((s) => {
        const l = look(s), p = s.prediction || {};
        const sim = s.latest?.meta?.simulated ? '<span class="sim-tag">simulated</span>' : '';
        const signal = l.key === 'ok' || !p.top_signal ? '—' : signalName(p.top_signal);
        const isNew = !state.seenRows.has(s.id), changed = !isNew && state.prev.has(s.id) && state.prev.get(s.id) !== s.score;
        state.seenRows.add(s.id);
        return `<button class="row ${l.cls}${isNew ? ' enter' : ''}${changed ? ' bump' : ''}" style="--i:${isNew ? enterIdx++ : 0}" type="button" data-id="${esc(s.id)}" data-off="${s.connected ? 0 : 1}" aria-label="${esc(s.name)}, ${esc(l.label)}, risk ${pct(s.score)}. Open details.">
          <span class="c-name"><div class="srv-name">${esc(s.name)}${sim}</div><div class="srv-host">${esc(s.hostname || 'No hostname yet')}</div></span>
          <span class="c-badge">${badge(l)}</span>
          <span class="c-risk risk-cell"><span class="num" data-id="${esc(s.id)}" data-v="${num(s.score) ? s.score : ''}">${pct(s.score)}</span>${miniScale(s.score, l)}</span>
          <span class="c-trend">${trendCell(p)}</span>
          <span class="c-signal signal">${esc(signal)}</span>
          <span class="c-spark">${spark(s.history, 84, 26)}</span></button>`;
      }).join('');
      $('rows').classList.toggle('draw', state.firstRows !== true && !reduce);
      $('rows').querySelectorAll('.num[data-v]').forEach((el) => {
        const to = Number(el.dataset.v), had = state.prev.get(el.dataset.id);
        if (el.dataset.v !== '') tween(el, to, { from: had === undefined ? 0 : had, dur: had === undefined ? 1100 : 700, fmt: (v) => pct(v) });
      });
      S.forEach((s) => { if (num(s.score)) state.prev.set(s.id, s.score); });
      if (S.length) state.firstRows = true;
    }
    $('updatedAt').textContent = `Updated ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' })}`;
  }

  function renderTimeline() {
    const el = $('timelineChart');
    const cand = state.servers.filter((s) => (s.history || []).length > 1).sort((a, b) => (b.score ?? 0) - (a.score ?? 0)).slice(0, 5);
    const sig = JSON.stringify([el.clientWidth, cand.map((s) => [s.id, s.history.length, s.score])]);
    if (state.sig.tl === sig) return;
    state.sig.tl = sig;
    const used = new Set(cand.map((s) => s.id));
    [...state.slots.keys()].forEach((id) => { if (!used.has(id)) state.slots.delete(id); });
    cand.forEach((s) => { if (!state.slots.has(s.id)) { const taken = new Set(state.slots.values()); let k = 1; while (taken.has(k) && k < 5) k++; state.slots.set(s.id, k); } });
    const series = cand.map((s) => ({ id: s.id, name: s.name, color: `var(--s${state.slots.get(s.id)})`, values: s.history.map((p) => p.score) }));
    drawChart(el, series, { endLabels: true, animate: state.firstChart });
    if (series.length) state.firstChart = false;
    $('timelineLegend').innerHTML = series.length > 1 ? series.map((s) => `<li style="--lc:${s.color}"><i></i>${esc(s.name)}</li>`).join('') : '';
  }
  function renderFeed() {
    const ev = [];
    state.servers.forEach((s) => (s.events || []).forEach((e) => ev.push({ ...e, server: s.name })));
    ev.sort((a, b) => (a.timestamp < b.timestamp ? 1 : -1));
    const rows = ev.slice(0, 6).map((e) => {
      const key = `${e.server}|${e.timestamp}|${e.message}`, fresh = state.feedReady && !state.seenEvents.has(key); state.seenEvents.add(key);
      const k = e.kind === 'status' ? (e.status === 'HEALTHY' ? 's-ok' : e.status === 'SHUTDOWN' ? 's-crit' : 's-alert') : 's-off';
      const ic = e.kind === 'status' ? (e.status === 'HEALTHY' ? 'i-ok' : e.status === 'SHUTDOWN' ? 'i-critical' : 'i-alert') : 'i-off';
      return `<li class="${k}${fresh ? ' fresh' : ''}" style="--bc:var(--${k === 's-ok' ? 'ok-ink' : k === 's-crit' ? 'crit-ink' : k === 's-alert' ? 'alert-ink' : 'text2'})"><svg aria-hidden="true"><use href="#${ic}"/></svg><span><b>${esc(e.server)}</b> · ${esc(e.message)}</span><small>${esc(new Date(e.timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }))}</small></li>`;
    }).join('');
    state.feedReady = true;
    $('feed').innerHTML = rows || '<li class="feed-empty">Nothing yet. Status changes and connections show up here.</li>';
  }
  function renderFoot() {
    const e = state.engine, h = e.holdout;
    $('pageFoot').innerHTML = `Model: LightGBM trained on Alibaba LMID telemetry. Cross-validated ROC-AUC ${e.roc_auc}${e.roc_ci ? ` (90% interval ${e.roc_ci[0]}–${e.roc_ci[1]})` : ''}, ${e.failing_servers ?? '—'} failing servers in training${h ? `; on ${h.failing_servers} held-out failing servers ROC-AUC ${h.roc_auc} (${h.ci[0]}–${h.ci[1]})` : ''}. ` +
      'A score is a ranking aid for the next 72 hours, not a countdown, and signal groups are not root-cause diagnoses.';
  }

  const SENSOR_DEFS = [['CPU temperature', 'cpu1_temp', '°C'], ['Memory temperature', 'mem1_temp', '°C'], ['Total power', 'power', 'W'], ['CPU load', 'load', ''], ['Disk utilisation', 'disk_util', ''], ['Free memory', 'mem_free', '']];
  function levelsTable() {
    const e = state.engine, src = e.holdout ? e.holdout.levels : e.levels, T = e.thresholds;
    const rows = state.zones.slice(1).map((z) => {
      const key = z.key === 'crit' ? 'shutdown' : z.key, v = src[key], th = T[key];
      return `<tr class="${z.cls}"><td><i></i>${esc(z.name)}</td><td>${pct(th)}</td><td>${v ? pct(v.flagged) : '—'}</td><td>${v ? pct0(v.precision) : 'not measured'}</td><td>${v ? pct0(v.recall) : ''}</td></tr>`;
    }).join('');
    const basis = e.holdout ? `Measured on ${e.holdout.failing_servers} failing servers that were held out of training` : 'Measured by cross-validation on the training servers';
    return `<table class="lvl-table"><thead><tr><th>Level</th><th>Score from</th><th>Servers flagged</th><th>Flag is right</th><th>Failures caught</th></tr></thead><tbody>${rows}</tbody></table>
      <p class="note">${basis}. “Flag is right” is the share of flagged servers that really failed within ${e.horizon_hours} hours; “failures caught” is the share of all failures that were flagged. Expect false alarms and misses.${e.thresholds.shutdown == null ? ' This model has no critical level because its precision never reached 50%.' : ''}</p>`;
  }
  function renderDetail(s) {
    const body = $('detailBody'), top = body.scrollTop;
    const l = look(s), p = s.prediction || {}, latest = s.latest || {}, snap = latest.snapshot || {}, meta = latest.meta || {};
    $('detailName').textContent = s.name;
    $('detailHost').textContent = `${s.hostname || 'Hostname not reported'} · ${s.connected ? 'connected' : l.awaiting ? 'awaiting first reading' : `offline, last seen ${ago(s.last_seen)}`}`;
    const causes = (latest.causes || []).length ? latest.causes.map((c) => `<div><div class="bar-head">${esc(signalName(c.cause))}<span>${Math.round((c.share || 0) * 100)}% of the score</span></div><div class="bar-track"><i style="width:${Math.round((c.share || 0) * 100)}%"></i></div><p>${esc(c.description || '')}</p><div class="chips">${(c.evidence || []).map((e) => `<span>${esc(e.feature)} <b>${e.value == null ? '—' : esc(e.value)}</b></span>`).join('')}</div></div>`).join('') : '<p class="muted">No signal group stands out in the latest reading.</p>';
    const sensors = SENSOR_DEFS.map(([name, key, unit]) => {
      const vals = (s.sensor_history || []).map((x) => x[key]).filter((v) => v != null);
      const v = snap[key];
      let line = '';
      if (vals.length > 1) { const a = Math.min(...vals), b = Math.max(...vals), sp = Math.max(1e-9, b - a); line = `<svg viewBox="0 0 120 28" preserveAspectRatio="none" aria-hidden="true"><polyline points="${vals.slice(-40).map((x, i, arr) => `${(i / (arr.length - 1)) * 118 + 1},${26 - ((x - a) / sp) * 23}`).join(' ')}" fill="none" stroke="var(--s1)" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/></svg>`; }
      return `<div class="sensor"><small>${name}</small><b>${v == null ? '—' : Number(v).toFixed(v > 100 ? 0 : 2)}${unit ? `<em>${unit}</em>` : ''}</b>${line}</div>`;
    }).join('');
    const events = (s.events || []).slice().reverse().map((e) => `<li>${esc(e.message)}<small>${esc(new Date(e.timestamp).toLocaleString())}</small></li>`).join('') || '<li class="muted">No events recorded yet.</li>';
    const sim = meta.simulated ? `<p class="note">These readings come from the telemetry simulator${(meta.active_scenarios || []).length ? ` (active scenario: ${meta.active_scenarios.map(signalName).join(', ')})` : ''}${meta.simulated_shutdown ? '. The simulated host powered off; the last result is kept' : ''}.</p>` : '';
    const proj = s.projected_hours != null ? `At the recent rate of rise the score would reach the ${s.projected_target} level in about ${Number(s.projected_hours).toFixed(1)} hours. This is a rough extrapolation, not a validated failure time.` : `The model estimates risk over ${state.engine.horizon_hours} hours. It does not predict an exact failure time.`;
    body.innerHTML = `
      <section class="d-hero ${l.cls}">
        <div class="d-score"><span class="big" id="bigScore">${pct(s.score)}</span>${badge(l)}<span class="of">${num(s.percentile) ? `higher than ${s.percentile}% of healthy readings` : ''}</span></div>
        <div class="ladder-mini">${miniScale(s.score, l)}</div>
        <p>${esc(p.summary || 'Waiting for the first scored reading.')}</p>
        <p class="action">${esc(p.action || '')}</p>
        ${sim}
      </section>
      <section class="facts"><div><small>Trend</small><b>${p.trend === 'rising' ? `Rising, ${p.trend_delta_pp > 0 ? '+' : ''}${p.trend_delta_pp} pts` : p.trend === 'falling' ? `Falling, ${p.trend_delta_pp} pts` : p.trend === 'stable' ? 'Steady' : 'Collecting readings'}</b></div><div><small>Leading signal</small><b>${p.top_signal ? esc(signalName(p.top_signal)) : '—'}</b></div><div><small>Last reading</small><b>${ago(s.last_seen)}</b></div></section>
      <section class="d-sec"><h3>Risk over time</h3><div class="chart" id="dChart" data-h="170"></div><p class="note">${esc(proj)}</p></section>
      <section class="d-sec"><h3>What is driving the score</h3><div class="bars">${causes}</div><p class="note">Signal groups show where the model sees unusual readings. They do not identify a failed component.</p></section>
      <section class="d-sec"><h3>Latest readings</h3><div class="sensors">${sensors}</div></section>
      <section class="d-sec"><h3>How much to trust a flag</h3>${levelsTable()}</section>
      <section class="d-sec"><h3>Events</h3><ol class="d-events">${events}</ol></section>`;
    drawChart($('dChart'), [{ id: s.id, name: s.name, color: 'var(--s1)', values: (s.history || []).map((x) => x.score) }], { endLabels: false, animate: state.animateDetail });
    if (state.animateDetail && num(s.score)) tween($('bigScore'), s.score, { from: 0, dur: 1200, fmt: (v) => pct(v) });
    state.animateDetail = false;
    body.scrollTop = top;
  }
  function openDetail(id) {
    const s = state.servers.find((x) => x.id === id); if (!s) return;
    state.selectedId = id; state.sig.detail = null; state.animateDetail = true; $('detailDrawer').classList.remove('keep'); renderDetail(s);
    setTimeout(() => $('detailDrawer').classList.add('keep'), 1000);
    $('detailBackdrop').hidden = false; $('detailDrawer').classList.add('open'); $('detailDrawer').setAttribute('aria-hidden', 'false');
    $('closeDetail').focus({ preventScroll: true });
  }
  function closeDetail() {
    state.selectedId = null; $('detailDrawer').classList.remove('open'); $('detailDrawer').setAttribute('aria-hidden', 'true');
    setTimeout(() => { if (!state.selectedId) $('detailBackdrop').hidden = true; }, 260);
  }

  function render() {
    const snap = state.snap; if (!snap) return;
    state.servers = snap.servers || []; state.engine = snap.engine;
    state.zones = buildZones(state.engine);
    const none = state.servers.length === 0;
    $('empty').hidden = !none; $('hero').hidden = none; $('board').hidden = none; $('pageFoot').hidden = none;
    if (none) return;
    renderHero(snap.counts || {}); renderRows(); renderTimeline(); renderFeed(); renderFoot();
    if (state.selectedId) {
      const s = state.servers.find((x) => x.id === state.selectedId);
      if (!s) closeDetail();
      else { const sig = JSON.stringify([s.score, s.connected, s.history?.length, s.events?.length, s.last_seen && Math.floor(s.last_seen / 20)]); if (state.sig.detail !== sig) { state.sig.detail = sig; renderDetail(s); } }
    }
  }

  function setLive(st, text) { $('live').dataset.state = st; $('liveText').textContent = text; }
  function connectWS() {
    clearTimeout(state.retry);
    const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss:' : 'ws:'}//${location.host}/ws/ui`);
    ws.onopen = () => setLive('live', 'Live');
    ws.onmessage = (ev) => { try { const m = JSON.parse(ev.data); if (m.type === 'snapshot') { state.snap = m.data; render(); } } catch (e) { console.warn('Bad UI message', e); } };
    ws.onclose = () => { setLive('down', 'Reconnecting'); state.retry = setTimeout(connectWS, 1800); };
    ws.onerror = () => { try { ws.close(); } catch { /* ignore */ } };
  }

  const openAdd = () => { $('addModal').hidden = false; $('addFormStage').hidden = false; $('addTokenStage').hidden = true; $('serverName').value = ''; setTimeout(() => $('serverName').focus(), 40); };
  const closeAdd = () => { $('addModal').hidden = true; };
  $('addServerBtn').addEventListener('click', openAdd); $('emptyAddBtn').addEventListener('click', openAdd);
  $('closeAddModal').addEventListener('click', closeAdd); $('cancelAdd').addEventListener('click', closeAdd); $('doneAdd').addEventListener('click', closeAdd);
  $('addModal').addEventListener('click', (e) => { if (e.target === $('addModal')) closeAdd(); });
  $('addServerForm').addEventListener('submit', async (e) => {
    e.preventDefault(); const btn = e.submitter; btn.disabled = true;
    try {
      const r = await api('/api/servers', { method: 'POST', body: JSON.stringify({ name: $('serverName').value }) });
      state.addedId = r.id; state.token = r.token; state.endpoint = `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/agent`;
      $('newEndpoint').textContent = state.endpoint; $('newToken').textContent = r.token; $('addFormStage').hidden = true; $('addTokenStage').hidden = false;
    } catch (err) { toast(err.message); } finally { btn.disabled = false; }
  });
  $('openServer').addEventListener('click', () => { closeAdd(); setTimeout(() => openDetail(state.addedId), 60); });
  $('closeDetail').addEventListener('click', closeDetail); $('detailBackdrop').addEventListener('click', closeDetail);
  $('rows').addEventListener('click', (e) => { const r = e.target.closest('[data-id]'); if (r) openDetail(r.dataset.id); });
  $('deleteServerBtn').addEventListener('click', async () => {
    if (!state.selectedId || !confirm('Remove this server and revoke its agent token?')) return;
    try { await api(`/api/servers/${encodeURIComponent(state.selectedId)}`, { method: 'DELETE' }); closeDetail(); toast('Server removed.'); } catch (e) { toast(e.message); }
  });
  document.addEventListener('click', async (e) => {
    const b = e.target.closest('[data-copy]'); if (!b) return;
    const text = b.dataset.copy === 'token' ? state.token : state.endpoint;
    try { await navigator.clipboard.writeText(text); toast(`${b.dataset.copy === 'token' ? 'Token' : 'Endpoint'} copied.`); } catch { toast('Copying is blocked in this browser. Select the text and copy it by hand.'); }
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') { closeAdd(); closeDetail(); } });

  const root = document.documentElement;
  try { const t = localStorage.getItem('nocktal-theme'); if (t === 'light' || t === 'dark') root.dataset.theme = t; } catch { /* storage blocked */ }
  $('themeBtn').addEventListener('click', () => {
    const cur = root.dataset.theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark');
    const next = cur === 'light' ? 'dark' : 'light'; root.dataset.theme = next;
    try { localStorage.setItem('nocktal-theme', next); } catch { /* ignore */ }
    state.sig.tl = null; if (state.snap) render();
  });
  let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { state.sig.tl = null; state.sig.zones = null; if (state.snap) { render(); if (state.selectedId) { state.sig.detail = null; render(); } } }, 150); });

  const topEl = $('top');
  const onScroll = () => topEl.classList.toggle('stuck', scrollY > 8);
  addEventListener('scroll', onScroll, { passive: true }); onScroll();
  document.addEventListener('pointermove', (e) => {
    const p = e.target.closest && e.target.closest('.panel'); if (!p) return;
    const r = p.getBoundingClientRect(); p.style.setProperty('--mx', `${e.clientX - r.left}px`); p.style.setProperty('--my', `${e.clientY - r.top}px`);
  }, { passive: true });

  (async () => { try { state.snap = await api('/api/servers'); render(); } catch (e) { toast(e.message); } connectWS(); })();
})();
