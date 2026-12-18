(() => {
  'use strict';
  const $ = (id) => document.getElementById(id);
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const ALL = '*';
  const S = { data: null, nodes: [], by: new Map(), sel: { conn: null, scen: null, tele: null }, picked: null,
              connFilled: null, tele: { id: null, group: 'All', built: null, busy: false }, sig: {}, toastTimer: null, defaults: false, lastPlay: new Map() };

  // ── helpers ──────────────────────────────────────────────────────────────
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const nice = (v) => String(v || '').replaceAll('_', ' ').replace(/\b\w/g, (c) => c.toUpperCase());
  const sentence = (v) => { v = String(v || ''); return v.charAt(0) + v.slice(1).toLowerCase(); };
  const pad = (n) => String(n).padStart(2, '0');
  const localInput = (d) => { const x = new Date(d); return `${x.getFullYear()}-${pad(x.getMonth() + 1)}-${pad(x.getDate())}T${pad(x.getHours())}:${pad(x.getMinutes())}`; };
  const absLabel = (h) => { const n = Math.max(0, Math.round(Number(h))); return `Day ${Math.floor(n / 24) + 1}, ${pad(n % 24)}:00`; };
  const durationLabel = (h) => { const v = Math.max(0, Number(h) || 0); if (v < 1) return `${Math.round(v * 60)} min`; if (v < 24) return `${v.toFixed(1)} h`; return `${(v / 24).toFixed(1)} days`; };
  const STATUS = { offline: 'Offline', online: 'Connected', playing: 'Running', error: 'Error', down: 'Powered off' };
  const toast = (t) => { const el = $('toast'); el.textContent = t; el.classList.add('show'); clearTimeout(S.toastTimer); S.toastTimer = setTimeout(() => el.classList.remove('show'), 3200); };
  const api = async (path, method = 'GET', body) => {
    const r = await fetch(path, { method, headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) });
    let d = {}; try { d = await r.json(); } catch { /* empty */ }
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : (d.detail?.[0]?.msg || `Request failed (${r.status})`));
    return d;
  };
  const tween = (el, to, { dur = 800, fmt = (v) => String(Math.round(v)) } = {}) => {
    const from = Number(el.dataset.v ?? 0); el.dataset.v = String(to);
    cancelAnimationFrame(el._raf);
    if (reduce || from === to) { el.textContent = fmt(to); return; }
    const t0 = performance.now();
    const step = (t) => { const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3); el.textContent = fmt(from + (to - from) * e); if (k < 1) el._raf = requestAnimationFrame(step); };
    el._raf = requestAnimationFrame(step);
  };
  const kindColor = (k) => `var(--k-${k})`;
  const node = (id) => S.by.get(id);

  // ── apply a fresh state from the server ───────────────────────────────────
  function apply(d) {
    S.data = d; S.nodes = d.nodes; S.by = new Map(d.nodes.map((n) => [n.id, n]));
    render();
  }
  async function act(fn, ok) {
    try { const d = await fn(); apply(d); if (d.failures && Object.keys(d.failures).length) { const [k, v] = Object.entries(d.failures)[0]; toast(`${Object.keys(d.failures).length} server(s) skipped. ${k}: ${v}`); } else if (ok) toast(typeof ok === 'function' ? ok(d) : ok); return d; }
    catch (e) { toast(e.message); refresh(); return null; }
  }

  // ── rendering ────────────────────────────────────────────────────────────
  function render() {
    renderTally(); renderHero(); renderFleet(); renderSelects(); renderConnection(); renderScenario(); renderTelemetryMeta();
  }
  function renderTally() {
    const s = S.data.summary;
    tween($('tTotal'), s.total); tween($('tConn'), s.connected); tween($('tPlay'), s.playing); tween($('tFault'), s.faulting);
    tween($('tSamples'), s.samples, { dur: 600, fmt: (v) => Math.round(v).toLocaleString() });
  }
  function renderHero() {
    const n = S.nodes.length, s = S.data.summary;
    const words = ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'];
    const w = n <= 12 ? words[n] : String(n);
    const h = n === 0 ? 'A fleet of <em>no one</em> yet.' : n === 1 ? 'A fleet of <em>one</em> imaginary server.' : `A fleet of <em>${w}</em> imaginary servers.`;
    if (S.sig.h !== h) { S.sig.h = h; $('headline').innerHTML = h; }
    $('fleetSub').textContent = n ? `${s.connected} of ${n} connected${s.playing ? `, ${s.playing} running` : ''}. Use a card's target icon to focus it in the sections below.` : 'Every simulated server, side by side.';
    document.querySelectorAll('[data-bulk]').forEach((b) => { b.disabled = n === 0; });
  }

  function nodeHTML(n) {
    return `<div class="n-top"><i class="led"></i><span class="n-name"></span><button class="ghost" data-a="focus" title="Focus in the sections below" aria-label="Focus this server"><svg width="14" height="14"><use href="#i-focus"/></svg></button></div>
      <div class="n-time"><span class="n-day"></span><span class="n-clock"></span><span class="n-status"></span></div>
      <div class="n-faults"></div>
      <div class="n-bar" title="Progress through the simulated day"><i></i></div>
      <div class="n-actions">
        <button class="ghost" data-a="link" title="Connect or disconnect"><svg width="14" height="14"><use href="#i-link"/></svg></button>
        <button class="ghost" data-a="play" title="Run or pause"><svg width="14" height="14"><use href="#i-play"/></svg></button>
        <button class="ghost" data-a="step" title="Step 15 simulated minutes"><svg width="14" height="14"><use href="#i-step"/></svg></button>
        <button class="ghost" data-a="reset" title="Reset scenario"><svg width="14" height="14"><use href="#i-reset"/></svg></button>
        <span class="spacer"></span>
        <select class="n-speed" data-a="speed" aria-label="Speed">${S.data.speeds.map((v) => `<option value="${v}">${v < 1 ? `${v * 60}m/s` : v === 24 ? '1d/s' : `${v}h/s`}</option>`).join('')}</select>
      </div>
      <div class="n-sent"></div>`;
  }
  function renderFleet() {
    const grid = $('fleetGrid'); const ids = new Set(S.nodes.map((n) => n.id));
    $('fleetEmpty').hidden = S.nodes.length > 0;
    [...grid.children].forEach((el) => { if (!ids.has(el.dataset.id) && !el.classList.contains('leaving')) { el.classList.add('leaving'); setTimeout(() => el.remove(), 380); } });
    S.nodes.forEach((n, idx) => {
      let el = grid.querySelector(`.node[data-id="${n.id}"]`);
      if (!el) { el = document.createElement('article'); el.className = 'node'; el.dataset.id = n.id; el.style.setProperty('--i', Math.min(idx, 14)); el.innerHTML = nodeHTML(n); el.addEventListener('animationend', (ev) => { if (ev.target === el) el.classList.add('in'); }); grid.appendChild(el); }
      const set = (sel, fn) => { const t = el.querySelector(sel); if (t) fn(t); };
      const faulting = n.active_faults.length > 0 && !n.simulated_shutdown;
      el.classList.toggle('faulting', faulting); el.classList.toggle('down', n.simulated_shutdown);
      el.classList.toggle('picked', S.picked === n.id);
      el.style.setProperty('--kc', n.active_faults[0] ? kindColor(n.active_faults[0]) : 'var(--text3)');
      set('.led', (t) => { t.dataset.s = n.status; });
      set('.n-name', (t) => { t.textContent = n.hostname; t.title = n.hostname; });
      set('.n-status', (t) => { t.textContent = STATUS[n.status]; });
      set('.n-day', (t) => { t.textContent = `Day ${pad(Math.floor(n.sim_hours / 24) + 1)}`; });
      set('.n-clock', (t) => { const d = new Date(n.sim_time); t.textContent = `${pad(d.getUTCHours())}:${pad(d.getUTCMinutes())} UTC`; });
      const ftxt = n.simulated_shutdown ? '<span class="tag" style="--tc:var(--crit)">Powered off</span>' : n.active_faults.length ? n.active_faults.map((k) => `<span class="tag" style="--tc:${kindColor(k)}">${esc(nice(k))}</span>`).join('') : '<span class="tag none">Healthy baseline</span>';
      set('.n-faults', (t) => { if (t.dataset.h !== ftxt) { t.dataset.h = ftxt; t.innerHTML = ftxt; } });
      set('.n-bar i', (t) => { t.style.width = `${((n.sim_hours % 24) / 24) * 100}%`; });
      set('.n-sent', (t) => { t.textContent = `${n.sent_count.toLocaleString()} samples sent`; });
      const btn = (a) => el.querySelector(`[data-a="${a}"]`);
      btn('link').disabled = n.simulated_shutdown && !n.connected;
      btn('link').innerHTML = `<svg width="14" height="14"><use href="#i-${n.connected ? 'unlink' : 'link'}"/></svg>`; btn('link').title = n.connected ? 'Disconnect' : 'Connect';
      btn('play').disabled = n.simulated_shutdown || !n.connected;
      btn('play').innerHTML = `<svg width="14" height="14"><use href="#i-${n.playing ? 'pause' : 'play'}"/></svg>`; btn('play').title = n.playing ? 'Pause' : 'Run';
      btn('step').disabled = n.simulated_shutdown || !n.connected;
      const sp = btn('speed'); if (document.activeElement !== sp) sp.value = String(n.speed);
    });
    // keep DOM order = state order
    const live = [...grid.children].filter((c) => !c.classList.contains('leaving'));
    if (live.map((c) => c.dataset.id).join() !== S.nodes.map((n) => n.id).join()) S.nodes.forEach((n) => { const el = grid.querySelector(`.node[data-id="${n.id}"]`); if (el) grid.appendChild(el); });
  }

  // custom-labelled selects that never close an open native dropdown while polling
  function syncSelect(sel, withAll) {
    const want = [...(withAll ? [[ALL, `All servers (${S.nodes.length})`]] : []), ...S.nodes.map((n) => [n.id, `${n.hostname} · ${STATUS[n.status].toLowerCase()}`])];
    const have = [...sel.options].map((o) => o.value);
    if (have.join('|') !== want.map((w) => w[0]).join('|')) {
      const keep = sel.value; sel.innerHTML = want.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join('');
      if (want.some((w) => w[0] === keep)) sel.value = keep;
    } else want.forEach(([, t], i) => { if (sel.options[i].textContent !== t) sel.options[i].textContent = t; });
  }
  function renderSelects() {
    const valid = (id, all) => (all && id === ALL) || S.by.has(id);
    const first = S.nodes[0]?.id || null;
    if (!valid(S.sel.conn)) S.sel.conn = first;
    if (!valid(S.sel.tele)) S.sel.tele = first;
    if (!valid(S.sel.scen, true)) S.sel.scen = first;
    if (S.picked && !S.by.has(S.picked)) S.picked = null;
    syncSelect($('connSel')); syncSelect($('teleSel')); syncSelect($('scenSel'), true);
    [['connSel', 'conn', 'connLed'], ['scenSel', 'scen', 'scenLed'], ['teleSel', 'tele', 'teleLed']].forEach(([sid, key, led]) => {
      const el = $(sid); if (document.activeElement !== el && S.sel[key]) el.value = S.sel[key];
      el.disabled = !S.nodes.length;
      const n = node(S.sel[key]); $(led).dataset.s = S.sel[key] === ALL ? 'all' : (n ? n.status : 'offline');
    });
  }

  // ── connection ───────────────────────────────────────────────────────────
  function renderConnection() {
    const n = node(S.sel.conn), has = !!n;
    ['cAddr', 'cToken', 'cHost', 'cStart', 'cSpeed'].forEach((id) => { $(id).disabled = !has; });
    $('cConnect').disabled = !has || n.connected || n.simulated_shutdown; $('cDisconnect').disabled = !has || !n.connected; $('regBtn').disabled = !has || n.connected; $('cRemove').disabled = !has;
    const lv = $('linkViz');
    if (!has) { lv.dataset.s = 'offline'; $('lvHost').textContent = '—'; $('connMsg').textContent = 'Add a server to configure its connection.'; $('lvSent').textContent = '0'; $('lvLast').textContent = '—'; return; }
    if (S.connFilled !== n.id) {
      S.connFilled = n.id; $('cAddr').value = n.gui_address; $('cToken').value = n.token; $('cHost').value = n.hostname; $('cStart').value = localInput(n.start_date); $('cSpeed').value = String(n.speed);
    } else if (document.activeElement !== $('cSpeed')) $('cSpeed').value = String(n.speed);
    lv.dataset.s = n.status;
    $('lvHost').textContent = n.hostname;
    try { $('lvConsole').textContent = new URL(n.gui_address.replace(/^ws/, 'http')).host; } catch { $('lvConsole').textContent = 'Fleet console'; }
    $('lvSent').textContent = n.sent_count.toLocaleString();
    $('lvLast').textContent = n.last_sent ? new Date(n.last_sent).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' }) : '—';
    $('connMsg').textContent = n.simulated_shutdown ? `${n.hostname} powered off at ${new Date(n.shutdown_at).toLocaleString()}. Reset its scenario to run it again.`
      : n.connection_error ? n.connection_error
      : n.connected ? `${n.hostname} is connected. ${n.playing ? 'Each clock tick sends the full rolling telemetry history to the console, which scores it.' : 'Paused. Run it from the fleet, or step it by hand.'}`
      : n.has_token ? 'Token saved. Press Connect when you are ready.' : 'No token yet. Paste one from the console, or register this server and the simulator will do it for you.';
    $('connMsg').style.color = n.connection_error ? 'var(--watch-ink)' : '';
  }
  const connBody = () => ({ gui_address: $('cAddr').value, token: $('cToken').value, hostname: $('cHost').value,
    start_date: $('cStart').value ? new Date($('cStart').value).toISOString() : undefined, speed: Number($('cSpeed').value) });

  // ── scenarios ────────────────────────────────────────────────────────────
  function targets() { return S.sel.scen === ALL ? S.nodes : (node(S.sel.scen) ? [node(S.sel.scen)] : []); }
  function setDefaults() {
    const t = targets(); const now = t.length ? Math.max(...t.map((n) => n.sim_hours)) : 0;
    const startAbs = now < 0.0001 ? 0 : Math.ceil(now), endAbs = startAbs + 24;
    const set = (d, h, a) => { $(d).value = String(Math.floor(a / 24) + 1); $(h).value = String(a % 24); };
    set('startDay', 'startHour', startAbs); set('endDay', 'endHour', endAbs);
  }
  function updatePreview() {
    const t = targets(); if (!t.length) { $('schedulePreview').textContent = 'Add a server to schedule faults.'; return; }
    const lead = t.length > 1 ? Math.max(...t.map((n) => n.sim_hours)) : t[0].sim_hours;
    const sd = +$('startDay').value, sh = +$('startHour').value, ed = +$('endDay').value, eh = +$('endHour').value;
    if (![sd, sh, ed, eh].every(Number.isFinite)) return;
    const start = (sd - 1) * 24 + sh, end = (ed - 1) * 24 + eh, now = t.length > 1 ? Math.min(...t.map((n) => n.sim_hours)) : lead;
    const shutdown = $('shutdownAfter').checked || $('faultKind').value === 'shutdown_precursor';
    const who = t.length > 1 ? `${t.length} servers` : t[0].hostname;
    let body;
    if (end <= start) body = '<b class="preview-bad">Invalid window:</b> the end must be after the start.';
    else if (end <= lead && t.length === 1) body = `<b class="preview-bad">This window has already ended.</b> ${esc(who)} is at ${absLabel(lead)}. Reset it or choose a later end; power-offs never trigger retroactively.`;
    else if (start <= now) body = `<b class="preview-live">Starts immediately on ${esc(who)}.</b> Ends ${absLabel(end)}${t.length === 1 ? ` (${durationLabel(end - lead)} from now)` : ''}.`;
    else body = `<b class="preview-good">Upcoming on ${esc(who)}:</b> starts ${absLabel(start)}${t.length === 1 ? ` in ${durationLabel(start - lead)}` : ''}, ends ${absLabel(end)}. ${shutdown ? 'The host powers off at the end.' : 'The fault ramps down and the host stays online.'}`;
    const prior = t.flatMap((n) => n.windows).filter((w) => w.phase === 'missed' || w.phase === 'completed').length;
    $('schedulePreview').innerHTML = body + (prior ? `<div class="preview-note"><b>Earlier data stays in the console's history.</b> ${prior} window${prior === 1 ? '' : 's'} already ended. Reset the scenario to start again at Day 1.</div>` : '');
  }
  function renderScenario() {
    const t = targets(); if (!S.defaults && S.nodes.length) { S.defaults = true; setDefaults(); }
    ['addWindowBtn', 'injectBtn', 'clearSchedulesBtn'].forEach((id) => { $(id).disabled = !t.length; });
    $('injectBtn').disabled = !t.length || t.every((n) => !n.connected || n.simulated_shutdown);
    const rows = t.flatMap((n) => n.windows.map((w) => ({ n, w })));
    $('windowCount').textContent = `${rows.length} window${rows.length === 1 ? '' : 's'}${S.sel.scen === ALL ? ` across ${t.length} servers` : ''}`;
    const html = rows.length ? rows.map(({ n, w }) => `<div class="window-row" style="--kc:${kindColor(w.kind)}">
        <span class="window-kind"><span>${esc(nice(w.kind))}${S.sel.scen === ALL ? ` <em style="color:var(--text3);font-weight:500">· ${esc(n.hostname)}</em>` : ''}</span>${w.shutdown_after ? '<em>Powers off at the end</em>' : ''}
          <small class="window-phase ${esc(w.phase)}">${esc(sentence(w.phase_label))}${w.phase === 'upcoming' ? ` · in ${durationLabel(w.starts_in_hours)}` : w.phase === 'active' || w.phase === 'recovering' ? ` · ${Math.round(w.current_intensity * 100)}% intensity` : ''}</small></span>
        <span class="window-meta">D${w.start_day} ${pad(w.start_hour)}:00 → D${w.end_day} ${pad(w.end_hour)}:00</span>
        <span class="window-meta">${Math.round(w.peak * 100)}% · ${w.ramp_hours}h up${w.shutdown_after ? '' : ` · ${w.ramp_out_hours ?? w.ramp_hours}h down`}</span>
        <button class="remove-window" data-node="${esc(n.id)}" data-remove="${esc(w.id)}">Remove</button></div>`).join('')
      : '<div class="no-windows">No fault windows on this selection. Add one above, or use Inject now.</div>';
    if (S.sig.wl !== html) { S.sig.wl = html; $('windowList').innerHTML = html; }
    updatePreview(); renderGantt(t);
  }

  function renderGantt(t) {
    const el = $('gantt'); const lanes = t.flatMap((n) => n.windows.map((w) => ({ n, w }))).slice(0, 14);
    const nowH = t.length ? Math.max(...t.map((n) => n.sim_hours)) : 0;
    const maxEnd = Math.max(72, nowH + 24, ...lanes.map((l) => (l.w.end_day - 1) * 24 + l.w.end_hour + 12));
    const days = Math.min(120, Math.ceil(maxEnd / 24)), span = days * 24;
    const W = Math.max(320, el.clientWidth), LAB = t.length > 1 ? 118 : 6, L = LAB, R = 10, T = 22, LH = 34, H = T + Math.max(1, lanes.length) * LH + 6;
    const sig = JSON.stringify([W, span, S.sel.scen, lanes.map(({ n, w }) => [n.id, w.id, w.peak, w.ramp_hours, w.ramp_out_hours])]);
    const x = (h) => L + (h / span) * (W - L - R);
    if (S.sig.g !== sig) {
      S.sig.g = sig;
      if (!t.length) { el.innerHTML = '<div class="gantt-empty">Add a server to see its schedule.</div>'; return; }
      let g = '';
      const step = days > 40 ? 7 : days > 14 ? 2 : 1;
      for (let d = 0; d <= days; d += step) g += `<line class="gl" x1="${x(d * 24)}" x2="${x(d * 24)}" y1="${T - 6}" y2="${H - 4}"/>${d < days ? `<text x="${x(d * 24) + 4}" y="${T - 9}">D${d + 1}</text>` : ''}`;
      if (!lanes.length) g += `<text x="${L + 6}" y="${T + 22}" style="font-family:var(--sans);font-size:12.5px">No fault windows scheduled. Everything stays on its healthy baseline.</text>`;
      lanes.forEach(({ n, w }, i) => {
        const y0 = T + i * LH + LH - 6, y1 = T + i * LH + 5, a = (w.start_day - 1) * 24 + w.start_hour, b = (w.end_day - 1) * 24 + w.end_hour;
        const up = Math.min(w.ramp_hours, (b - a)), dn = w.shutdown_after ? 0 : Math.min(w.ramp_out_hours ?? w.ramp_hours, b - a - up);
        const yp = y0 - (y0 - y1) * w.peak;
        const pts = `${x(a)},${y0} ${x(a + up)},${yp} ${x(b - dn)},${yp} ${x(b)},${w.shutdown_after ? y1 : y0}${w.shutdown_after ? ` ${x(b)},${y0}` : ''}`;
        const c = kindColor(w.kind);
        g += `<line class="gl" x1="${L}" x2="${W - R}" y1="${y0}" y2="${y0}" style="stroke-dasharray:2 5"/>`;
        g += `<polygon class="bar" points="${pts}" fill="${c}" stroke="${c}" style="animation-delay:${i * 70}ms"><title>${esc(nice(w.kind))} · ${esc(n.hostname)}</title></polygon>`;
        if (w.shutdown_after) g += `<g transform="translate(${x(b) - 7},${y1 - 2})" style="color:var(--crit-ink)"><svg width="14" height="14" x="0" y="0"><use href="#i-power"/></svg></g>`;
        if (t.length > 1) g += `<text class="lane-label" x="0" y="${y0 - 8}">${esc(n.hostname.length > 15 ? n.hostname.slice(0, 14) + '…' : n.hostname)}</text>`;
      });
      g += `<line class="now" id="gNow" x1="${x(nowH)}" x2="${x(nowH)}" y1="${T - 6}" y2="${H - 4}"/><circle class="now-cap" id="gCap" cx="${x(nowH)}" cy="${T - 6}" r="3.5"/>`;
      el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" height="${H}">${g}</svg>`;
    }
    const nowEl = $('gNow'), cap = $('gCap');
    if (nowEl) { nowEl.setAttribute('x1', x(nowH)); nowEl.setAttribute('x2', x(nowH)); cap.setAttribute('cx', x(nowH)); }
  }

  // ── telemetry ────────────────────────────────────────────────────────────
  const GROUPS = [['CPU', (k) => k.startsWith('cpu_') || k === 'runq'], ['Memory', (k) => k.startsWith('mem_')], ['Disk', (k) => k.startsWith('disk_')],
                  ['Network', (k) => k.startsWith('nic_')], ['Power', (k) => /^hardware_.*power$/.test(k)], ['Thermal', (k) => /^hardware_.*temp$/.test(k)]];
  const groupOf = (k) => (GROUPS.find(([, f]) => f(k)) || ['Other'])[0];
  const unit = (k) => (k.endsWith('_temp') ? '°C' : /power$/.test(k) ? 'W' : '');
  const label = (k) => nice(k.startsWith('hardware_') ? k.slice(9) : k.replace(/^(cpu|mem|disk|nic)_/, '')).replace(/\bCnt\b/, 'Count').replace(/\bRunq\b/, 'Run queue');
  const median = (a) => { const s = a.slice().sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; };
  const fmtVal = (v) => (Math.abs(v) >= 1000 ? Math.round(v).toLocaleString() : Math.abs(v) >= 100 ? v.toFixed(0) : v.toFixed(2));
  function renderTelemetryMeta() { /* polled separately */ }

  async function pollTelemetry() {
    const id = S.sel.tele; if (!id || !S.by.has(id) || S.tele.busy) return;
    S.tele.busy = true;
    try { const t = await api(`/api/servers/${encodeURIComponent(id)}/telemetry`); if (id === S.sel.tele) drawTelemetry(t); } catch { /* node may have been removed */ } finally { S.tele.busy = false; }
  }
  function drawTelemetry(t) {
    const grid = $('teleGrid'); const order = [...GROUPS.map((g) => g[0]), 'Other']; const keys = Object.keys(t.channels).sort((a, b) => order.indexOf(groupOf(a)) - order.indexOf(groupOf(b)));
    const groups = ['All', ...GROUPS.map((g) => g[0])];
    if (!$('teleGroups').children.length) {
      $('teleGroups').innerHTML = groups.map((g) => `<button type="button" data-g="${g}" class="${g === S.tele.group ? 'on' : ''}">${g}</button>`).join('');
    }
    const built = `${t.id}|${S.tele.group}`;
    if (S.tele.built !== built) {
      S.tele.built = built; let i = 0, last = '';
      const visible = keys.filter((k) => S.tele.group === 'All' || groupOf(k) === S.tele.group);
      grid.innerHTML = visible.map((k) => {
        const g = groupOf(k), head = g !== last && S.tele.group === 'All' ? `<div class="tele-group">${g}</div>` : ''; last = g;
        return `${head}<div class="tile" data-k="${k}" style="--i:${i++}"><small title="${esc(k)}">${esc(label(k))}</small><b></b><span class="spk"><svg viewBox="0 0 120 30" preserveAspectRatio="none" aria-hidden="true"><polyline points=""/></svg><i></i></span></div>`;
      }).join('');
    }
    grid.querySelectorAll('.tile').forEach((tile) => {
      const k = tile.dataset.k, v = t.channels[k]; if (!v?.length) return;
      const last = v[v.length - 1], lo = Math.min(...v), hi = Math.max(...v), sp = Math.max(1e-9, hi - lo);
      const pts = v.map((y, i) => [(i / (v.length - 1)) * 118 + 1, 27 - ((y - lo) / sp) * 24]);
      tile.querySelector('polyline').setAttribute('points', pts.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(' '));
      const c = tile.querySelector('.spk i'); c.style.left = `${(pts[pts.length - 1][0] / 120) * 100}%`; c.style.top = `${(pts[pts.length - 1][1] / 30) * 100}%`;
      tile.querySelector('b').innerHTML = `${fmtVal(last)}${unit(k) ? `<em>${unit(k)}</em>` : ''}`;
      const base = median(v.slice(0, 48)); const drift = Math.abs(last - base) / (Math.abs(base) + 1e-6);
      tile.classList.toggle('hot', hi - lo > 1e-6 && drift > 0.3 && Math.abs(last - base) > 0.05 * (Math.abs(base) + 1));
      tile.title = `${k}\nmin ${fmtVal(lo)} · max ${fmtVal(hi)}`;
    });
    $('teleMeta').textContent = `${keys.length} channels · ${t.sent_count.toLocaleString()} samples sent · sim hour ${Number(t.sim_hours).toFixed(2)}`;
    const counts = Object.entries(t.input_counts || {}).sort((a, b) => b[1] - a[1]);
    const ch = counts.length ? `<span class="lead">Exception counts</span>${counts.slice(0, 18).map(([k, v]) => `<span>${esc(k)} <b>${v}</b></span>`).join('')}` : '';
    if (S.sig.counts !== ch) { S.sig.counts = ch; $('teleCounts').innerHTML = ch; }
  }

  // ── events ───────────────────────────────────────────────────────────────
  $('connSel').addEventListener('change', (e) => { S.sel.conn = e.target.value; S.connFilled = null; renderSelects(); renderConnection(); });
  $('scenSel').addEventListener('change', (e) => { S.sel.scen = e.target.value; S.sig.wl = null; S.sig.g = null; setDefaults(); renderSelects(); renderScenario(); });
  $('teleSel').addEventListener('change', (e) => { S.sel.tele = e.target.value; S.tele.built = null; renderSelects(); pollTelemetry(); });
  $('teleGroups').addEventListener('click', (e) => { const b = e.target.closest('[data-g]'); if (!b) return; S.tele.group = b.dataset.g; $('teleGroups').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b)); pollTelemetry(); });

  // add servers
  const syncAddHint = () => {
    const n = Number($('addCount').value) || 1;
    $('addHint').textContent = n > 1 ? `Numbers are appended after the prefix: ${$('addName').value || 'sim-lmid-'}01, ${$('addName').value || 'sim-lmid-'}02…` : 'A single server uses this name exactly. Names must be unique.';
  };
  document.querySelectorAll('[data-step]').forEach((b) => b.addEventListener('click', () => { const i = $('addCount'); i.value = Math.max(1, Math.min(50, (Number(i.value) || 1) + Number(b.dataset.step))); syncAddHint(); }));
  $('addCount').addEventListener('input', syncAddHint); $('addName').addEventListener('input', syncAddHint);
  $('addForm').addEventListener('submit', async (e) => {
    e.preventDefault(); const count = Math.max(1, Math.min(50, Number($('addCount').value) || 1)); const name = $('addName').value.trim();
    const btn = $('addBtn'); btn.disabled = true;
    const body = { count, register: $('addRegister').checked, ...(count === 1 ? { hostname: name } : { prefix: name }) };
    const d = await act(() => api('/api/servers', 'POST', body));
    btn.disabled = false;
    if (d) {
      const made = d.created.length, errs = Object.keys(d.errors || {}).length;
      toast(`${made} server${made === 1 ? '' : 's'} added${$('addRegister').checked ? ' and registered with the console' : ''}${errs ? `. ${errs} failed.` : '.'}`);
      if (made) { S.picked = d.created[d.created.length - 1]; S.sel.conn = S.sel.tele = S.picked; if (S.sel.scen !== ALL) S.sel.scen = S.picked; S.connFilled = null; S.tele.built = null; S.sig.wl = null; S.sig.g = null; render(); pollTelemetry(); }
    }
  });

  // fleet bulk + per-card actions
  document.querySelectorAll('[data-bulk]').forEach((b) => b.addEventListener('click', async () => {
    const a = b.dataset.bulk; b.disabled = true;
    await act(() => api(`/api/fleet/${a}`, 'POST', {}), (d) => `${d.affected} server${d.affected === 1 ? '' : 's'}: ${({ connect: 'connected', disconnect: 'disconnected', play: 'running', pause: 'paused', step: 'stepped 15 min', stop: 'reset', connect_play: 'connected and running' })[a]}.`);
    b.disabled = S.nodes.length === 0;
  }));
  $('fleetGrid').addEventListener('click', async (e) => {
    const b = e.target.closest('[data-a]'); if (!b || b.tagName === 'SELECT') return;
    const id = b.closest('.node').dataset.id, n = node(id); if (!n) return; const a = b.dataset.a;
    if (a === 'focus') { S.picked = id; S.sel.conn = S.sel.tele = id; S.sel.scen = id; S.connFilled = null; S.tele.built = null; S.sig.wl = null; S.sig.g = null; setDefaults(); render(); pollTelemetry(); toast(`${n.hostname} is now selected in Connection, Scenarios and Telemetry.`); $('connection').scrollIntoView({ behavior: reduce ? 'auto' : 'smooth', block: 'start' }); return; }
    if (a === 'link') await act(() => api(`/api/servers/${id}/${n.connected ? 'disconnect' : 'connect'}`, 'POST'));
    else if (a === 'play') await act(() => api(`/api/servers/${id}/clock/${n.playing ? 'pause' : 'play'}`, 'POST'));
    else if (a === 'step') await act(() => api(`/api/servers/${id}/clock/step`, 'POST'));
    else if (a === 'reset') await act(() => api(`/api/servers/${id}/clock/stop`, 'POST'), `${n.hostname} reset to Day 1.`);
  });
  $('fleetGrid').addEventListener('change', (e) => { const s = e.target.closest('[data-a="speed"]'); if (s) act(() => api(`/api/servers/${s.closest('.node').dataset.id}/config`, 'POST', { speed: Number(s.value) })); });

  // connection
  $('connForm').addEventListener('submit', (e) => { e.preventDefault(); const n = node(S.sel.conn); if (n) act(() => api(`/api/servers/${n.id}/config`, 'POST', connBody()), 'Settings saved.').then(() => { S.connFilled = null; }); });
  $('cConnect').addEventListener('click', async () => { const n = node(S.sel.conn); if (!n) return; const ok = await act(() => api(`/api/servers/${n.id}/config`, 'POST', connBody())); if (ok) await act(() => api(`/api/servers/${n.id}/connect`, 'POST'), `${n.hostname} connected.`); });
  $('cDisconnect').addEventListener('click', () => { const n = node(S.sel.conn); if (n) act(() => api(`/api/servers/${n.id}/disconnect`, 'POST'), `${n.hostname} disconnected.`); });
  $('regBtn').addEventListener('click', async () => { const n = node(S.sel.conn); if (!n) return; const d = await act(() => api(`/api/servers/${n.id}/register`, 'POST'), `${n.hostname} registered. Token filled in.`); if (d) { S.connFilled = null; renderConnection(); } });
  $('cRemove').addEventListener('click', async () => {
    const n = node(S.sel.conn); if (!n) return;
    if (!confirm(`Remove ${n.hostname} from the simulator?${n.console_id ? '\n\nPress OK to also remove it from the fleet console, or Cancel to keep everything.' : ''}`)) return;
    await act(() => api(`/api/servers/${n.id}?console=${n.console_id ? 'true' : 'false'}`, 'DELETE'), `${n.hostname} removed.`); S.connFilled = null;
  });

  // scenarios
  $('intensity').addEventListener('input', () => { $('intensityLabel').textContent = `${$('intensity').value}%`; });
  ['startDay', 'startHour', 'endDay', 'endHour', 'faultKind', 'shutdownAfter', 'rampHours', 'rampOutHours'].forEach((id) => $(id).addEventListener('input', updatePreview));
  let prevKind = null;
  $('faultKind').addEventListener('change', () => { const k = $('faultKind').value; if (k === 'shutdown_precursor') { $('shutdownAfter').checked = true; $('shutdownAfter').disabled = true; } else { $('shutdownAfter').disabled = false; if (prevKind === 'shutdown_precursor') $('shutdownAfter').checked = false; } prevKind = k; updatePreview(); });
  const scheduleBody = () => ({ kind: $('faultKind').value, start_day: +$('startDay').value, start_hour: +$('startHour').value, end_day: +$('endDay').value, end_hour: +$('endHour').value,
    peak: +$('intensity').value / 100, ramp_hours: +$('rampHours').value, ramp_out_hours: +$('rampOutHours').value, shutdown_after: $('shutdownAfter').checked || $('faultKind').value === 'shutdown_precursor' });
  const scope = () => (S.sel.scen === ALL ? null : [S.sel.scen]);
  $('scheduleForm').addEventListener('submit', (e) => {
    e.preventDefault(); const t = targets(); if (!t.length) return;
    const body = scheduleBody(), pre = body.shutdown_after;
    act(() => (S.sel.scen === ALL ? api('/api/fleet/schedule', 'POST', body) : api(`/api/servers/${S.sel.scen}/schedule`, 'POST', body)),
      pre ? 'Added. It powers off only when the simulated clock reaches the end time.' : 'Fault window added. It stays pending until its start time.').then(updatePreview);
  });
  $('injectBtn').addEventListener('click', () => {
    const kind = $('faultKind').value === 'shutdown_precursor' ? 'combined' : $('faultKind').value, peak = +$('intensity').value / 100;
    act(() => (S.sel.scen === ALL ? api('/api/fleet/inject', 'POST', { kind, peak }) : api(`/api/servers/${S.sel.scen}/inject`, 'POST', { kind, peak })), 'Fault injected into the next telemetry sample.');
  });
  $('clearSchedulesBtn').addEventListener('click', () => act(() => (S.sel.scen === ALL ? api('/api/fleet/schedule', 'DELETE', {}) : api(`/api/servers/${S.sel.scen}/schedule`, 'DELETE')), (d) => `Removed ${d.cleared_windows || 0} window(s). Use Reset to clear telemetry already generated.`));
  $('windowList').addEventListener('click', (e) => { const b = e.target.closest('[data-remove]'); if (b) act(() => api(`/api/servers/${b.dataset.node}/schedule/${b.dataset.remove}`, 'DELETE'), 'Fault window removed.'); });

  // theme, header, spotlight, section highlight
  const root = document.documentElement;
  try { const t = localStorage.getItem('nocktal-theme'); if (t === 'light' || t === 'dark') root.dataset.theme = t; } catch { /* blocked */ }
  $('themeBtn').addEventListener('click', () => { const cur = root.dataset.theme || (matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark'); const next = cur === 'light' ? 'dark' : 'light'; root.dataset.theme = next; try { localStorage.setItem('nocktal-theme', next); } catch { /* ignore */ } });
  const top = $('top'); const onScroll = () => top.classList.toggle('stuck', scrollY > 8); addEventListener('scroll', onScroll, { passive: true }); onScroll();
  document.addEventListener('pointermove', (e) => { const p = e.target.closest && e.target.closest('.panel'); if (!p) return; const r = p.getBoundingClientRect(); p.style.setProperty('--mx', `${e.clientX - r.left}px`); p.style.setProperty('--my', `${e.clientY - r.top}px`); }, { passive: true });
  if ('IntersectionObserver' in window) {
    const links = [...document.querySelectorAll('.jump a')];
    const io = new IntersectionObserver((es) => es.forEach((en) => { if (en.isIntersecting) links.forEach((a) => a.classList.toggle('on', a.getAttribute('href') === `#${en.target.id}`)); }), { rootMargin: '-35% 0px -55% 0px' });
    ['fleet', 'connection', 'scenarios', 'telemetry'].forEach((id) => io.observe($(id)));
  }
  let rz; addEventListener('resize', () => { clearTimeout(rz); rz = setTimeout(() => { S.sig.g = null; if (S.data) renderScenario(); }, 150); });

  // ── boot ─────────────────────────────────────────────────────────────────
  async function refresh() { try { apply(await api('/api/state')); } catch (e) { /* keep last view */ } }
  (async () => {
    try {
      const d = await api('/api/state');
      $('faultKind').innerHTML = d.fault_kinds.map((k) => `<option value="${esc(k)}">${esc(nice(k))}${k === 'shutdown_precursor' ? ' (powers off the host)' : ''}</option>`).join('');
      prevKind = $('faultKind').value;
      try { $('consoleLink').href = d.default_address.replace(/^ws/, 'http').replace(/\/ws\/agent.*$/, '/'); } catch { /* ignore */ }
      apply(d); syncAddHint(); pollTelemetry();
    } catch (e) { toast(e.message); }
    setInterval(refresh, 900); setInterval(pollTelemetry, 1000);
  })();
})();
