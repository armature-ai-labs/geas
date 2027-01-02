// Geas: one app to set up, teach, run and connect robots (built from Armature Studio). Preact + htm, no build step.
// The page is served by the local service (service/, in Rust) on 127.0.0.1. In the desktop app the
// Tauri shell adds window.__TAURI__. A duck's screens are in duckctl.js; what they do not have yet opens in a window.
import { html, render, useState, useEffect, useRef, useCallback } from './vendor/preact-htm.module.js';
import { isGeasRoute, geasRoute, geasLeave } from './geas.js';
import { Operate } from './operate.js';
import { DuckControl, DuckGate, DuckStop, DuckWalks, useDuckLive } from './duckctl.js';
import { DuckElectronics } from './electronics.js';
import { BuildPage, buildState, useBuild } from './build.js';

const tauri = window.__TAURI__?.core;
const inApp = !!tauri;

async function api(path, body, method) {
  const opts = { method: method || (body === undefined ? 'GET' : 'POST'), headers: { Accept: 'application/json' } };
  if (body !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
  try {
    const r = await fetch(path, opts);
    const data = await r.json().catch(() => ({}));
    return r.ok ? data : { ok: false, error: data.error || `HTTP ${r.status}` };
  } catch (e) {
    return { ok: false, error: 'The app\'s service is not answering' };
  }
}

const useRoute = () => {
  const get = () => (location.hash || '#/').slice(1) || '/';
  const [route, set] = useState(get());
  useEffect(() => { const on = () => set(get()); addEventListener('hashchange', on); return () => removeEventListener('hashchange', on); }, []);
  return route;
};

const Logo = ({ size = 28 }) => html`<img src="icon.svg" width=${size} height=${size} alt="" />`;

const time = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

// ---------- Stopping ----------
// Each device has its own Stop on its card and page. Stopping everything at once (Esc, the small "Stop all" in the top
// bar, the app menu) is there for when several devices are connected; with nothing connected there is nothing to stop.
async function stopAll(source) {
  if (tauri) {
    try { return await tauri.invoke('stop_all', { source }); } catch (e) { /* fall through to the service */ }
  }
  return api('/api/estop', { source });
}

// Ducks whose Studio is open in a window of this app: the ones the app can stop. Always none in a browser.
function useOpenDucks() {
  const [ids, setIds] = useState([]);
  const refresh = useCallback(async () => {
    if (!tauri) return;
    try {
      const next = (await tauri.invoke('open_ducks')).slice().sort();
      setIds((cur) => (cur.join() === next.join() ? cur : next));
    } catch { /* not in the app */ }
  }, []);
  useEffect(() => { refresh(); const t = setInterval(refresh, 1500); return () => clearInterval(t); }, [refresh]);
  return [ids, refresh];
}

async function stopDuck(duck) {
  let r;
  try { r = await tauri.invoke('stop_duck', { id: duck.id }); } catch (e) { r = { ok: false, result: String(e) }; }
  await api('/api/logs', { message: `E-STOP for ${duck.nickname}: ${r.result}`, level: r.ok ? 'warn' : 'error', device: duck.nickname, source: 'stop' });
  return r;
}

// ---------- Versions and updates ----------
const CHANNEL = { release: 'Release', 'pre-release': 'Pre-release', development: 'Development build' };

function openRelease(update, releasesUrl) {
  const tag = update?.tag || null;
  if (tauri) return tauri.invoke('open_releases', { tag }).catch(() => {});
  window.open(update?.url || releasesUrl || 'https://github.com/armature-ai-labs/geas/releases', '_blank', 'noopener');
  return undefined;
}

function shortDate(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
}

// Release notes are CHANGELOG markdown: ### headings, "- " bullets (wrapped lines continue them), `code`.
function Notes({ text }) {
  if (!text) return null;
  const inline = (t) => t.replace(/\*\*/g, '').split(/(`[^`]+`)/).map((p) => (p.startsWith('`') && p.endsWith('`') ? html`<code>${p.slice(1, -1)}</code>` : p));
  const blocks = [];
  for (const raw of text.split('\n')) {
    const line = raw.trimEnd();
    if (!line.trim()) { blocks.push({ kind: 'gap' }); continue; }
    if (line.startsWith('### ')) blocks.push({ kind: 'h', text: line.slice(4) });
    else if (/^\s*[-*] /.test(line)) blocks.push({ kind: 'li', text: line.replace(/^\s*[-*] /, '') });
    else if (/^\s+/.test(line) && blocks.length && blocks[blocks.length - 1].kind === 'li') blocks[blocks.length - 1].text += ` ${line.trim()}`;
    else blocks.push({ kind: 'p', text: line });
  }
  const out = [];
  let list = null;
  for (const b of blocks) {
    if (b.kind === 'li') { (list ||= []).push(html`<li>${inline(b.text)}</li>`); continue; }
    if (list) { out.push(html`<ul>${list}</ul>`); list = null; }
    if (b.kind === 'h') out.push(html`<h3>${b.text}</h3>`);
    if (b.kind === 'p') out.push(html`<p>${inline(b.text)}</p>`);
  }
  if (list) out.push(html`<ul>${list}</ul>`);
  return html`<div class="notes">${out}</div>`;
}

function UpdateBanner({ update, about }) {
  if (!update?.available) return null;
  const l = update.latest;
  return html`<section class="panel update" role="status">
    <div class="row"><div class="grow"><h2>Geas ${l.version} is available</h2>
      <p class="muted" style="margin:0">You have ${about?.version || update.current}. ${l.prerelease ? 'It is a pre-release. ' : ''}Released ${shortDate(l.published)}.</p></div>
      <a class="btn" href="#/settings">What's new</a>
      <button type="button" class="btn primary" onClick=${() => openRelease(l, about?.releases_url)}>Download</button></div></section>`;
}

function useEvents(onEvent) {
  const ref = useRef(onEvent);
  ref.current = onEvent;
  useEffect(() => {
    let ws, timer, dead = false;
    const open = () => {
      ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/events`);
      ws.onmessage = (m) => { try { ref.current(JSON.parse(m.data)); } catch { /* ignore */ } };
      ws.onclose = () => { if (!dead) timer = setTimeout(open, 1500); ref.current({ type: 'down' }); };
    };
    open();
    return () => { dead = true; clearTimeout(timer); ws && ws.close(); };
  }, []);
}

function TopBar({ crumb, estop, live, connected }) {
  const press = () => stopAll('button');
  return html`<header class="top">
    <a class="brand" href="#/"><${Logo} /><b>Geas</b></a>
    <span class="crumb">/ ${crumb}</span>
    <span class="grow"></span>
    <span class="mono muted">${live ? 'Service connected' : 'Service not answering'}</span>
    ${connected >= 2 || estop?.latched ? html`<button type="button" class="stopall" aria-pressed=${estop?.latched ? 'true' : 'false'} onClick=${press}
      aria-label=${`Stop all ${connected} connected devices (Esc)`} data-armature-id="studio.stop_all"><i></i>Stop all<small>Esc</small></button>` : null}
  </header>`;
}

function Latched({ estop }) {
  if (!estop?.latched) return null;
  const reset = async () => { await api('/api/estop/reset', {}); if (tauri) tauri.invoke('arms_release').catch(() => {}); };
  const res = estop.results || [];
  return html`<div class="latched" role="alert">
    <b>All hardware is stopped.</b>
    <span>${res.map((r) => `${r.name}: ${r.result}`).join(' · ')}</span>
    <span class="grow"></span>
    <button type="button" class="btn" onClick=${reset} data-armature-id="studio.stop_all.reset">Reset when safe</button>
  </div>`;
}

function Rail({ route, devices, about, update, arms, build }) {
  const cur = (p) => (route === p ? 'page' : undefined);
  const ducks = devices?.ducks || [];
  return html`<nav class="rail" aria-label="Main">
    <a href="#/" aria-current=${cur('/')}>Home</a>
    <div class="h">Robots</div>
    ${ducks.length ? html`<div class="grp">microDuck</div>` : null}
    ${ducks.map((d) => html`<a href=${`#/duck/${d.id}`} aria-current=${route.split('/').slice(0, 3).join('/') === `/duck/${d.id}` ? 'page' : undefined}>
      <span class="dot ${d._ok === true ? 'ok' : d._ok === false ? 'bad' : ''}"></span>
      <span class="two"><span>${d.nickname}</span><small>Network · ${d.host}</small></span></a>`)}
    ${arms.arms.length ? html`<div class="grp">SO-101</div>` : null}
    ${arms.arms.map((a) => html`<a href=${`#/arm/${encodeURIComponent(a.id)}`} aria-current=${cur(`/arm/${encodeURIComponent(a.id)}`)}>
      <span class="dot ${a.connected ? 'ok' : 'bad'}"></span>
      <span class="two"><span>${a.nickname}</span><small>${roleName(a.role)}${a.sim ? ' · simulated' : ''}</small></span></a>`)}
    ${buildState(build) ? html`<div class="grp">Building</div><a href="#/build" aria-current=${route === '/build' || route.startsWith('/build/') ? 'page' : undefined}>
      <span class="dot ${build.next ? 'busy' : 'ok'}"></span><span class="two"><span>My duck</span><small>${buildState(build)}</small></span></a>` : null}
    <a class="add" href="#/add" aria-current=${cur('/add')}>+ Add or build</a>
    <div class="h">Teach</div>
    <a href="#/new" aria-current=${cur('/new')}>Train</a>
    <a href="#/runs" aria-current=${route === '/runs' || route.startsWith('/run/') ? 'page' : undefined}>Runs</a>
    <div class="h">Run</div>
    <a href="#/operate" aria-current=${cur('/operate')}>Operate</a>
    <a href="#/serve" aria-current=${cur('/serve')} style="justify-content:space-between;align-items:center">Serve<span class="dot ok" id="servedot" hidden aria-label="serving"></span></a>
    <a href="#/deploy" aria-current=${route.startsWith('/deploy') ? 'page' : undefined}>Deploy to the duck</a>
    <a href="#/models" aria-current=${cur('/models')}>Models</a>
    <span class="grow" style="min-height:24px"></span>
    <a href="#/logs" aria-current=${cur('/logs')}>Logs & debug</a>
    <a href="#/settings" aria-current=${cur('/settings')}>Settings</a>
    <a class="ver" href="#/settings" title="About this version" aria-label=${`Version ${about?.version || ''}${update?.available ? `, ${update.latest.version} is available` : ''}`}>
      <span>v${about?.version || '…'}${about && about.channel !== 'release' && !about.version.includes('-') ? html` <small>${about.channel === 'development' ? 'dev' : 'pre'}</small>` : null}</span>
      ${update?.available ? html`<span class="upd">${update.latest.version} available</span>` : null}</a>
  </nav>`;
}

// ---------- Train, Runs, Deploy and Serve (ui/geas.js) ----------
// Those views draw their own HTML into a <div id="view"> that Preact never touches.
function GeasView({ route }) {
  const ref = useRef(null);
  useEffect(() => {
    if (ref.current && !document.getElementById('view')) {
      const v = document.createElement('div');
      v.id = 'view';
      v.setAttribute('aria-live', 'polite');
      ref.current.appendChild(v);
    }
    geasRoute();
  }, [route]);
  useEffect(() => () => geasLeave(), []);
  return html`<main class="geas" ref=${ref}></main>`;
}

// ---------- SO-101 arms (app/src-tauri/src/arms.rs) ----------
// The arms are driven from the desktop app (Rust): found on USB by their adapter's serial number, one worker each.
function useArms(ms = 200) {
  const [st, set] = useState({ arms: [], latched: false });
  useEffect(() => {
    if (!tauri) return undefined;
    let live = true;
    const tick = async () => { try { const r = await tauri.invoke('arms_list'); if (live) set(r); } catch { /* not in the app */ } };
    tick();
    const t = setInterval(tick, ms);
    return () => { live = false; clearInterval(t); };
  }, [ms]);
  return st;
}
const JOINT_NAMES = ['Shoulder pan', 'Shoulder lift', 'Elbow flex', 'Wrist flex', 'Wrist roll', 'Gripper'];
// Before calibration: ticks (0..4095, 2048 = the middle of the turn) as degrees from the middle.
const deg = (t) => (t == null ? '—' : `${(((t - 2048) * 360) / 4096).toFixed(1)}°`);
const JOINT_IDS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper'];
const num = (v, d, unit) => (v == null ? '—' : `${v.toFixed(d)}${unit}`);
const roleName = (r) => (r === 'leader' ? 'Leader' : r === 'follower' ? 'Follower' : 'No role yet');

function ArmCard({ arm }) {
  return html`<section class="panel">
    <div class="row"><div class="grow"><h2>${arm.nickname}</h2><div class="muted">SO-101 · ${roleName(arm.role)}${arm.sim ? ' · simulated' : ''}</div></div>
      <span class="chip ${arm.connected ? 'ok' : 'bad'}">${arm.connected ? 'Connected' : 'Not answering'}</span></div>
    <div class="row"><span class="chip">${arm.lowering ? 'Coming down' : arm.torque ? 'Torque on' : 'Torque off'}</span><span class="chip mono">${arm.sim ? 'no USB' : arm.port}</span></div>
    <div class="row"><a class="btn primary" href=${`#/arm/${encodeURIComponent(arm.id)}`}>Open</a></div>
  </section>`;
}

function FindArms() {
  const [res, setRes] = useState(null);
  const [busy, setBusy] = useState(false);
  const find = async () => {
    setBusy(true);
    try { setRes(await tauri.invoke('arms_scan')); } catch (e) { setRes({ error: String(e) }); }
    setBusy(false);
  };
  if (!tauri) return html`<section class="panel"><h2>Arms are found by the desktop app</h2><p class="muted" style="margin:0">Open the Geas app on the computer the arms are plugged into.</p></section>`;
  return html`<section class="panel"><h2>Find SO-101 arms on USB</h2>
    <p class="muted" style="margin:0">Plug each arm's USB adapter into this computer and switch on its power supply. Geas looks on the USB ports that have a servo adapter and asks each servo for its ID. Nothing moves, and torque stays off.</p>
    <div class="row"><button type="button" class="btn primary" disabled=${busy} onClick=${find}>${busy ? 'Looking…' : 'Find arms'}</button></div>
    ${res?.error ? html`<div class="msg bad" role="status">${res.error}</div>` : null}
    ${res && !res.error ? html`<div class="msg ok" role="status">${res.found.length ? res.found.map((f) => html`<div><span class="mono">${f.port}</span>: ${f.result}</div>`) : 'No new USB serial ports. Arms already found are listed under Robots.'}</div>` : null}
    ${res?.arms?.length ? html`<div class="row">${res.arms.map((a) => html`<a class="btn" href=${`#/arm/${encodeURIComponent(a.id)}`}>${a.nickname}</a>`)}</div>` : null}
  </section>`;
}

function ArmPage({ id, arms }) {
  const arm = arms.arms.find((a) => a.id === id);
  const [msg, setMsg] = useState(null);
  const [nick, setNick] = useState('');
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (arm) setNick(arm.nickname); }, [arm?.id]);
  // The "stop again to cut the power" message must not outlive the lowering.
  const wasLowering = useRef(false);
  useEffect(() => {
    if (wasLowering.current && arm && !arm.lowering && !arm.torque) setMsg((m) => (m && !m.ok ? m : { ok: true, t: 'Stopped. Torque is off.' }));
    wasLowering.current = !!arm?.lowering;
  }, [arm?.lowering, arm?.torque]);
  if (!arm) return html`<main><h1>Not found</h1><p class="lede">This arm is not connected. Plug it in, then use Add hardware to find it.</p><a href="#/add">Add hardware</a></main>`;
  const run = async (cmd, args, ok) => {
    try { const r = await tauri.invoke(cmd, { id: arm.id, ...args }); setMsg({ ok: true, t: typeof ok === 'function' ? ok(r) : ok }); } catch (e) { setMsg({ ok: false, t: String(e) }); }
  };
  const nudge = async (joint, d) => {
    setBusy(true);
    await run('arm_nudge', { joint, deg: d }, (r) => `${JOINT_NAMES[joint]}: asked for ${d}°, moved ${r.moved_deg.toFixed(1)}°, came back within ${r.came_back_within_deg.toFixed(1)}°. The most any other joint moved was ${r.largest_other_joint_deg.toFixed(1)}°.`);
    setBusy(false);
  };
  const measure = (joints) => run('arm_measure', { joints }, (r) => {
    const bad = Object.values(r).filter((f) => f.problem).length;
    return bad ? `Measured. ${bad === 1 ? 'One joint needs' : `${bad} joints need`} a look: see the table.` : 'Measured. The numbers are kept with this arm.';
  });
  const cal = arm.calibrating;
  const ms = arm.measuring;
  return html`<main>
    <div class="row" style="align-items:flex-end"><div class="grow">
      <div class="mono muted">SO-101 · ${roleName(arm.role)} · ${arm.sim ? 'simulated' : arm.port}</div>
      <h1>${arm.nickname}</h1></div>
      <span class="chip ${arm.connected ? 'ok' : 'bad'}">${arm.connected ? `Connected · ${Math.round(arm.hz)} Hz` : 'Not answering'}</span>
      ${arm.torque ? html`<button type="button" class="btn estop" onClick=${() => run('arm_lower', {}, (r) => `Stopped: ${r}.`)}><i></i>${arm.lowering ? 'Cut power now' : 'Stop'}</button>` : null}
    </div>
    <div class="row"><span class="chip ok">Control</span><span class="chip ${arm.calibrated ? 'ok' : ''}">${arm.calibrated ? 'Calibrated' : 'Not calibrated'}</span><span class="chip">Teleop · next</span><span class="chip">Teach · next</span></div>
    ${arm.error ? html`<div class="msg bad" role="status">${arm.error}</div>` : null}
    ${arms.latched ? html`<div class="msg bad" role="status">Stop all is on. Reset it in the banner above before torque can come back on.</div>` : null}
    ${msg ? html`<div class="msg ${msg.ok ? 'ok' : 'bad'}" role="status" style="white-space:pre-line">${msg.t}</div>` : null}
    <section class="panel"><h2>Joints</h2>
      <table class="t"><thead><tr><th scope="col" style="width:28%">Joint</th><th scope="col">Position</th><th scope="col">Raw</th><th scope="col">Volts</th><th scope="col">Heat</th><th scope="col">Load</th></tr></thead>
      <tbody>${JOINT_NAMES.map((n, i) => html`<tr><th scope="row" style="font-weight:400">${n}</th><td class="mono">${arm.angles ? num(arm.angles[i], 1, '°') : deg(arm.joints[i])}</td><td class="mono muted">${arm.joints[i] ?? '—'}</td>
        <td class="mono">${num(arm.vitals[i]?.volts, 1, ' V')}</td><td class="mono">${num(arm.vitals[i]?.celsius, 0, ' °C')}</td><td class="mono">${num(arm.vitals[i]?.load, 0, '%')}</td></tr>`)}</tbody></table>
      <p class="muted" style="margin:0">${arm.calibrated ? 'Joint angles, zero as in the SO-101 design.' : 'Degrees from the middle of each servo\'s turn. After calibration they become joint angles.'}</p></section>
    <section class="panel"><h2>Calibrate</h2>
      ${cal ? html`<p style="margin:0">Move every joint by hand, slowly, from one end to the other, the gripper too. Each bar fills as its travel is covered.</p>
        <table class="t"><tbody>${JOINT_NAMES.map((n, i) => html`<tr><th scope="row" style="font-weight:400;width:28%">${n}</th>
          <td><progress max="1" value=${Math.min(1, cal[i])} aria-label=${`${n} travel covered`} style="width:100%;accent-color:currentColor"></progress></td><td class="mono" style="width:16%">${Math.round(cal[i] * 100)}%</td></tr>`)}</tbody></table>
        <div class="row"><button type="button" class="btn primary" onClick=${() => run('arm_calibrate', { step: 'finish' }, 'Calibrated. Saved with this arm on this computer; nothing was written to the servos.')}>Finish</button>
          <button type="button" class="btn" onClick=${() => run('arm_calibrate', { step: 'cancel' }, 'Calibration cancelled.')}>Cancel</button></div>`
      : html`<p class="muted" style="margin:0">${arm.calibrated ? 'Geas knows where each joint\'s ends are and stays inside them. Calibrate again after changing a servo or a horn.' : 'Show Geas where each joint\'s ends are by moving the arm by hand. It will not move by itself until this is done.'} Nothing is written to the servos.</p>
        <div class="row"><button type="button" class="btn" disabled=${arm.torque || !arm.connected} onClick=${() => run('arm_calibrate', { step: 'start' }, 'Move every joint from end to end.')}>${arm.calibrated ? 'Calibrate again' : 'Start calibrating'}</button>${arm.torque ? html`<span class="muted">Stop the arm first.</span>` : null}</div>`}</section>
    <section class="panel"><h2>Torque</h2>
      <p class="muted" style="margin:0">${arm.lowering ? 'Coming down slowly under its own weight. Torque goes off when it stops moving.' : arm.torque ? 'Torque is on: the arm holds its pose. Stop lets it come down slowly, then turns torque off. Cut power turns torque off at once, and the arm drops.' : 'Torque is off: the arm moves freely by hand. Torque on makes it hold where it is now.'}</p>
      <div class="row">${arm.torque
        ? html`${arm.lowering ? null : html`<button type="button" class="btn estop" onClick=${() => run('arm_lower', {}, (r) => `Stopped: ${r}.`)}><i></i>Stop</button>`}<button type="button" class="btn" onClick=${() => run('arm_torque', { on: false }, 'Power cut: torque is off.')}>Cut power now</button>`
        : html`<button type="button" class="btn" disabled=${arms.latched || !arm.connected || !!cal} onClick=${() => run('arm_torque', { on: true }, 'Torque on: holding this pose.')}>Torque on (hold this pose)</button>`}</div></section>
    ${arm.torque && arm.calibrated && !arm.lowering ? html`<section class="panel"><h2>Test move</h2>
      <p class="muted" style="margin:0">Moves one joint 5° slowly and back, and says what the servos measured. Keep clear of the arm and keep its power switch in reach.</p>
      <div class="row">${[5, 4, 3, 0].map((j) => html`<button type="button" class="btn" disabled=${busy || arms.latched || !!ms} onClick=${() => nudge(j, 5)}>${JOINT_NAMES[j]}</button>`)}</div></section>` : null}
    ${arm.calibrated ? html`<section class="panel"><h2>Measure</h2>
      <p class="muted" style="margin:0">Finds how this arm's own servos stick, lag and sag, so a simulation of it can behave the same. Each joint swings 12° to either side, slowly, for about half a minute.</p>
      ${ms ? html`<div class="row" style="flex-wrap:nowrap"><span style="white-space:nowrap">${JOINT_NAMES[JOINT_IDS.indexOf(ms[0])]}</span>
          <progress max="1" value=${ms[1]} aria-label="Measuring" style="flex:1;accent-color:currentColor"></progress><span class="mono">${Math.round(ms[1] * 100)}%</span></div>
          <p class="muted" style="margin:0">Do not touch the arm or the table. Stop ends it.</p>`
        : arm.torque && !arm.lowering ? html`<p style="margin:0">First hold the arm half way out with the gripper at least 10 cm above the table, half open and empty, and nothing in reach.</p>
          <div class="row"><button type="button" class="btn" disabled=${arms.latched || busy} onClick=${() => measure([4])}>Wrist roll only</button>
            <button type="button" class="btn" disabled=${arms.latched || busy} onClick=${() => measure([4, 3, 5, 0, 2, 1])}>All joints, 3 min</button></div>`
        : html`<p style="margin:0">To measure, hold the arm half way out and turn torque on.</p>`}
      ${Object.keys(arm.servos).length ? html`<table class="t"><thead><tr><th scope="col" style="width:28%">Joint</th><th scope="col">Sticks</th><th scope="col">Lags</th><th scope="col">Error, perfect servo</th><th scope="col">Error, this model</th></tr></thead>
        <tbody>${JOINT_IDS.map((id, i) => { const f = arm.servos[id]; return f ? html`<tr><th scope="row" style="font-weight:400">${JOINT_NAMES[i]}</th>
          ${f.problem ? html`<td colspan="4">Not used: ${f.problem}.</td>` : html`<td class="mono">${Math.max(...f.stick_deg).toFixed(2)}°</td><td class="mono">${Math.round(f.params.delay * 1000)} ms</td><td class="mono">${f.ideal_error_deg.toFixed(2)}°</td><td class="mono">${f.error_deg.toFixed(2)}°</td>`}</tr>` : null; })}</tbody></table>
        <p class="muted" style="margin:0">Sticks: how far the goal gets ahead before the joint moves. Errors are on a sweep the model was not fitted to.</p>` : null}</section>` : null}
    <section class="panel"><h2>Name and role</h2>
      <form class="row" onSubmit=${(e) => { e.preventDefault(); run('arm_rename', { nickname: nick }, 'Saved. The name stays with this arm on any USB port.'); }}>
        <div class="field"><label for="armnick">Nickname</label><input id="armnick" type="text" maxlength="40" value=${nick} onInput=${(e) => setNick(e.target.value)} /></div>
        <button class="btn" type="submit">Save name</button></form>
      <div class="row" role="group" aria-label="Role">
        ${['leader', 'follower'].map((r) => html`<button type="button" class="btn" aria-pressed=${arm.role === r ? 'true' : 'false'} onClick=${() => run('arm_role', { role: r }, `Now the ${r}.`)}>${roleName(r)}</button>`)}</div>
      <p class="muted" style="margin:0">The leader is the arm you move by hand; the follower copies it. Known by its USB adapter: <span class="mono">${arm.id}</span></p></section>
  </main>`;
}

// ---------- Pages ----------
function Home({ devices, openIds, about, update, arms }) {
  const ducks = devices?.ducks || [];
  return html`<main>
    <${UpdateBanner} update=${update} about=${about} />
    <div class="row" style="align-items:flex-end">
      <div class="grow"><h1>Your hardware</h1>
        <p class="lede">Every robot and arm this computer can reach, and where each one is in its setup.</p></div>
      <a class="btn" href="#/add">+ Add hardware</a>
    </div>
    ${ducks.length === 0 && arms.arms.length === 0 ? html`<section class="panel"><h2>Nothing added yet</h2>
      <p class="muted" style="margin:0">Start with Add hardware. Geas finds it, checks it, and walks you through setup. Nothing moves until you press a button that says so.</p>
      <div class="row"><a class="btn primary" href="#/add">Add hardware</a><a class="btn" href="#/build">Build a duck</a></div></section>` : null}
    <div class="grid">
      ${ducks.map((d) => html`<${DuckCard} duck=${d} open=${openIds.includes(d.id)} />`)}
      ${arms.arms.map((a) => html`<${ArmCard} arm=${a} />`)}
      ${arms.arms.length === 0 ? html`<section class="panel"><h2>Arms</h2>
        <p class="muted" style="margin:0">Plug in an SO-101's USB adapter, then Add hardware finds it. Piper + 7-DOF and Hiwonder SO-101 come next.</p></section>` : null}
    </div>
  </main>`;
}

function useDuckStatus(duck) {
  const [st, setSt] = useState(null);
  useEffect(() => {
    if (!duck) return undefined;
    let stop = false;
    const tick = async () => {
      const r = await api(`/api/ducks/${duck.id}/status`);
      if (!stop) { setSt({ ...(r.probe || { ok: false, why: r.error }), linked: r.linked }); duck._ok = !!r.probe?.ok; }
    };
    tick();
    const t = setInterval(tick, 10000);
    return () => { stop = true; clearInterval(t); };
  }, [duck?.id]);
  return st;
}

async function openDuck(duck) {
  const url = `http://${duck.host}:8000/`;
  if (tauri) {
    try { await tauri.invoke('open_duck', { id: duck.id, host: duck.host, name: duck.nickname }); return; } catch (e) { /* fall back */ }
  }
  window.open(url, '_blank', 'noopener');
}

function StopDuck({ duck, open }) {
  const [msg, setMsg] = useState(null);
  if (!inApp || !open) return null;
  const press = async () => { const r = await stopDuck(duck); setMsg(r.ok ? 'E-STOP sent' : r.result); };
  return html`<span class="row" style="gap:8px">${msg ? html`<span class="mono muted" role="status">${msg}</span>` : null}
    <button type="button" class="btn estop" onClick=${press} aria-label=${`E-STOP ${duck.nickname}`}
      data-armature-id=${`duck.${duck.id}.estop`}><i></i>E-STOP</button></span>`;
}

function DuckCard({ duck, open }) {
  const st = useDuckStatus(duck);
  return html`<article class="panel">
    <div class="row"><div class="grow"><h2>${duck.nickname}</h2><div class="muted">microDuck</div></div>
      <span class="chip ${st ? (st.ok ? 'ok' : 'bad') : ''}">${st ? (st.ok ? 'Answering' : 'Not answering') : 'Checking…'}</span></div>
    <div class="row"><span class="chip">${duck.host}</span>${st?.version ? html`<span class="chip" title="The duck's Studio version">Studio ${st.version}</span>` : null}${open ? html`<span class="chip ok">Its own pages are open</span>` : null}</div>
    <div class="row"><span class="grow muted">${st && !st.ok ? st.why : st?.linked ? 'Connected to Geas.' : ''}</span>
      ${st?.linked ? html`<${DuckStop} duck=${duck} api=${api} />` : html`<${StopDuck} duck=${duck} open=${open} />`}<a class="btn primary" href=${`#/duck/${duck.id}`}>Open</a></div>
  </article>`;
}

// ---------- A duck's own computer ----------
const LEVEL = { keeps_up: 'ok', so_far: '', no_policy: '', watch: 'warn', too_slow: 'bad', unknown: '' };
const minSec = (s) => (s >= 60 ? `${Math.floor(s / 60)} min${Math.round(s % 60) ? ` ${Math.round(s % 60)} s` : ''}` : `${Math.round(s)} s`);

function HeatChart({ samples, seconds }) {
  const pts = samples.filter((s) => s[3] != null);
  if (pts.length < 2) return html`<p class="muted" style="margin:0">The duck did not report its temperature.</p>`;
  const top = 90, low = 30, W = 480;
  const end = Math.max(seconds, 60);
  const x = (t) => 40 + (t / end) * 420;
  const y = (c) => 156 - ((Math.min(Math.max(c, low), top) - low) / (top - low)) * 140;
  const last = pts[pts.length - 1], max = Math.max(...pts.map((p) => p[3]));
  const marks = [0, end / 2, end];
  return html`<svg viewBox=${`0 0 ${W} 180`} class="heat" role="img" aria-label=${`Chip temperature from ${pts[0][3]} to ${last[3]} °C, highest ${max} °C`}>
    ${[30, 60, 90].map((c) => html`<line x1="40" x2="460" y1=${y(c)} y2=${y(c)} class="gl" /><text x="32" y=${y(c) + 4} text-anchor="end">${c}</text>`)}
    <line x1="40" x2="460" y1=${y(80)} y2=${y(80)} class="hot" /><text x="46" y=${y(80) - 5} class="hot-t">hot: 80 °C</text>
    <polyline points=${pts.map((p) => `${x(p[0]).toFixed(1)},${y(p[3]).toFixed(1)}`).join(' ')} class="ln" />
    <circle cx=${x(last[0])} cy=${y(last[3])} r="4" class="pt" />
    <text x=${Math.max(x(last[0]), 70)} y=${y(last[3]) + 20} text-anchor="end" class="now">${last[3].toFixed(0)} °C</text>
    ${marks.map((t, i) => html`<text x=${x(t)} y="174" text-anchor=${['start', 'middle', 'end'][i]}>${end >= 120 ? `${+(t / 60).toFixed(1)} min` : `${Math.round(t)} s`}</text>`)}
  </svg>`;
}

function CheckResult({ r, live }) {
  const s = r.summary, v = r.verdict;
  const Stat = ({ k, v: value, sub }) => html`<div class="stat"><small>${k}</small><b>${value}</b><small>${sub}</small></div>`;
  return html`
    ${live ? null : html`<section class="panel verdict ${LEVEL[v.level]}"><h2>${v.title}</h2>${v.why.map((w) => html`<p style="margin:0">${w}</p>`)}</section>`}
    ${s ? html`<div class="stats">
      <${Stat} k="Steps a second" v=${s.hz.toFixed(1)} sub=${`of ${s.target_hz}, lowest ${s.lowest_hz.toFixed(1)}`} />
      <${Stat} k="Late steps" v=${s.late} sub=${`of ${s.steps.toLocaleString('en')} in ${minSec(s.seconds)}`} />
      <${Stat} k="Hottest" v=${s.max_c == null ? 'Not reported' : `${s.max_c.toFixed(0)} °C`} sub=${s.slowed_share == null ? 'slow-down not reported' : s.slowed_share ? `slowed down ${Math.round(100 * s.slowed_share)}% of the time` : 'never slowed down'} />
      <${Stat} k="Policy running" v=${minSec(s.policy_s)} sub=${`of ${minSec(s.seconds)}`} />
    </div>
    <div class="row" style="align-items:stretch">
      <section class="panel" style="flex:3 1 380px"><h2>Heat</h2><p class="muted small" style="margin:0">Chip temperature, °C</p><${HeatChart} samples=${r.samples} seconds=${live ? r.minutes * 60 : r.samples[r.samples.length - 1][0]} /></section>
      <section class="panel" style="flex:2 1 260px"><h2>What these mean</h2>
        <p class="muted" style="margin:0">The duck reads its sensors, thinks and moves its servos in ${Math.round(1000 / s.target_hz)} ms, ${s.target_hz} times a second. A late step took longer than that.</p>
        <p class="muted" style="margin:0">Not reported by the duck yet: ${r.not_reported.join(', and ')}.</p></section>
    </div>` : null}`;
}

function DuckComputer({ duck }) {
  const [d, setD] = useState(null);
  const [err, setErr] = useState(null);
  const base = `/api/ducks/${duck.id}/computer`;
  const load = useCallback(async () => { const r = await api(base); if (r.ok) setD(r); else setErr(r.error); }, [base]);
  useEffect(() => { setD(null); setErr(null); load(); const t = setInterval(load, 2000); return () => clearInterval(t); }, [load]);
  if (!d) return html`<p class="muted">${err || 'Loading…'}</p>`;
  const start = async (minutes) => { setErr(null); const r = await api(`${base}/check`, { minutes }); if (!r.ok) setErr(r.error); load(); };
  const run = d.running, last = d.last;
  return html`<section class="panel"><h2>Can the duck's computer keep up?</h2>
      <p class="muted" style="margin:0">Geas watches the numbers the duck reports about itself. It sends the duck no commands. For a fair result, have a policy running: on its stand is fine.</p>
      ${run ? html`<div class="row"><progress max=${run.minutes * 60} value=${run.elapsed} aria-label="Check progress"></progress>
          <span class="mono">${minSec(Math.min(run.elapsed, run.minutes * 60))} of ${minSec(run.minutes * 60)}</span>
          <button type="button" class="btn" onClick=${async () => { await api(`${base}/stop`, {}); load(); }}>Stop the check</button></div>`
        : html`<div class="row"><button type="button" class="btn primary" onClick=${() => start(10)} data-armature-id="duck.check">Check for 10 minutes</button>
          <button type="button" class="btn" onClick=${() => start(1)}>Quick look, 1 minute</button></div>`}
      ${err ? html`<div class="msg bad" role="status">${err}</div>` : null}
      ${!run && last?.failed_since ? html`<div class="msg bad" role="status">The latest check did not work: ${last.failed_since} Below is the one before it.</div>` : null}
      ${!run && last?.stopped ? html`<div class="msg bad" role="status">${last.stopped}</div>` : null}</section>
    ${run ? html`<${CheckResult} r=${run} live=${true} />` : last?.summary ? html`<p class="muted small" style="margin:0">Checked ${new Date(last.at * 1000).toLocaleString([], { dateStyle: 'medium', timeStyle: 'short' })}</p><${CheckResult} r=${last} />` : null}`;
}

function DuckPage({ id, tab, devices, openIds, refreshOpen, stopped }) {
  const duck = (devices?.ducks || []).find((d) => d.id === id);
  const link = useDuckLive(duck, api);
  const [name, setName] = useState('');
  const [msg, setMsg] = useState(null);
  const confirmRemove = useRef(false);
  useEffect(() => { setName(duck?.nickname || ''); confirmRemove.current = false; setMsg(null); }, [duck?.id, duck?.nickname]);
  if (!devices) return html`<main><p class="muted">Loading…</p></main>`;
  if (!duck) return html`<main><h1>Not found</h1><a href="#/">Back to Home</a></main>`;
  const rename = async (e) => {
    e.preventDefault();
    const r = await api(`/api/ducks/${duck.id}`, { nickname: name }, 'PATCH');
    setMsg(r.ok ? { ok: true, t: 'Saved' } : { ok: false, t: r.error });
  };
  const remove = async () => {
    if (!confirmRemove.current) { confirmRemove.current = true; setMsg({ ok: false, t: 'Press Remove again to forget this duck on this computer. The duck itself is not changed.' }); return; }
    await api(`/api/ducks/${duck.id}`, undefined, 'DELETE');
    location.hash = '#/';
  };
  const { live } = link;
  const on = live?.phase === 'on';
  const at = tab || 'control';
  const Tab = ({ id, name }) => html`<a href=${`#/duck/${duck.id}${id === 'control' ? '' : `/${id}`}`} aria-current=${at === id ? 'page' : undefined}>${name}</a>`;
  const chip = on ? ['ok', 'Connected'] : live?.phase === 'password' ? ['warn', 'Needs its password'] : live?.phase === 'lost' ? ['bad', 'Not answering'] : ['', link.off ? 'Not connected' : 'Connecting…'];
  return html`<main>
    <div class="row"><div class="grow"><h1>${duck.nickname}</h1>
      <p class="lede">microDuck at ${duck.host}</p></div>
      <span class=${`chip ${chip[0]}`}>${chip[1]}</span>
      ${live?.was_on ? html`<${DuckStop} duck=${duck} api=${api} big=${true} />` : null}</div>
    <nav class="tabs" aria-label=${duck.nickname}><${Tab} id="control" name="Control" /><${Tab} id="walks" name="Walks" /><${Tab} id="electronics" name="Electronics" /><${Tab} id="computer" name="Computer" /><${Tab} id="settings" name="Settings" /></nav>
    ${at === 'settings' ? html`
      <section class="panel"><h2>Nickname</h2>
        <form class="row" onSubmit=${rename}><div class="field"><label for="nick">Shown everywhere in Geas</label>
          <input id="nick" type="text" value=${name} maxlength="40" onInput=${(e) => setName(e.target.value)} /></div>
          <button class="btn" type="submit">Save</button><button class="btn" type="button" onClick=${remove}>Remove</button></form>
        ${msg ? html`<div class="msg ${msg.ok ? 'ok' : 'bad'}" role="status">${msg.t}</div>` : null}</section>
      ${link.off ? null : html`<section class="panel"><h2>Connection</h2><p class="muted" style="margin:0">Geas stays connected until you close it, so that E-STOP works from every screen.</p>
        <div class="row"><button type="button" class="btn" onClick=${link.disconnect}>Disconnect</button></div></section>`}
      <section class="panel"><h2>Not in Geas yet</h2>
        <p class="muted" style="margin:0">Servo setup, the balance sensor, Wi-Fi, the gamepad, the chat and the duck's own logs are still on the duck's own pages. They move into Geas next, and then this goes away.</p>
        <div class="row"><button type="button" class="btn" onClick=${async () => { await openDuck(duck); refreshOpen(); }} data-armature-id="duck.open">${openIds.includes(duck.id) ? 'Show' : 'Open'} the duck's own pages</button></div></section>`
    : at === 'electronics' ? html`<${DuckElectronics} key=${duck.id} live=${live} />`
    : at === 'computer' && on ? html`<${DuckComputer} key=${duck.id} duck=${duck} />`
    : on ? (at === 'walks' ? html`<${DuckWalks} key=${duck.id} duck=${duck} live=${live} api=${api} />` : html`<${DuckControl} key=${duck.id} duck=${duck} live=${live} api=${api} stopped=${!!stopped} />`)
    : html`<${DuckGate} duck=${duck} api=${api} link=${link} />`}
  </main>`;
}

function AddHardware({ catalog }) {
  const [pick, setPick] = useState('microduck');
  const [host, setHost] = useState('duck-c4ef.local');
  const [nick, setNick] = useState('');
  const [state, setState] = useState(null);
  const kinds = catalog || [];
  const check = async (e) => {
    e.preventDefault();
    setState({ busy: true, t: `Checking ${host}…` });
    const r = await api('/api/ducks/probe', { host });
    setState(r.ok ? { ok: true, t: `${host} answers as Armature Studio.` } : { ok: false, t: r.why || r.error });
  };
  const add = async () => {
    const r = await api('/api/ducks', { host, nickname: nick || undefined });
    if (r.ok) location.hash = `#/duck/${r.duck.id}`;
    else setState({ ok: false, t: r.error });
  };
  return html`<main>
    <div><h1>Add hardware</h1><p class="lede">Pick what you have. Geas finds it and checks it before anything else. Nothing moves until you press a button that says so.</p></div>
    <section class="panel"><div class="row"><div class="grow"><h2>Still in parts?</h2><p class="muted" style="margin:0">Build a microDuck step by step: battery check, parts list, 35 steps, wiring, power test and the check before its first walk.</p></div><a class="btn" href="#/build">Build a duck</a></div></section>
    <section class="panel"><h2>What is it?</h2>
      <div class="tiles">${kinds.map((k) => html`<button type="button" class="tile" aria-pressed=${pick === k.id ? 'true' : 'false'}
        disabled=${!k.ready} onClick=${() => setPick(k.id)}><span class="two"><b>${k.name}</b><small>${k.detail}</small>
        ${!k.ready ? html`<small>${k.later ? 'Planned' : 'Next build'}</small>` : null}</span></button>`)}</div></section>
    ${pick === 'microduck' ? html`<section class="panel"><h2>Connect to the microDuck</h2>
      <p class="muted" style="margin:0">Put this computer on the same Wi-Fi as the duck, or join the duck's hotspot (then the address is 10.42.0.1).</p>
      <form class="row" onSubmit=${check}>
        <div class="field"><label for="host">Duck address</label><input id="host" type="text" value=${host} onInput=${(e) => setHost(e.target.value.trim())} spellcheck="false" /></div>
        <div class="field"><label for="nick2">Nickname (optional)</label><input id="nick2" type="text" value=${nick} maxlength="40" placeholder="microDuck" onInput=${(e) => setNick(e.target.value)} /></div>
        <button class="btn" type="submit" disabled=${state?.busy}>Check</button>
        <button class="btn primary" type="button" disabled=${!state?.ok} onClick=${add}>Add</button></form>
      ${state ? html`<div class="msg ${state.ok ? 'ok' : state.busy ? '' : 'bad'}" role="status">${state.t}</div>` : null}
      <p class="muted mono" style="margin:0">The check only reads: it never signs in to the duck or changes anything.</p></section>` : null}
    ${pick === 'so101' ? html`<${FindArms} />` : null}
  </main>`;
}

function Logs() {
  const [items, setItems] = useState([]);
  const [lvl, setLvl] = useState('all');
  const load = useCallback(async () => { const r = await api('/api/logs'); if (r.ok) setItems(r.items); }, []);
  useEffect(() => { load(); }, [load]);
  useEvents((m) => { if (m.type === 'log') setItems((xs) => [...xs.slice(-999), m.item]); });
  const shown = items.filter((i) => lvl === 'all' || i.level === lvl).slice().reverse();
  return html`<main>
    <div><h1>Logs & debug</h1><p class="lede">One timeline for Geas and every device on this computer. Each microDuck keeps its own robot logs in its Studio (Logs page).</p></div>
    <div class="row" role="group" aria-label="Filter by level">${['all', 'error', 'warn', 'info'].map((l) => html`<button type="button" class="btn" aria-pressed=${lvl === l ? 'true' : 'false'}
      style=${lvl === l ? 'background: var(--panel-2)' : ''} onClick=${() => setLvl(l)}>${l === 'all' ? 'Everything' : l === 'warn' ? 'Warnings' : l === 'error' ? 'Errors' : 'Info'}</button>`)}</div>
    <section class="panel scroll"><table class="log"><thead><tr><th>Time</th><th>Device</th><th>Source</th><th>Level</th><th>Message</th></tr></thead>
      <tbody>${shown.map((i) => html`<tr class=${i.level}><td>${time(i.t)}</td><td>${i.device}</td><td>${i.source}</td><td>${i.level}</td><td>${i.message}</td></tr>`)}</tbody></table>
      ${shown.length ? null : html`<p class="muted">Nothing yet.</p>`}</section>
  </main>`;
}

function About({ about, update, setUpdate, setAbout }) {
  const [shell, setShell] = useState(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { if (tauri) tauri.invoke('app_info').then(setShell).catch(() => {}); }, []);
  if (!about) return html`<section class="panel"><h2>About</h2><p class="muted">Loading…</p></section>`;
  const check = async () => {
    setBusy(true);
    const r = await api('/api/updates/check', {});
    setBusy(false);
    if (r.ok) setUpdate(r.update);
  };
  const toggle = async (e) => {
    const r = await api('/api/settings', { check_updates: e.target.checked }, 'PATCH');
    if (r.ok) setAbout({ ...about, settings: { check_updates: r.check_updates } });
  };
  const mismatch = shell && shell.version !== about.version;
  const l = update?.latest;
  return html`<section class="panel"><h2>About</h2>
      <div class="row"><span class="chip big">Geas ${about.version}</span>
        <span class="chip ${about.channel === 'release' ? 'ok' : ''}">${CHANNEL[about.channel] || about.channel}</span>
        <span class="chip">${inApp ? 'Desktop app' : 'Browser'}</span></div>
      <dl class="facts">
        ${about.tag ? html`<dt>Release</dt><dd><a href=${`${about.releases_url}/tag/${about.tag}`} onClick=${(e) => { e.preventDefault(); openRelease({ tag: about.tag, url: `${about.releases_url}/tag/${about.tag}` }, about.releases_url); }}>${about.tag}</a></dd>` : null}
        <dt>Build</dt><dd class="mono">${about.commit ? `commit ${about.commit}` : 'commit unknown'}${about.built ? ` · built ${shortDate(about.built)}` : ''}</dd>
        ${shell ? html`<dt>Desktop app</dt><dd class="mono">${shell.version}${shell.commit ? ` · commit ${shell.commit}` : ''}</dd>` : null}
      </dl>
      ${mismatch ? html`<div class="msg bad">The desktop app (${shell.version}) and its service (${about.version}) are different versions. Reinstall Geas from the releases page.</div>` : null}
      <h3>Updates</h3>
      <div class="row">
        <span class="grow ${update?.error ? 'bad' : 'muted'}" role="status">${busy ? 'Checking GitHub…' : update?.error ? update.error
          : update?.available ? `Geas ${l.version} is available${l.prerelease ? ' (pre-release)' : ''}, released ${shortDate(l.published)}.`
          : update ? `You have the latest version. Checked ${new Date(update.checked_at * 1000).toLocaleTimeString()}.` : 'Not checked yet.'}</span>
        <button type="button" class="btn" disabled=${busy} onClick=${check}>Check for updates</button>
        ${update?.available ? html`<button type="button" class="btn primary" onClick=${() => openRelease(l, about.releases_url)}>Download ${l.version}</button>` : null}
        <button type="button" class="btn" onClick=${() => openRelease(null, about.releases_url)}>All releases</button></div>
      <label class="check"><input type="checkbox" checked=${about.settings?.check_updates} onChange=${toggle} />
        Check for a new version when Geas starts. It asks GitHub for the list of releases; nothing else is sent.</label>
      ${update?.available && l.notes ? html`<h3>What's new in ${l.version}</h3><${Notes} text=${l.notes} />` : null}
      ${about.unreleased ? html`<h3>Not released yet (in this development build)</h3><${Notes} text=${about.unreleased} />` : null}
      <h3>${about.whats_new ? `What's in ${about.version}` : 'Release notes'}</h3>
      ${about.whats_new ? html`<${Notes} text=${about.whats_new} />` : html`<p class="muted">No notes for this version.</p>`}
    </section>`;
}

function Settings({ about, update, setUpdate, setAbout }) {
  return html`<main>
    <div><h1>Settings</h1></div>
    <${About} about=${about} update=${update} setUpdate=${setUpdate} setAbout=${setAbout} />
    <section class="panel"><h2>Safety</h2>
      <p style="margin:0">Each device has its own stop on its card and page: E-STOP for a duck (once Geas is connected to it), and Stop for an arm. A stopped SO-101 comes down slowly, then its torque goes off. Stop it again on the way down and the power is cut at once, so it drops.</p>
      <p style="margin:0">To stop everything at once, press Esc (unless a dialog is open) or ⌘. (Ctrl+. on Windows and Linux). With two or more devices connected, a small Stop all also shows in the top bar. Stop all stays on until you reset it, and nothing can move while it is on. With nothing connected, there is nothing to stop.</p>
      <p style="margin:0" class="muted">Other computers on your network can watch Geas but never control it.</p></section>
  </main>`;
}

// ---------- Models (Commutator) ----------
// Which AI model handles a robot request, where it runs, and why. The router runs in the desktop app (Rust,
// Commutator's routing core); API keys stay in the system keychain and never come back to this page.
const WHERE = { onboard: 'On the robot', edge: 'Edge box', cloud: 'Cloud', browser: 'In the browser' };
const INPUTS = [['rgb', 'Camera'], ['depth', 'Depth'], ['wrist_rgb', 'Wrist camera'], ['proprio', 'Joint states'], ['audio', 'Microphone'], ['lidar', 'Lidar']];
const KIND_NAMES = { microduck: 'microDuck', so101: 'SO-101', piper_7dof: 'Piper', hiwonder_so101: 'Hiwonder SO-101', so102: 'SO-102', i2rt_yam: 'I2RT YAM' };

function RouteResult({ res }) {
  if (!res) return null;
  if (res.error) return html`<div class="msg bad" role="alert">${res.error}</div>`;
  if (res.task) {
    return html`<section class="panel"><h2>Each stage of the task</h2>
      ${res.task.stages.map((st) => html`<div class="stage"><h3>${st.stage}</h3><${OneRoute} r=${st.route ?? st} compact=${true} /></div>`)}</section>`;
  }
  return html`<section class="panel"><${OneRoute} r=${res.route} stopped=${res.stopped} /></section>`;
}

function OneRoute({ r, compact, stopped }) {
  if (!r) return null;
  const sig = r.signals || {};
  const rejected = Object.entries(r.rejected || {});
  return html`<div class="route">
    <div class="pick"><span class="model">${r.model}</span>
      <span class="chip">${WHERE[r.location] || r.location}</span>
      <span class="chip">~${Math.round(r.est_latency_ms)} ms</span>
      <span class="chip ${r.model === 'safety-controller' ? 'warn' : ''}">${r.decision.replaceAll('_', ' ')}</span></div>
    ${stopped ? html`<p class="msg bad" style="margin:0">Stop is on, so every request goes to the safety controller. Reset it to try models.</p>` : null}
    ${r.base_url ? html`<p class="muted mono" style="margin:0">${r.base_url}</p>` : null}
    <div class="row sig">${['intent', 'horizon', 'safety', 'latency_tier'].filter((k) => sig[k]).map((k) => html`<span class="chip">${k.replace('_', ' ')}: ${sig[k]}</span>`)}</div>
    ${compact ? null : html`
      <h3>Fallbacks, in order</h3><p class="mono" style="margin:0">${(r.fallbacks || []).join('  →  ') || 'none'}</p>
      ${r.ranked?.length ? html`<h3>Ranked</h3><table class="tbl"><thead><tr><th>Model</th><th>Where</th><th>Latency</th><th>Score</th></tr></thead>
        <tbody>${r.ranked.map((c) => html`<tr><td>${c.model}</td><td>${WHERE[c.location] || c.location}</td><td>${Math.round(c.p50_latency_ms)} ms</td><td>${c.score.toFixed(3)}</td></tr>`)}</tbody></table>` : null}
      ${rejected.length ? html`<h3>Ruled out</h3><table class="tbl"><tbody>${rejected.map(([m, why]) => html`<tr><td>${m}</td><td class="muted">${why}</td></tr>`)}</tbody></table>` : null}
      ${Object.keys(r.guardrails || {}).length ? html`<h3>Guardrails</h3><p class="mono" style="margin:0">${JSON.stringify(r.guardrails)}</p>` : null}
      ${r.trace?.length ? html`<details><summary>How it decided</summary><ol class="mono trace">${r.trace.map((t) => html`<li>${t}</li>`)}</ol></details>` : null}`}
  </div>`;
}

function ProviderKey({ p, onChange }) {
  const [key, setKey] = useState('');
  const [msg, setMsg] = useState(null);
  const save = async (e) => {
    e.preventDefault();
    try { await tauri.invoke('models_key_set', { provider: p.name, key }); setKey(''); setMsg(null); onChange(); } catch (err) { setMsg(String(err)); }
  };
  const clear = async () => { try { await tauri.invoke('models_key_clear', { provider: p.name }); onChange(); } catch (err) { setMsg(String(err)); } };
  return html`<form class="row prov" onSubmit=${save}>
    <div class="grow"><b>${p.label}</b> <span class="chip ${p.has_key ? 'ok' : ''}">${p.has_key ? 'Key saved' : 'No key'}</span>
      <div class="muted mono small">Get one at ${p.console_url}</div></div>
    <input type="password" autocomplete="off" spellcheck="false" placeholder=${p.has_key ? 'Replace key' : 'Paste API key'} aria-label=${`${p.label} API key`}
      value=${key} onInput=${(e) => setKey(e.target.value)} />
    <button class="btn" type="submit" disabled=${key.trim().length < 8}>Save</button>
    ${p.has_key ? html`<button class="btn" type="button" onClick=${clear}>Remove</button>` : null}
    ${msg ? html`<span class="bad" role="alert">${msg}</span>` : null}</form>`;
}

function ModelsPage({ devices, estop }) {
  const [ov, setOv] = useState(null);
  const [form, setForm] = useState({ target: 'kind:so101', instruction: 'pick up the red cup', inputs: ['rgb', 'proprio'], control_hz: '30', network: 'online', preference: 'balanced', humans_nearby: false, battery_pct: '' });
  const [res, setRes] = useState(null);
  const [check, setCheck] = useState(null);
  const [showModels, setShowModels] = useState(false);
  const load = useCallback(async () => { if (inApp) setOv(await tauri.invoke('models_overview')); }, []);
  useEffect(() => { load(); }, [load]);
  if (!inApp) {
    return html`<main><h1>Models</h1><section class="panel"><h2>Open the desktop app</h2>
      <p class="muted" style="margin:0">Model routing runs in the Geas desktop app, so it can keep API keys in this computer's keychain. Open the Geas app to use it.</p></section></main>`;
  }
  const set = (k) => (e) => setForm({ ...form, [k]: e.target.type === 'checkbox' ? e.target.checked : e.target.value });
  const toggleInput = (id) => setForm({ ...form, inputs: form.inputs.includes(id) ? form.inputs.filter((x) => x !== id) : [...form.inputs, id] });
  const ducks = devices?.ducks || [];
  const run = async (task) => {
    const [type, value] = form.target.split(':');
    const kind = type === 'duck' ? 'microduck' : value;
    const request = { instruction: form.instruction, observations: form.inputs, network: form.network, preference: form.preference, humans_nearby: form.humans_nearby };
    if (form.control_hz) request.control_hz = Number(form.control_hz);
    if (form.battery_pct !== '') request.battery_pct = Number(form.battery_pct);
    try { setRes(await tauri.invoke('models_route', { request, kind, task })); } catch (err) { setRes({ error: String(err) }); }
  };
  const editConfig = async () => { try { const r = await tauri.invoke('models_config_edit'); setCheck({ note: r.created ? `Created ${r.path}. Edit it, then press Check.` : `Opened ${r.path}.` }); load(); } catch (err) { setCheck({ ok: false, error: String(err) }); } };
  const checkConfig = async () => { setCheck(await tauri.invoke('models_config_check')); load(); };
  const cfg = ov?.config;
  return html`<main>
    <div><h1>Models</h1>
      <p class="lede">Which AI model handles a robot's request, where it runs, and why. Nothing is sent to any model yet: this shows the decision.</p></div>
    ${estop?.latched ? html`<div class="msg bad" role="status">Stop is on: every request goes to the safety controller until you reset it.</div>` : null}
    <section class="panel"><h2>Try a request</h2>
      <form class="col" onSubmit=${(e) => { e.preventDefault(); run(false); }}>
        <div class="row">
          <div class="field" style="flex:0 1 240px"><label for="m-target">Robot</label>
            <select id="m-target" value=${form.target} onChange=${set('target')}>
              ${ducks.map((d) => html`<option value=${`duck:${d.id}`}>${d.nickname} (microDuck)</option>`)}
              ${Object.entries(KIND_NAMES).map(([k, n]) => html`<option value=${`kind:${k}`}>Any ${n}</option>`)}</select></div>
          <div class="field"><label for="m-instr">What should it do?</label>
            <input id="m-instr" type="text" value=${form.instruction} maxlength="500" onInput=${set('instruction')} /></div></div>
        <div class="row">${INPUTS.map(([id, name]) => html`<label class="check"><input type="checkbox" checked=${form.inputs.includes(id)} onChange=${() => toggleInput(id)} />${name}</label>`)}</div>
        <div class="row">
          <div class="field small-field"><label for="m-hz">Control rate (Hz)</label><input id="m-hz" type="text" inputmode="numeric" value=${form.control_hz} onInput=${set('control_hz')} /></div>
          <div class="field small-field"><label for="m-net">Network</label><select id="m-net" value=${form.network} onChange=${set('network')}>
            <option value="online">Online</option><option value="degraded">Degraded</option><option value="offline">Offline</option></select></div>
          <div class="field small-field"><label for="m-pref">Prefer</label><select id="m-pref" value=${form.preference} onChange=${set('preference')}>
            <option value="balanced">Balanced</option><option value="quality">Quality</option><option value="latency">Speed</option><option value="cost">Low cost</option></select></div>
          <div class="field small-field"><label for="m-bat">Battery (%)</label><input id="m-bat" type="text" inputmode="numeric" placeholder="unknown" value=${form.battery_pct} onInput=${set('battery_pct')} /></div>
          <label class="check"><input type="checkbox" checked=${form.humans_nearby} onChange=${set('humans_nearby')} />People nearby</label></div>
        <div class="row"><button class="btn primary" type="submit">Route</button>
          <button class="btn" type="button" onClick=${() => run(true)}>Route each stage (see, think, act)</button></div>
      </form></section>
    <${RouteResult} res=${res} />
    <section class="panel"><h2>Cloud providers</h2>
      <p class="muted" style="margin:0">Keys are kept in this computer's keychain and never shown again. Without a key, that provider's models are ruled out.</p>
      ${(ov?.providers || []).map((p) => html`<${ProviderKey} p=${p} onChange=${load} />`)}</section>
    <section class="panel"><div class="row"><h2 class="grow">Models (${ov?.models?.length ?? '…'})</h2>
      <button class="btn" type="button" onClick=${() => setShowModels(!showModels)}>${showModels ? 'Hide' : 'Show all'}</button></div>
      ${showModels ? html`<table class="tbl"><thead><tr><th>Model</th><th>Role</th><th>Where</th><th>Latency</th><th>Robots</th></tr></thead>
        <tbody>${(ov?.models || []).map((m) => html`<tr title=${m.description}><td>${m.name}${m.provider ? html` <span class="muted">(${m.provider})</span>` : null}</td><td>${m.role}</td>
          <td>${WHERE[m.location] || m.location}</td><td>${Math.round(m.p50_latency_ms)} ms</td><td class="muted">${(m.embodiments || []).join(', ')}</td></tr>`)}</tbody></table>` : null}
      <h3>Studio robots</h3>
      <p class="muted" style="margin:0">${(ov?.robots || []).map((r) => `${KIND_NAMES[r.kind]}: ${r.embodiment}${r.family ? ` (${r.family})` : ''}`).join(' · ')}</p></section>
    <section class="panel"><h2>Routing config</h2>
      <p style="margin:0">${cfg?.source?.kind === 'file' ? html`Using your file <span class="mono">${cfg.source.path}</span>` : "Using Commutator's built-in config."}</p>
      ${cfg?.error ? html`<div class="msg bad">Your config file couldn't be used, so the built-in one is in use: ${cfg.error}</div>` : null}
      <div class="row"><button class="btn" type="button" onClick=${editConfig}>${cfg?.source?.kind === 'file' ? 'Show config file' : 'Make an editable copy'}</button>
        <button class="btn" type="button" onClick=${checkConfig}>Check config</button></div>
      ${check ? html`<div class="msg ${check.error || check.ok === false ? 'bad' : 'ok'}" role="status">${check.note || (check.exists === false ? 'There is no config file yet: the built-in one is in use.' : check.ok ? `Your config is valid: ${check.models} models.` : check.error)}</div>` : null}
      <p class="muted small" style="margin:0">Routing by Commutator ${ov?.commutator?.version} (${ov?.commutator?.rev}), Armature's open-source AI gateway for robots.</p></section>
  </main>`;
}

// ---------- App ----------
function App() {
  const route = useRoute();
  const [devices, setDevices] = useState(null);
  const [catalog, setCatalog] = useState(null);
  const [about, setAbout] = useState(null);
  const [update, setUpdate] = useState(null);
  const [estop, setEstop] = useState(null);
  const [live, setLive] = useState(true);
  const [openIds, refreshOpen] = useOpenDucks();
  const arms = useArms();
  const build = useBuild(api);
  // Open duck windows, devices with a live driver in the service, and connected SO-101 arms.
  const connected = openIds.length + (estop?.devices || 0) + arms.arms.filter((a) => a.connected).length;
  const connectedRef = useRef(0);
  connectedRef.current = connected;
  const loadDevices = useCallback(async () => { const r = await api('/api/devices'); if (r.ok) { setDevices(r); setEstop(r.estop); } }, []);
  useEffect(() => {
    loadDevices();
    api('/api/catalog').then((r) => r.ok && setCatalog(r.kinds));
    api('/api/about').then((r) => r.ok && setAbout(r));
    api('/api/updates').then((r) => r.ok && r.update && setUpdate(r.update));
  }, [loadDevices]);
  useEvents((m) => {
    if (m.type === 'hello') { setLive(true); setEstop(m.estop); loadDevices(); }
    if (m.type === 'down') setLive(false);
    if (m.type === 'estop') setEstop(m.estop);
    if (m.type === 'devices') loadDevices();
    if (m.type === 'build') build.load();
    if (m.type === 'update') setUpdate(m.update);
  });
  useEffect(() => {
    const key = (e) => {
      if (e.key !== 'Escape' || e.repeat) return;
      if (document.querySelector('dialog[open]') || connectedRef.current === 0) return;
      e.preventDefault();
      stopAll('Esc');
    };
    addEventListener('keydown', key, true);
    return () => removeEventListener('keydown', key, true);
  }, []);
  const [duckId, duckTab] = route.startsWith('/duck/') ? route.slice(6).split('/') : [null];
  const armId = route.startsWith('/arm/') ? decodeURIComponent(route.slice(5)) : null;
  const arm = armId && arms.arms.find((a) => a.id === armId);
  const duck = duckId && (devices?.ducks || []).find((d) => d.id === duckId);
  const crumb = route === '/' ? 'Home' : route === '/add' ? 'Add hardware' : route === '/logs' ? 'Logs & debug' : route === '/models' ? 'Models'
    : route === '/settings' ? 'Settings' : route === '/new' ? 'Train' : route === '/runs' || route.startsWith('/run/') ? 'Runs'
    : route === '/operate' ? 'Operate' : route === '/serve' ? 'Serve' : route.startsWith('/deploy') ? 'Deploy to the duck' : route === '/setup' ? 'Geas workspace' : route === '/build' || route.startsWith('/build/') ? 'Build a duck'
    : duck ? `microDuck › ${duck.nickname}` : arm ? `SO-101 › ${arm.nickname}` : '';
  let page;
  if (route === '/add') page = html`<${AddHardware} catalog=${catalog} />`;
  else if (route === '/logs') page = html`<${Logs} />`;
  else if (route === '/models') page = html`<${ModelsPage} devices=${devices} estop=${estop} />`;
  else if (route === '/settings') page = html`<${Settings} about=${about} update=${update} setUpdate=${setUpdate} setAbout=${setAbout} />`;
  else if (route === '/operate') page = html`<${Operate} />`;
  else if (route === '/build' || route.startsWith('/build/')) page = html`<${BuildPage} route=${route} build=${build} ducks=${devices?.ducks || []} api=${api} StopDuck=${StopDuck} openIds=${openIds} />`;
  else if (armId) page = html`<${ArmPage} id=${armId} arms=${arms} />`;
  else if (isGeasRoute(route)) page = html`<${GeasView} route=${route} />`;
  else if (duckId) page = html`<${DuckPage} id=${duckId} tab=${duckTab} devices=${devices} openIds=${openIds} refreshOpen=${refreshOpen} stopped=${estop?.latched} />`;
  else page = html`<${Home} devices=${devices} openIds=${openIds} about=${about} update=${update} arms=${arms} />`;
  return html`<div class="shell"><${TopBar} crumb=${crumb} estop=${estop} live=${live} connected=${connected} /><${Latched} estop=${estop} />
    <div class="body"><${Rail} route=${route} devices=${devices} about=${about} update=${update} arms=${arms} build=${build.g} />${page}</div></div>`;
}

render(html`<${App} />`, document.getElementById('app'));
