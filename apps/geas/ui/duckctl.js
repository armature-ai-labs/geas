// A duck's own screens in Geas: connect, sign in, live state, E-STOP, stand, walk, and which walk it uses.
// The service (service/src/link.rs) holds the connection. The duck decides what is allowed; its reasons are shown as
// they come. A direction is sent again and again while it is held, and letting go, leaving the page or a lost
// connection stops the duck.
import { html, useState, useEffect, useRef, useCallback } from './vendor/preact-htm.module.js';

const POSE = { limp: 'Motors off', homing: 'Standing up', holding: 'Standing', policy: 'Ready to walk', walking: 'Walking', sitting: 'Sitting',
  starting: 'Starting', commissioning: 'Setup mode', absent: 'Control program off', servo_session: 'Servo tuning', unknown: 'Not known' };
const IMU = { ok: 'Working', unverified: 'Not checked yet', missing: 'Not found', frozen: 'Stuck' };
const SPEEDS = [['Slow', 0.5], ['Normal', 0.75], ['Full', 1]];
const MOTORS_ON = ['homing', 'holding', 'policy', 'walking'];
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** Connect to this duck while its page is open, and keep its picture fresh. Connecting moves nothing. */
export function useDuckLive(duck, api) {
  const [live, setLive] = useState(null);
  const [off, setOff] = useState(false);
  const base = duck && `/api/ducks/${duck.id}`;
  useEffect(() => { setLive(null); setOff(false); }, [duck?.id]);
  useEffect(() => {
    if (!base || off) return undefined;
    let stop = false;
    (async () => {
      await api(`${base}/link`, {});
      while (!stop) {
        const r = await api(`${base}/live`);
        if (stop) return;
        // A restarted service has forgotten the connection.
        if (r.ok && !r.live) await api(`${base}/link`, {});
        duck._ok = r.live?.phase === 'on';
        setLive(r.live || { phase: 'lost', why: r.error || 'Connecting again' });
        await wait(150);
      }
    })();
    return () => { stop = true; };
  }, [base, off]);
  const disconnect = async () => { setOff(true); setLive(null); await api(`${base}/link`, undefined, 'DELETE'); };
  return { live, off, connect: () => setOff(false), disconnect };
}

/** One duck's E-STOP, straight to the duck. It says "let go" only after the duck has read its servos back. */
export function DuckStop({ duck, api, big }) {
  const [msg, setMsg] = useState(null);
  const n = useRef(0);
  const press = async () => {
    const me = ++n.current;
    setMsg({ t: 'E-STOP sent…' });
    setTimeout(() => { if (me === n.current) setMsg((m) => (m?.t === 'E-STOP sent…' ? { bad: true, t: 'No confirmation yet. If the duck is still moving, cut its power.' } : m)); }, 1500);
    const r = await api(`/api/ducks/${duck.id}/estop`, {});
    if (me === n.current) setMsg({ bad: !r.ok, t: r.result || `E-STOP was not sent: ${r.error}. Cut the duck's power.` });
  };
  return html`<span class="row" style="gap:10px">${msg ? html`<span class=${`d-said ${msg.bad ? 'bad' : 'muted'}`} role="alert">${msg.t}</span>` : null}
    <button type="button" class=${`btn estop${big ? ' d-stop' : ''}`} onClick=${press} aria-label=${`E-STOP ${duck.nickname}`} data-armature-id=${`duck.${duck.id}.estop`}><i></i>E-STOP</button></span>`;
}

function SignIn({ duck, api }) {
  const [pw, setPw] = useState('');
  const [msg, setMsg] = useState(null);
  const go = async (e) => {
    e.preventDefault();
    setMsg({ t: 'Signing in…' });
    const r = await api(`/api/ducks/${duck.id}/signin`, { password: pw });
    setPw('');
    setMsg(r.ok ? { t: 'Signed in. Connecting…' } : { bad: true, t: r.error });
  };
  return html`<section class="panel"><h2>Sign in to ${duck.nickname}</h2>
    <p class="muted" style="margin:0">This is the password you set in the duck's own pages. Geas passes it to the duck and does not keep it. You stay signed in until you close Geas.</p>
    <form class="row" onSubmit=${go} style="align-items:flex-end"><div class="field" style="max-width:340px"><label for="duckpw">Duck password</label>
      <input id="duckpw" type="password" autocomplete="off" value=${pw} onInput=${(e) => setPw(e.target.value)} /></div>
      <button class="btn primary" type="submit" style="min-height:44px" disabled=${!pw}>Sign in</button></form>
    ${msg ? html`<div class=${`msg ${msg.bad ? 'bad' : ''}`} role="status">${msg.t}</div>` : null}</section>`;
}

/** What stands between this page and the duck, or nothing when it is connected. */
export function DuckGate({ duck, api, link }) {
  const { live, off, connect } = link;
  if (off) return html`<section class="panel"><h2>Not connected</h2><p class="muted" style="margin:0">Connecting only reads. Nothing moves.</p><div class="row"><button type="button" class="btn primary" onClick=${connect}>Connect</button></div></section>`;
  if (!live || live.phase === 'connecting') return html`<p class="muted" role="status">Connecting to ${duck.host}…</p>`;
  if (live.phase === 'password') return html`<${SignIn} duck=${duck} api=${api} />`;
  if (live.phase !== 'on') {
    return html`<section class="panel"><h2>Can't reach the duck</h2><div class="msg bad" role="status">${live.why}</div>
      <p class="muted" style="margin:0">Is it switched on, and on the same Wi-Fi as this computer? It takes about a minute to start. Geas keeps trying.</p></section>`;
  }
  return null;
}

function Stats({ d }) {
  const b = d.battery || {}, s = d.servos || {};
  const Stat = ({ k, v, sub, bad }) => html`<div class="stat"><small>${k}</small><b class=${bad ? 'bad' : ''}>${v}</b><small>${sub}</small></div>`;
  const volts = b.volts ?? b.rd_volts;
  const pct = b.pct ?? b.rd_pct;
  return html`<div class="stats">
    <${Stat} k="Pose" v=${POSE[d.posture] || 'Not known'} sub=${d.posture === 'limp' ? 'it moves freely by hand' : d.posture === 'holding' ? 'holding still' : ' '} />
    <${Stat} k="Battery" v=${volts == null ? 'Not known' : `${volts.toFixed(1)} V`} sub=${pct == null ? ' ' : `about ${Math.round(pct)}%`} bad=${b.low_volt || b.red} />
    <${Stat} k="Servos answering" v=${s.online == null ? 'Not known' : `${s.online} of ${s.total}`} bad=${s.online != null && s.online < s.total} sub=${s.hottest ? `hottest ${Math.round(s.hottest.c)} °C, ${s.hottest.name}` : ' '} />
    <${Stat} k="Balance sensor" v=${IMU[d.imu] || 'Not known'} sub=" " bad=${d.imu === 'missing' || d.imu === 'frozen'} />
  </div>`;
}

const ARROWS = [['forward', 'Forward', 'M12 5l7 9H5z', { forward: 1 }, 'ArrowUp'], ['left', 'Turn left', 'M5 12l9-7v14z', { turn: 1 }, 'ArrowLeft'],
  ['right', 'Turn right', 'M19 12l-9-7v14z', { turn: -1 }, 'ArrowRight'], ['back', 'Back', 'M12 19l-7-9h14z', { forward: -1 }, 'ArrowDown']];

function Drive({ duck, live, api }) {
  const [speed, setSpeed] = useState(0);
  const [held, setHeld] = useState(null);
  const [why, setWhy] = useState(null);
  const now = useRef(null);
  const fast = useRef(SPEEDS[0][1]);
  fast.current = SPEEDS[speed][1];
  const post = (d) => api(`/api/ducks/${duck.id}/drive`, Object.fromEntries(Object.entries(d).map(([k, v]) => [k, v * fast.current])));
  const go = useCallback(async (a) => {
    const running = now.current;
    now.current = a;
    setHeld(a[0]);
    setWhy(null);
    if (running) return;
    // One after another, so that a late "walk" can never come after the "stop".
    while (now.current) {
      const r = await post(now.current[3]);
      if (!r.ok) { setWhy(r.error); now.current = null; break; }
      await wait(80);
    }
    await post({});
    setHeld(null);
  }, [duck.id]);
  const stop = useCallback(() => { now.current = null; setHeld(null); }, []);
  useEffect(() => {
    const gone = () => { if (document.hidden) stop(); };
    addEventListener('blur', stop);
    addEventListener('pointerup', stop);
    document.addEventListener('visibilitychange', gone);
    return () => { stop(); removeEventListener('blur', stop); removeEventListener('pointerup', stop); document.removeEventListener('visibilitychange', gone); };
  }, [stop]);
  const key = (e) => {
    const a = ARROWS.find((x) => x[4] === e.key);
    if (!a) return;
    e.preventDefault();
    if (e.type === 'keydown') { if (!e.repeat) go(a); } else if (now.current === a) stop();
  };
  const other = live.driver && !live.driver.mine ? live.driver : null;
  return html`<section class="panel"><h2>Drive</h2>
    <p class="muted" style="margin:0">Hold a button, or click here and hold an arrow key. Let go and the duck stops walking and keeps its balance.</p>
    ${live.gamepad ? html`<div class="msg" role="status">A gamepad is connected to the duck and goes first. Switch it off to drive from here.</div>` : null}
    ${other ? html`<div class="msg bad row" role="status"><span class="grow">${other.by || 'Another page'} is driving this duck.</span>
      <button type="button" class="btn" onClick=${() => api(`/api/ducks/${duck.id}/do`, { do: 'take_over' })}>Take over</button></div>` : null}
    <div class="d-drive"><div class="d-pad" tabindex="0" role="group" aria-label="Drive with the arrow keys" onKeyDown=${key} onKeyUp=${key} onBlur=${(e) => { if (!e.currentTarget.contains(e.relatedTarget)) stop(); }}>
      ${ARROWS.map((a) => html`<button type="button" class=${`d-${a[0]}${held === a[0] ? ' on' : ''}`} aria-label=${a[1]} title=${a[1]}
        onPointerDown=${(e) => { if (e.button === 0) go(a); }} onPointerUp=${stop} onPointerCancel=${stop} onPointerLeave=${() => { if (now.current === a) stop(); }} onContextMenu=${(e) => e.preventDefault()}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d=${a[2]} /></svg></button>`)}</div>
      <div class="col"><div class="row" role="group" aria-label="Speed">${SPEEDS.map(([n], i) => html`<button type="button" class="btn" aria-pressed=${speed === i ? 'true' : 'false'} style=${speed === i ? 'background:var(--panel-2)' : ''} onClick=${() => setSpeed(i)}>${n}</button>`)}</div>
        <p class="muted" style="margin:0">${live.limits ? `Full is ${live.limits.v} m/s, the duck's own limit.` : ''}</p></div></div>
    ${why || (held && live.drive_why) ? html`<div class="msg bad" role="status">${why || live.drive_why}</div>` : null}</section>`;
}

/** This walk stands with straight legs, so the neck is upright too. */
const straight = (i) => /zero-?pose|straight/i.test(i?.task || '');

export function DuckControl({ duck, live, api, stopped }) {
  const [safe, setSafe] = useState(false);
  const [busy, setBusy] = useState(null);
  const [msg, setMsg] = useState(null);
  const [walk, setWalk] = useState(null);
  const d = live.duck || {};
  useEffect(() => {
    let gone = false;
    api(`/api/ducks/${duck.id}/walks`).then((r) => { if (!gone) setWalk(r.ok ? (r.items.find((i) => i.in_use) || null) : null); });
    return () => { gone = true; };
  }, [duck.id, d.posture]);
  const on = MOTORS_ON.includes(d.posture);
  // Ask again each time its motors have been off.
  useEffect(() => { if (d.posture === 'limp') setSafe(false); }, [d.posture]);
  const act = async (what, name) => {
    setBusy(what);
    setMsg(null);
    const r = await api(`/api/ducks/${duck.id}/do`, { do: what, name });
    setBusy(null);
    if (!r.ok) setMsg(r.error);
  };
  const b = live.buttons || {};
  const stale = live.age_ms == null || live.age_ms > 2000 || d.robotd_ok === false;
  const Do = ({ btn, label, primary, hold }) => html`<button type="button" class=${`btn${primary ? ' primary' : ''}`} disabled=${!btn?.ok || !!busy || stopped || stale || hold} title=${btn?.why || ''}
    onClick=${() => act(btn.op)}>${busy === btn?.op ? 'Asking the duck…' : label}</button>`;
  const walking = b.walk?.op === 'walk_stop';
  // The one sentence that says why the next step is not possible yet.
  const next = walking ? null : d.posture === 'holding' ? b.walk : on ? null : b.stand;
  return html`
    ${stale ? html`<div class="msg bad" role="status">${d.robotd_ok === false ? "The duck's control program is not answering, so these numbers may be old." : 'Waiting for the duck to send its state…'}${d.start_error ? ` It says: ${d.start_error}` : ''}</div>` : null}
    <${Stats} d=${d} />
    ${d.todo?.length ? html`<section class="panel"><h2>Needs a look</h2><ul class="b-ready">${d.todo.map((t) => html`<li><span class=${t.level === 'error' ? 'bad' : ''}>${t.level === 'error' ? '!' : '·'}</span><span class="two"><b>${t.msg}</b><small>${t.hint}</small></span></li>`)}</ul></section>` : null}
    <section class="panel"><div class="row"><h2 class="grow">Stand and walk</h2>${walk ? html`<span class="muted small">Walk in use: <a href=${`#/duck/${duck.id}/walks`}>${walk.name}</a></span>` : null}</div>
      ${on ? null : html`<label class="b-tick"><input type="checkbox" checked=${safe} onChange=${(e) => setSafe(e.target.checked)} />
        <span>The duck is on its stand, or I am holding it. Standing up moves all its joints at once.</span></label>`}
      <div class="row">
        <${Do} btn=${b.stand} label="Stand up" primary=${!on} hold=${!safe} />
        ${walking ? html`<button type="button" class="btn primary" disabled=${!!busy} onClick=${() => act('walk_stop')}>${busy === 'walk_stop' ? 'Asking the duck…' : 'Stop walking'}</button>` : html`<${Do} btn=${b.walk} label="Start walking" primary=${d.posture === 'holding'} />`}
        <${Do} btn=${b.sit} label="Sit down" />
      </div>
      <p class="muted" style="margin:0">${stopped ? 'Stop all is on. Reset it in the banner above first.' : walking ? 'The walk is balancing the duck. It may step on the spot. Stop walking makes it stand still.' : d.posture === 'holding' ? `${walk && !straight(walk) ? 'Look from the side first: the neck should lean back, toward the tail. If it leans forward, press E-STOP: a neck servo is reversed. ' : ''}Start walking hands the legs to the walk, so wait until the duck is still and keep your hands ready.`
        : next && !next.ok ? next.why : d.posture === 'homing' ? 'Standing up…' : ''}</p>
      ${msg ? html`<div class="msg bad" role="status">${msg}</div>` : null}</section>
    ${walking ? html`<${Drive} duck=${duck} live=${live} api=${api} />` : null}
    <p class="muted small" style="margin:0">Servo setup, the balance sensor, Wi-Fi, the gamepad and the duck's own logs are not in Geas yet: see <a href=${`#/duck/${duck.id}/settings`}>Settings</a>.</p>`;
}

/** Which walk the duck uses, and putting a new one on it. */
export function DuckWalks({ duck, live, api }) {
  const [w, setW] = useState(null);
  const [msg, setMsg] = useState(null);
  const [busy, setBusy] = useState(null);
  const file = useRef(null);
  const base = `/api/ducks/${duck.id}/walks`;
  const load = useCallback(async () => { const r = await api(base); if (r.ok) setW(r); else setMsg({ bad: true, t: r.error }); }, [base]);
  // What may change depends on whether its motors are off.
  useEffect(() => { load(); }, [load, live.duck?.posture]);
  const use = async (i) => {
    setBusy(i.id);
    setMsg(null);
    const r = await api(`${base}/use`, { id: i.id });
    setBusy(null);
    if (r.ok) { setW(r); setMsg({ t: `${duck.nickname} now uses "${i.name}".` }); } else { setMsg({ bad: true, t: r.error }); load(); }
  };
  const bring = async (e) => {
    const f = e.target.files[0];
    e.target.value = '';
    if (!f) return;
    setBusy('import');
    setMsg({ t: `Sending ${f.name}. The duck checks it, which can take a minute…` });
    let r;
    try {
      const q = await fetch(`${base}/import?file=${encodeURIComponent(f.name.replace(/[^\w.-]/g, '_'))}`, { method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: f });
      r = await q.json().catch(() => ({ ok: false, error: `HTTP ${q.status}` }));
    } catch { r = { ok: false, error: 'The app\'s service is not answering' }; }
    setBusy(null);
    if (r.ok) { setW(r); setMsg({ t: `${f.name} is on the duck. It is not in use yet.` }); } else setMsg({ bad: true, t: r.error });
  };
  return html`<section class="panel"><h2>Walks on this duck</h2>
      <p class="muted" style="margin:0">For the first real walk, use one that other ducks already walk with. If yours walks too, its servos and balance sensor are good, and a new walk is worth trying. The one on the original SD card is by kissqy: free for personal use, and a company needs the author's permission.</p>
      ${w ? html`<ul class="d-walks">${w.items.map((i) => html`<li><span class="two grow"><b>${i.name}</b>
          <small>${[i.on_card ? 'Came on the card' : 'Added later', straight(i) ? 'stands with straight legs' : null, i.installed ? null : 'its file is missing'].filter(Boolean).join(' · ')}</small></span>
          ${i.in_use ? html`<span class="chip ok">In use</span>` : html`<button type="button" class="btn" disabled=${!w.can_change || !!busy || !i.installed} onClick=${() => use(i)}>${busy === i.id ? 'Changing…' : 'Use this walk'}</button>`}</li>`)}</ul>
        ${w.items.length ? null : html`<p class="muted" style="margin:0">The duck lists no walks.</p>`}
        ${w.slot_error ? html`<div class="msg bad">The walk in use has a problem: ${w.slot_error}</div>` : null}
        ${!w.can_change && w.why_not ? html`<div class="msg" role="status">To change the walk, the duck's motors have to be off. Hold the duck and press E-STOP. <span class="muted">The duck says: ${w.why_not}</span></div>` : null}` : html`<p class="muted">Reading…</p>`}
      <div class="row"><input ref=${file} type="file" accept=".zip,.tgz,.gz" hidden onChange=${bring} />
        <button type="button" class="btn" disabled=${!w?.can_import || !!busy} onClick=${() => file.current.click()}>${busy === 'import' ? 'Sending…' : 'Add a walk from a file'}</button>
        ${w && !w.can_import && w.why_no_import ? html`<span class="muted">${w.why_no_import}</span>` : null}</div>
      ${msg ? html`<div class=${`msg ${msg.bad ? 'bad' : 'ok'}`} role="status">${msg.t}</div>` : null}</section>`;
}
