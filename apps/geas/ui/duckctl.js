// A duck's own screens in Geas: connect, sign in, live state, E-STOP, stand, walk, and which walk it uses.
// The service (service/src/link.rs) holds the connection, and the automatic stop (duck_guard.py) runs on the duck. They
// decide what is allowed; their reasons are shown as they come. A direction is sent again and again while it is held, and letting go, leaving the page or a lost
// connection stops the duck.
import { html, useState, useEffect, useRef, useCallback } from './vendor/preact-htm.module.js';

const POSE = { limp: 'Motors off', homing: 'Standing up', holding: 'Standing', policy: 'Ready to walk', walking: 'Walking', sitting: 'Sitting',
  starting: 'Starting', commissioning: 'Setup mode', absent: 'Control program off', servo_session: 'Servo tuning', unknown: 'Not known' };
const IMU = { ok: 'Working', unverified: 'Not checked yet', missing: 'Not found', frozen: 'Stuck' };
const SPEEDS = [['Slow', 0.1], ['Normal', 0.2], ['Full', 9]]; // m/s, up to the duck's own limit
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
    <${Stat} k="Battery" v=${volts == null ? 'Not known' : `${volts.toFixed(1)} V`} sub=${pct == null ? ' ' : `roughly ${Math.round(pct)}%, guessed from the volts`} bad=${b.low_volt || b.red} />
    <${Stat} k="Servos answering" v=${s.online == null ? 'Not known' : `${s.online} of ${s.total}`} bad=${s.online != null && s.online < s.total} sub=${s.hottest ? `hottest ${Math.round(s.hottest.c)} °C, ${s.hottest.name}` : ' '} />
    <${Stat} k="Balance sensor" v=${IMU[d.imu] || 'Not known'} sub=" " bad=${d.imu === 'missing' || d.imu === 'frozen'} />
  </div>`;
}

const ARROWS = [['forward', 'Forward', 'M12 5l7 9H5z', { forward: 1 }, 'ArrowUp'], ['left', 'Turn left', 'M5 12l9-7v14z', { turn: 1 }, 'ArrowLeft'],
  ['right', 'Turn right', 'M19 12l-9-7v14z', { turn: -1 }, 'ArrowRight'], ['back', 'Back', 'M12 19l-7-9h14z', { forward: -1 }, 'ArrowDown']];

function Drive({ duck, live, api }) {
  const most = live.limits?.v || 0.4;
  // The duck ignores the first tenth of a stick.
  const part = (i) => Math.min(1, Math.max(0.12, SPEEDS[i][1] / most));
  const [speed, setSpeed] = useState(0);
  const [held, setHeld] = useState(null);
  const [why, setWhy] = useState(null);
  const now = useRef(null);
  const fast = useRef(part(0));
  fast.current = part(speed);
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
  return html`<section class="panel"><div class="row"><h2 class="grow">Drive</h2><span class="muted">${Math.ceil(live.guard?.sees?.left ?? 0)} s left</span></div>
    <p class="muted" style="margin:0">Hold a button, or click here and hold an arrow key. Let go and the duck stops walking and keeps its balance. After 20 seconds it stands still by itself; press Drive again to go on.</p>
    ${live.gamepad ? html`<div class="msg" role="status">A gamepad is connected to the duck and goes first. Switch it off to drive from here.</div>` : null}
    ${other ? html`<div class="msg bad row" role="status"><span class="grow">${other.by || 'Another page'} is driving this duck.</span>
      <button type="button" class="btn" onClick=${() => api(`/api/ducks/${duck.id}/do`, { do: 'take_over' })}>Take over</button></div>` : null}
    <div class="d-drive"><div class="d-pad" tabindex="0" role="group" aria-label="Drive with the arrow keys" onKeyDown=${key} onKeyUp=${key} onBlur=${(e) => { if (!e.currentTarget.contains(e.relatedTarget)) stop(); }}>
      ${ARROWS.map((a) => html`<button type="button" class=${`d-${a[0]}${held === a[0] ? ' on' : ''}`} aria-label=${a[1]} title=${a[1]}
        onPointerDown=${(e) => { if (e.button === 0) go(a); }} onPointerUp=${stop} onPointerCancel=${stop} onPointerLeave=${() => { if (now.current === a) stop(); }} onContextMenu=${(e) => e.preventDefault()}>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d=${a[2]} /></svg></button>`)}</div>
      <div class="col"><div class="row" role="group" aria-label="Speed">${SPEEDS.map(([n], i) => html`<button type="button" class="btn" aria-pressed=${speed === i ? 'true' : 'false'} style=${speed === i ? 'background:var(--panel-2)' : ''} onClick=${() => setSpeed(i)}>${n}</button>`)}</div>
        <p class="muted" style="margin:0">Slow is 0.1 m/s. Full is ${most} m/s, the duck's own limit.</p></div></div>
    ${why || (held && live.drive_why) ? html`<div class="msg bad" role="status">${why || live.drive_why}</div>` : null}</section>`;
}

/** This walk stands with straight legs, so the neck is upright too. */
const straight = (i) => /zero-?pose|straight/i.test(i?.task || '');

// [what, label, seconds, key]
const MOVES = [['stand', 'Stand up', 0, 'U'], ['balance', 'Balance 2 s', 2, 'B'], ['balance', 'Balance 5 s', 5, ''], ['walk', 'Walk 2 s', 2, 'W'], ['walk', 'Walk 5 s', 5, ''],
  ['back', 'Back 2 s', 2, 'S'], ['left', 'Turn left', 2, 'A'], ['right', 'Turn right', 2, 'D'], ['drive', 'Drive', 20, 'R'], ['sit', 'Sit down', 0, '']];
const NEEDS = { back: 'walk', left: 'walk', right: 'walk', drive: 'walk' };
const DOING = { armed: 'Getting ready', rising: 'Standing up', balance: 'Balancing', walk: 'Walking', easing: 'Easing to stand still', sit: 'Sitting' };
const HOLD_FOR = 120e3;

const PLACES = [['folded', 'Sitting', 'legs folded'], ['bent', 'Neutral', 'legs a little bent'], ['straight', 'Standing', 'legs straight, in its stand or your hands']];

/** Where the legs are now, and the way from there to standing. Shown while the motors are off. */
function Start({ duck, api, sees }) {
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState(null);
  const [still, setStill] = useState(false);
  const where = sees.where;
  // Straight for two seconds, so that the restart does not catch the legs on their way.
  useEffect(() => { setStill(false); if (where !== 'straight') return undefined; const t = setTimeout(() => setStill(true), 2000); return () => clearTimeout(t); }, [where]);
  const look = async () => {
    setBusy(true);
    setMsg({ t: 'Starting its control program again. Keep the legs straight for about 20 seconds…' });
    const r = await api(`/api/ducks/${duck.id}/look-anew`, {});
    setBusy(false);
    setMsg(r.ok ? { ok: true, t: 'Done. In a few seconds it says here whether it is ready to stand up.' } : { bad: true, t: r.error });
  };
  const far = Object.entries(sees.legs || {}).filter(([, v]) => Math.abs(v) > 25).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 4);
  const wrong = sees.sitting;
  return html`<section class="panel" data-armature-id="duck.start"><h2>Starting position</h2>
    <div class="d-places" role="list">${PLACES.map(([k, n, sub]) => html`<div role="listitem" class=${k === where ? 'on' : ''} aria-current=${k === where ? 'true' : undefined}><b>${n}</b><small>${k === where ? 'it is here now' : sub}</small></div>`)}</div>
    ${!where ? html`<p class="muted" style="margin:0">Reading its leg joints…</p>` : wrong ? html`
      <p style="margin:0">It was switched on with its legs folded, so its control program thinks it is sitting. Standing up from that is not safe. Three steps put it right:</p>
      <ol class="d-steps"><li>Hold the duck by its body, with its feet in the air or its stand under it. Its motors are off.</li>
        <li>Straighten both legs by hand. Never force a joint. ${where === 'straight' ? html`<b class="good">Straight now.</b>` : html`Now ${Math.round(sees.mean)}° away on average; 19° or less is right.${far.length ? ` Furthest: ${far.map(([k, v]) => `${k.replace(/_/g, ' ')} ${Math.abs(v)}°`).join(', ')}.` : ''}`}</li>
        <li>Keep holding them and press this: <button type="button" class="btn primary" disabled=${!still || busy || sees.torque !== false} onClick=${look}>${busy ? 'Starting again…' : 'Its legs are straight'}</button></li></ol>`
      : where === 'folded' ? html`<p style="margin:0">Hold it by its body and straighten its legs by hand. ${far.length ? `Furthest: ${far.map(([k, v]) => `${k.replace(/_/g, ' ')} ${Math.abs(v)}°`).join(', ')}.` : ''} Then it can stand up.</p>`
      : html`<p style="margin:0">${sees.no?.stand ? sees.no.stand : where === 'bent' ? 'It can stand up from here. Hold it in the air: its legs straighten over two seconds.' : 'It can stand up from here.'}</p>`}
    ${msg ? html`<div class=${`msg ${msg.bad ? 'bad' : msg.ok ? 'ok' : ''}`} role="status">${msg.t}</div>` : null}</section>`;
}

function Power({ power }) {
  const rows = Object.entries(power || {}).map(([k, [v, ma, duty]]) => [k.replace(/_/g, ' '), v, ma, duty]).sort((a, b) => b[2] - a[2]);
  return rows.length ? html`<details><summary>Power, servo by servo</summary>
    <table class="d-limits d-power"><thead><tr><th>Servo</th><th>Voltage at the servo</th><th>Motor current</th><th>Drive</th></tr></thead>
      <tbody>${rows.map(([n, v, ma, duty]) => html`<tr><th>${n}</th><td>${v == null ? '' : `${v.toFixed(1)} V`}</td><td>${Math.round(ma)} mA</td><td>${duty.toFixed(0)}%</td></tr>`)}</tbody></table>
    <p class="muted small" style="margin:0">The servos measure this themselves, in steps of 6.5 mA, and nobody has checked it against a meter yet. It shows which joint works hardest, not what leaves the battery. Nothing on the duck measures the whole battery or its computer.</p></details>` : null;
}

function Limits() {
  return html`<details><summary>What stops the duck by itself</summary>
    <table class="d-limits"><tbody>
      <tr><th>Balancing</th><td>a lean over 20°, a hip twist over 22° (36° with the first zero-pose walk), or hips swinging by 20°</td></tr>
      <tr><th>Walking</th><td>a lean over 15°, a hip twist over 33°, or hips swinging by 28°</td></tr>
      <tr><th>Time</th><td>every move ends by itself, after 20 seconds at most</td></tr>
      <tr><th>Connection</th><td>Geas or the Wi-Fi gone during a move</td></tr>
      <tr><th>Battery</th><td>under 7.7 V no balancing or walking, under 7.4 V no standing up; a move ends under 7.0 V</td></tr>
      <tr><th>Heat</th><td>a servo at 45 °C (the beak at 60 °C): the move ends, and 10 seconds later the motors go off</td></tr>
      <tr><th>Motors off at once</th><td>a lean over 35°, servo readings lost for a quarter of a second, or a servo at 55 °C (the beak at 70 °C)</td></tr></tbody></table>
    <p class="muted small" style="margin:0">The first six end gently: the duck eases to its standing pose and holds it, motors on. This runs on the duck itself, 50 times a second.</p></details>`;
}

export function DuckControl({ duck, live, api, stopped }) {
  const [holding, setHolding] = useState(false);
  const [busy, setBusy] = useState(null);
  const [msg, setMsg] = useState(null);
  const [walk, setWalk] = useState(null);
  const [hand, setHand] = useState(false);
  const last = useRef(0);
  const d = live.duck || {}, g = live.guard || {}, sees = g.sees || {}, ph = sees.phase;
  useEffect(() => {
    let gone = false;
    api(`/api/ducks/${duck.id}/walks`).then((r) => { if (!gone) setWalk(r.ok ? (r.items.find((i) => i.in_use) || null) : null); });
    return () => { gone = true; };
  }, [duck.id, d.posture]);
  const off = d.posture === 'limp' || ph === 'off';
  const moving = ['armed', 'rising', 'balance', 'walk', 'easing'].includes(ph);
  // Ask again after the motors were off, and after a while without a move.
  useEffect(() => { if (off) setHolding(false); }, [off]);
  useEffect(() => {
    if (!holding) return undefined;
    last.current = Date.now();
    const t = setInterval(() => { if (Date.now() - last.current > HOLD_FOR) setHolding(false); }, 1000);
    return () => clearInterval(t);
  }, [holding]);
  useEffect(() => { if (ph !== 'walk' && ph !== 'armed') setHand(false); }, [ph]);
  const why = (what) => (stopped ? 'Stop all is on. Reset it in the banner above first.' : !g.on ? g.why || 'The automatic stop is starting on the duck…'
    : what === 'stand' && ph === 'sit' ? null : sees.no?.[NEEDS[what] || what] ?? null);
  const go = async (what, seconds) => {
    if (busy && what !== 'stop') return;
    last.current = Date.now();
    setBusy(what);
    setMsg(null);
    if (what === 'drive') setHand(true);
    const r = await api(`/api/ducks/${duck.id}/do`, { do: what, seconds, holding });
    setBusy(null);
    if (!r.ok) { setMsg(r.error); setHand(false); }
  };
  const may = (what) => holding && !busy && !moving && !why(what);
  const keys = useRef(null);
  keys.current = (e) => {
    if (e.repeat || e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) && e.target.type !== 'checkbox') return;
    if (e.key === ' ' && moving) { e.preventDefault(); go('stop'); return; }
    const m = MOVES.find((x) => x[3] && x[3] === e.key.toUpperCase());
    if (m && may(m[0])) { e.preventDefault(); go(m[0], m[2]); }
  };
  useEffect(() => {
    const f = (e) => keys.current(e);
    addEventListener('keydown', f, true);
    return () => removeEventListener('keydown', f, true);
  }, []);
  const stale = live.age_ms == null || live.age_ms > 2000 || d.robotd_ok === false;
  const next = off ? 'stand' : 'balance';
  const reason = moving ? null : why(next);
  const m = g.last;
  return html`
    ${stale ? html`<div class="msg bad" role="status">${d.robotd_ok === false ? "The duck's control program is not answering, so these numbers may be old." : 'Waiting for the duck to send its state…'}${d.start_error ? ` It says: ${d.start_error}` : ''}</div>` : null}
    <${Stats} d=${d} />
    ${sees.off_in != null ? html`<div class="msg bad" role="alert"><b>Hold the duck.</b> A servo is too warm, so its motors go off in ${Math.ceil(sees.off_in)} seconds.</div>` : null}
    ${g.on && ph === 'off' ? html`<${Start} duck=${duck} api=${api} sees=${sees} />` : null}
    <section class="panel"><div class="row"><h2 class="grow">Commands</h2>
        <span class=${`chip ${g.on ? 'ok' : 'warn'}`} title=${g.why || ''}>${g.on ? 'Automatic stop on' : 'Automatic stop off'}</span>
        ${walk ? html`<span class="muted small">Walk in use: <a href=${`#/duck/${duck.id}/walks`}>${walk.name}</a></span>` : null}</div>
      <label class=${`b-tick d-hold${holding ? ' on' : ''}`}><input type="checkbox" checked=${holding} onChange=${(e) => setHolding(e.target.checked)} />
        <span><b>I am holding the duck by its body</b>, or it is in its stand. Fingers away from the legs.</span></label>
      <div class="d-moves">${MOVES.map(([what, label, sec, key]) => html`<button type="button" class=${`btn${what === next && (sec <= 2) ? ' primary' : ''}`} disabled=${!may(what)} title=${why(what) || ''}
          onClick=${() => go(what, sec)}>${label}${key ? html`<kbd>${key}</kbd>` : null}</button>`)}
        <button type="button" class="btn" disabled=${!holding || off || !g.on || busy === 'off'} onClick=${() => go('off')}>Motors off</button></div>
      <div class="row d-now" role="status"><button type="button" class="btn d-halt" disabled=${!(moving || ph === 'sit') && !['policy', 'walking'].includes(d.posture)} onClick=${() => go('stop')}>Stop, keep standing<kbd>Space</kbd></button>
        <span class="grow">${moving ? html`<b>${DOING[ph]}</b>${sees.left != null ? ` · ${sees.left.toFixed(1)} s left` : ''}` : reason || (holding ? (off ? 'Ready to stand up.' : 'It stands. Ready for a move.') : 'Say that you hold it, then press a command or its key.')}</span></div>
      ${msg ? html`<div class="msg bad" role="status">${msg}</div>` : null}
      ${m?.kind ? html`<p class="muted" style="margin:0">Last move: ${m.kind === 'walk' ? 'walked' : m.kind === 'sit' ? 'sat' : 'balanced'} ${m.seconds} s. Biggest lean ${m.tilt}°, hips ${m.left_hip}° and ${m.right_hip}°, warmest servo ${Math.round(m.warm)} °C. It ended because ${m.why}.</p>` : null}
      ${g.events?.length ? html`<ul class="d-events">${g.events.slice(-3).reverse().map((e) => html`<li key=${e.n} class=${e.bad ? 'bad' : ''}>${e.text}</li>`)}</ul>` : null}
      ${sees.lost_most && sees.lost_most.lost > 50 ? html`<p class="muted small" style="margin:0">Most lost readings since it started: ${sees.lost_most.name.replace(/_/g, ' ')}, ${sees.lost_most.lost} of ${sees.lost_most.of.toLocaleString()}. If one joint is always first, look at its cable.</p>` : null}
      <${Power} power=${sees.power} /><${Limits} /></section>
    ${hand && ph === 'walk' ? html`<${Drive} duck=${duck} live=${live} api=${api} />` : null}
    ${d.todo?.length ? html`<section class="panel"><h2>Needs a look</h2><ul class="b-ready">${d.todo.map((t) => html`<li><span class=${t.level === 'error' ? 'bad' : ''}>${t.level === 'error' ? '!' : '·'}</span><span class="two"><b>${t.msg}</b><small>${t.hint}</small></span></li>`)}</ul></section>` : null}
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
