// The duck's electronics in 3D: find a part, see what it does, how it fails and where to measure, and follow one kind of
// wire through the whole duck. Works without a duck; with one connected, its servos show their volts, heat and work.
// Facts and texts are in boards/duck.json; the HAT's parts and copper in boards/hat.json (scripts/hat_board.py).
import { html, useState, useEffect, useRef, useMemo } from './vendor/preact-htm.module.js';
import { boardView } from './boardview.js';

const VIEWS = [['duck', 'Whole duck'], ['head', 'HAT and Radxa'], ['imu', 'IMU board'], ['hub', 'Wire hub'], ['eyes', 'Camera and distance']];
const HOME = { hat: 'head', radxa: 'head', imu: 'imu', hub: 'hub', camera: 'eyes', tof: 'eyes' };
const IN = { hat: 'HAT', radxa: 'Radxa', imu: 'IMU board', hub: 'hub', camera: 'camera', tof: 'distance sensor' };
const NAMED = { duck: ['battery', 'switch', 'fuse', 'hub/', 'imu/', 'hat/', 'radxa/', 'camera/', 'speaker', 'tof/', 'neck_pitch', 'left_knee', 'right_knee'] };
const NECK = ['neck_pitch', 'head_pitch', 'head_yaw', 'mouth', 'head_roll'];
const KIND = { C: 'Capacitor', R: 'Resistor', D: 'Diode', FB: 'Noise filter', Y: 'Clock crystal', TP: 'Test point', Q: 'Transistor', L: 'Coil' };
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * Math.min(1, Math.max(0, t)));
const FINE = [0.38, 0.62, 0.36], HOT = [0.86, 0.3, 0.16];
// What colours the servos: value, its text, and how bad it is from 0 to 1.
const SHOWS = {
  volts: { name: 'Volts', of: (p) => p[0], text: (v) => `${v.toFixed(2)} V`, bad: (v, all) => (Math.max(...all) - v) / 0.4, key: 'green: like the best servo, red: 0.4 V or more below it' },
  heat: { name: 'Heat', of: (p) => p[3], text: (v) => `${Math.round(v)} °C`, bad: (v) => (v - 30) / 30, key: 'green: 30 °C, red: 60 °C' },
  work: { name: 'Work', of: (p) => p[2], text: (v) => `${Math.round(v)}%`, bad: (v) => v / 90, key: 'green: rests, red: pushes with all its force' },
};

let files = null;
const load = () => (files ||= Promise.all(['duck', 'hat'].map((n) => fetch(`boards/${n}.json`).then((r) => { if (!r.ok) throw new Error(`HTTP ${r.status}`); return r.json(); }))).then(([duck, hat]) => {
  duck.boards.hat = { ...hat, name: 'HAT (elec_RPI_Robot_HAT, D1)', what: "Sits on the Radxa. Makes its 5 V, talks to the servos, and has the sound and the small sensor plugs.",
    source: `From the maker's own board files: ${hat.source}. Every part, pad and copper track is where it is on the real one.` };
  return duck;
}).catch((e) => { files = null; throw e; }));

/** "Net-(J13-Pin_3)" and the like, in words. */
const wire = (n) => ({ GND: 'ground', '+BATT': 'battery plus', '+5V': '5 V', '+3V3': '3.3 V', '+1V8': '1.8 V' }[n] || n.replace(/^Net-\((.*)\)$/, '$1').replace(/Pin_|Pad/, 'pin ').replace(/~\{(.*?)\}/, '$1').replace('-', ' '));

/** Everything there is to say about one part. */
function facts(data, id) {
  const [b, ref] = id.includes('/') ? id.split('/') : ['duck', id];
  const a = data.about[b]?.[ref] || {}, board = data.boards[b];
  if (!ref) return { t: board.name, what: board.what, source: board.source, home: HOME[b] };
  const p = board?.parts.find((x) => x.ref === ref);
  if (!p) return { ...a, home: 'duck' };
  const out = { ...a, ref, value: p.value, where: IN[b], home: HOME[b], t: a.t || KIND[ref.replace(/\d+$/, '')] || p.value };
  if (b === 'hat') {
    const pins = new Map(p.pads.filter((q) => q[0] && q[6]).map((q) => [q[0], board.nets[q[6]]]));
    out.pins = [...pins].map(([n, net]) => [n, net]);
    const own = new Set([...pins.values()].filter((n) => !/^(GND|\+)/.test(n)));
    out.joined = board.parts.filter((x) => x.ref !== ref && x.fit && x.pads.some((q) => own.has(board.nets[q[6]]))).map((x) => x.ref).slice(0, 14);
  } else if (p.pins) out.pins = p.pins.map((n, i) => [String(i + 1), n]);
  return out;
}

function Part({ data, id, view, power, pick }) {
  const f = facts(data, id), p = power?.[id];
  return html`<div class="e-part" aria-live="polite"><div><h3>${f.t}</h3>${f.ref ? html`<small class="muted mono">${f.ref} on the ${f.where}${f.value && f.value !== f.t ? ` · ${f.value}` : ''}</small>` : null}</div>
    ${p ? html`<p class="e-live"><b>${p[0]?.toFixed(2)} V</b><b>${p[3] == null ? '' : `${Math.round(p[3])} °C`}</b><b>${Math.round(p[1])} mA in the motor</b><b>${Math.round(p[2])}% force</b></p>` : null}
    ${f.what ? html`<p>${f.what}</p>` : html`<p class="muted">A small part with no notes yet.</p>`}
    ${f.bad ? html`<p><b class="bad">When it fails</b><br />${f.bad}</p>` : null}
    ${f.check ? html`<p><b class="good">Check</b><br />${f.check}</p>` : null}
    ${f.pins?.length && f.pins.length <= 20 ? html`<p class="e-pins"><b>Pins</b><br />${f.pins.map(([n, net]) => html`<span><i>${n}</i>${wire(net)}</span>`)}</p>` : null}
    ${f.joined?.length ? html`<p><b>Wired to</b><br />${f.joined.map((r) => html`<button type="button" class="e-ref" onClick=${() => pick(`hat/${r}`)}>${r}</button>`)}</p>` : null}
    ${f.source ? html`<p class="muted small">${f.source}</p>` : null}
    ${f.home && f.home !== view ? html`<button type="button" class="btn" onClick=${() => pick(id, f.home)}>${f.home === 'duck' ? 'Show it in the duck' : 'Open its board'}</button>` : null}</div>`;
}

/** How much voltage is lost between the best servo and the HAT. */
function Neck({ power, pick }) {
  const v = (k) => power[k]?.[0], best = Math.max(...Object.values(power).map((p) => p[0] || 0)), end = v('head_roll');
  if (!end || !best) return null;
  const lost = best - end;
  return html`<section class="panel"><h2>Volts on the way to the head</h2>
    <p style="margin:0">${lost >= 0.25 ? html`<b class="bad">${lost.toFixed(2)} V are lost on the way.</b> If the HAT hangs on a head servo, the computer is at the end of this chain and feels it first when the motors pull. Push in the plugs where the volts drop, or give the HAT its own pair of power wires.`
      : html`<b class="good">Only ${lost.toFixed(2)} V are lost on the way.</b> The cables to the head are fine at this load.`}</p>
    <ol class="e-neck"><li><span>Best servo</span><b>${best.toFixed(2)} V</b></li>${NECK.map((k, i) => html`<li class=${(i ? v(NECK[i - 1]) : best) - v(k) >= 0.12 ? 'bad' : ''}><button type="button" class="e-ref" onClick=${() => pick(k, 'duck')}>${k.replace('_', ' ')}</button><b>${v(k)?.toFixed(2)} V</b></li>`)}</ol>
    <p class="muted small" style="margin:0">Averages of the last readings. One reading has steps of 0.1 V, so small differences mean nothing. The order of the head servos is a guess from these volts: follow the cables to be sure.</p></section>`;
}

export function DuckElectronics({ live }) {
  const [data, setData] = useState(null);
  const [err, setErr] = useState(null);
  const [view, setView] = useState('duck');
  const [pulled, setPulled] = useState(0.5);
  const [way, setWay] = useState(null);
  const [sel, setSel] = useState(null);
  const [show, setShow] = useState(null);
  const [tip, setTip] = useState(null);
  const [find, setFind] = useState('');
  const [fault, setFault] = useState(null);
  const canvas = useRef(null), tags = useRef(null), v3 = useRef(null), fns = useRef({});
  useEffect(() => { load().then(setData, (e) => setErr(`The drawing could not be read (${e.message}).`)); }, []);

  // The servos report volts in steps of 0.1: average the readings of the last quarter of a minute.
  const past = useRef({ at: 0, list: [] });
  const now = live?.phase === 'on' ? live.guard?.sees?.power : null;
  let power = null;
  if (now && Object.keys(now).length) {
    const P = past.current;
    if (Date.now() - P.at > 480) { P.at = Date.now(); P.list.push(now); if (P.list.length > 30) P.list.shift(); }
    const volts = (k) => { const V = P.list.map((o) => o[k]?.[0]).filter((x) => x > 0); return V.length ? V.reduce((a, c) => a + c, 0) / V.length : null; };
    power = Object.fromEntries(Object.entries(now).map(([k, p]) => [k, [volts(k), ...p.slice(1)]]));
  } else past.current.list = [];

  const pick = (id, to) => {
    if (!id) { setSel(null); v3.current?.select(null); return; }
    const home = HOME[id.split('/')[0]] || 'duck', next = to || (view === 'duck' ? 'duck' : home);
    if (next !== view) { setView(next); v3.current?.show(next, pulled); }
    setSel(id);
    v3.current?.select(id, true);
  };
  fns.current = { pick: (id) => { if (view === 'duck' && id && !id.endsWith('/')) { setSel(id); v3.current.select(id); } else { setSel(id || null); v3.current.select(id?.endsWith('/') ? null : id); } },
    hover: (id, x, y) => { setTip(id && !id.endsWith('/') ? { id, x, y } : null); if (canvas.current) canvas.current.style.cursor = id ? 'pointer' : 'grab'; } };
  useEffect(() => {
    if (!data) return undefined;
    let v;
    try { v = boardView(canvas.current, data, { pick: (i) => fns.current.pick(i), hover: (...a) => fns.current.hover(...a) }); } catch (e) { setErr(`The 3D view did not start (${e.message}).`); return undefined; }
    if (!v) { setErr('This computer cannot draw 3D here. The parts are in the list below.'); return undefined; }
    v3.current = v;
    v.show(view, pulled);
    return () => { v3.current = null; v.close(); };
  }, [data]);
  useEffect(() => { v3.current?.show(view, pulled); }, [view, pulled, data]);
  useEffect(() => { v3.current?.way(way); }, [way, data]);

  // Names over the parts, with a live number on the servos.
  const named = useMemo(() => {
    if (!data) return [];
    const nm = (id) => { const f = facts(data, id); return id.endsWith('/') ? f.t.replace(/ \(.*| V1.0A| ZERO 3W/g, '') : f.t; };
    if (view === 'duck') return [...new Set([...(show && power ? Object.keys(power) : []), ...(sel ? [sel] : []), ...NAMED.duck])].map((id) => [id, nm(id)]);
    const ids = Object.keys(data.about).filter((b) => HOME[b] === view).flatMap((b) => Object.keys(data.about[b]).map((r) => `${b}/${r}`));
    return [...new Set([...(sel && !sel.endsWith('/') ? [sel] : []), ...ids])].map((id) => [id, `${id.split('/')[1]} ${nm(id).split(/[,(]/)[0].trim()}`]);
  }, [data, view, sel, show, !power]);
  useEffect(() => {
    const m = new Map([...(tags.current?.children || [])].map((el) => [el.dataset.id, el]));
    v3.current?.labels(m);
  });
  useEffect(() => {
    if (!v3.current) return;
    const s = show && power && SHOWS[show], all = s ? Object.values(power).map(s.of).filter((x) => x != null) : [];
    v3.current.paint(s ? Object.fromEntries(Object.entries(power).filter(([, p]) => s.of(p) != null).map(([k, p]) => { const b = s.bad(s.of(p), all); return [k, (b < 0.5 ? mix(FINE, [0.85, 0.66, 0.25], b * 2) : mix([0.85, 0.66, 0.25], HOT, b * 2 - 1)).map((x) => Math.round(x * 50) / 50)]; })) : {});
  });

  if (err && !data) return html`<div class="msg bad" role="status">${err}</div>`;
  if (!data) return html`<p class="muted" role="status">Loading the drawing…</p>`;
  const words = find.trim().toLowerCase();
  const list = words ? [...Object.entries(data.boards).flatMap(([b, x]) => x.parts.filter((p) => p.fit !== false).map((p) => `${b}/${p.ref}`)), ...data.duck.items.filter((i) => i.t).map((i) => i.id)]
    .map((id) => [id, facts(data, id)]).filter(([, f]) => `${f.ref || ''} ${f.t} ${f.value || ''} ${f.where || ''}`.toLowerCase().includes(words)).slice(0, 24) : [];
  const scene = view === 'duck' ? data.duck : view === 'head' ? data.boards.hat : view === 'eyes' ? data.boards.camera : data.boards[view];
  return html`<section class="panel e-page"><div class="row"><div class="e-seg" role="group" aria-label="What to look at">${VIEWS.map(([k, n]) => html`<button type="button" aria-pressed=${view === k ? 'true' : 'false'} onClick=${() => { setSel(null); v3.current?.select(null); setView(k); }}>${n}</button>`)}</div>
      <span class="grow"></span>${power ? html`<div class="e-seg" role="group" aria-label="Live colours">${Object.entries(SHOWS).map(([k, s]) => html`<button type="button" aria-pressed=${show === k ? 'true' : 'false'} onClick=${() => { setShow(show === k ? null : k); if (view !== 'duck') setView('duck'); }}>${s.name}</button>`)}</div>` : html`<span class="muted small">Live volts and heat appear when the duck is connected.</span>`}</div>
    <div class="e-main"><div class="e-view"><canvas ref=${canvas} aria-label="The duck's electronics in 3D" role="img"></canvas>
        <div class="e-tags" ref=${tags} aria-hidden="true">${named.map(([id, n]) => html`<span key=${id} data-id=${id} class=${id === sel ? 'on' : ''}>${show && power?.[id] && SHOWS[show].of(power[id]) != null ? `${id.replace(/_/g, ' ')} ${SHOWS[show].text(SHOWS[show].of(power[id]))}` : n}</span>`)}</div>
        ${tip ? html`<span class="e-tip" style=${`left:${tip.x}px;top:${tip.y}px`}>${tip.id.startsWith('cable') ? 'Cable' : facts(data, tip.id).t}</span>` : null}
        ${err ? html`<div class="msg bad">${err}</div>` : null}
        <div class="e-tools">${view === 'duck' || view === 'head' ? html`<label>Take apart <input type="range" min="0" max="1" step="0.02" value=${pulled} onInput=${(e) => setPulled(+e.target.value)} /></label>` : null}
          ${view === 'duck' ? null : html`<button type="button" class="btn" onClick=${() => v3.current?.flip()}>Other side</button>`}
          <button type="button" class="btn" onClick=${() => { pick(null); v3.current?.reset(); }}>Whole view</button></div></div>
      <aside class="e-side">${sel ? html`<${Part} data=${data} id=${sel} view=${view} power=${power} pick=${pick} />` : html`<div class="e-part"><h3>${scene.name}</h3><p>${scene.what}</p><p class="muted small">${scene.source}</p><p class="muted small">Drag to turn, Shift and drag to move, scroll to come closer.</p></div>`}</aside></div>
    <div class="e-ways" role="group" aria-label="Follow one kind of wire"><span class="muted">Follow</span>${Object.entries(data.ways).map(([k, w]) => html`<button type="button" aria-pressed=${way === k ? 'true' : 'false'} onClick=${() => setWay(way === k ? null : k)}><i style=${`background:${w.color}`}></i>${w.name}</button>`)}</div>
    ${way ? html`<p class="muted" style="margin:0">${data.ways[way].what}</p>` : show && power ? html`<p class="muted small" style="margin:0">${SHOWS[show].name}, ${SHOWS[show].key}.</p>` : null}</section>
  ${power && past.current.list.length > 7 ? html`<${Neck} power=${power} pick=${pick} />` : null}
  <div class="e-cols"><section class="panel"><h2>Something does not work</h2>
      <div class="e-faults">${data.faults.map((f, i) => html`<div><button type="button" class="e-fault" aria-expanded=${fault === i ? 'true' : 'false'} onClick=${() => { setFault(fault === i ? null : i); if (fault !== i) pick(f.go[0], 'duck'); }}>${f.t}</button>
        ${fault === i ? html`<ol>${f.go.map((id) => html`<li><button type="button" class="e-ref" onClick=${() => pick(id, 'duck')}>${facts(data, id).t}</button>${facts(data, id).check ? html`<small>${facts(data, id).check}</small>` : null}</li>`)}</ol>` : null}</div>`)}</div>
      <p class="muted small" style="margin:0">The easiest to reach comes first. Battery out before you plug or unplug anything.</p></section>
    <section class="panel"><h2>Worth improving</h2><ul class="e-better">${data.better.map((b) => html`<li><b>${b.t}</b><span>${b.what}</span><button type="button" class="e-ref" onClick=${() => pick(b.at, 'duck')}>Show where</button></li>`)}</ul></section></div>
  <section class="panel"><h2>Find a part</h2><div class="field" style="max-width:420px;flex:none"><label for="efind">Its printed name, such as U9, or what it does</label><input id="efind" type="text" value=${find} spellcheck="false" onInput=${(e) => setFind(e.target.value)} /></div>
    ${words ? html`<ul class="e-list">${list.map(([id, f]) => html`<li><button type="button" class="e-ref" onClick=${() => { pick(id, f.home); canvas.current?.scrollIntoView({ block: 'center', behavior: 'smooth' }); }}>${f.ref || f.t}</button><span>${f.ref ? f.t : ''}${f.where ? html`<small class="muted"> on the ${f.where}</small>` : ''}</span></li>`)}</ul>${list.length ? null : html`<p class="muted" style="margin:0">Nothing with that name.</p>`}` : null}</section>`;
}
