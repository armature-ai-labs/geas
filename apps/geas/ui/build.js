// SPDX-License-Identifier: Apache-2.0
// Build a duck: from a box of parts to the check before a first walk. What may be marked done is decided in
// service/src/guide.rs; these screens show it. Nothing here moves a robot: the walk starts in the duck's own Studio.
import { html, useState, useEffect, useRef, useCallback } from './vendor/preact-htm.module.js';
import { guideView } from './guideview.js';

const tauri = window.__TAURI__?.core;
const SOURCE = { kit: 'In the kit', check: 'Check your kit', print: 'You print', buy: 'You buy', tool: 'Tool', optional: 'Optional' };
const EMPTY = 'The guide is not answering. Close Geas and open it again.';

/** The guide and how far it is. `change` saves one change and says what went wrong, if anything. */
export function useBuild(api) {
  const [g, set] = useState(null);
  const [error, setError] = useState(null);
  const load = useCallback(async () => { const r = await api('/api/build'); if (r.ok) set(r); else setError(r.error); }, [api]);
  useEffect(() => { load(); }, [load]);
  const change = useCallback(async (c) => {
    const r = await api('/api/build', c);
    if (r.ok) { set(r); setError(null); } else setError(r.error);
    return r.ok;
  }, [api]);
  return { g, error, change, clear: () => setError(null), load };
}

/** A page of the guide's authors, in the default browser. */
function Page({ g, name, children }) {
  const go = (e) => { if (tauri) { e.preventDefault(); tauri.invoke('open_guide_link', { name }).catch(() => {}); } };
  return html`<a href=${g.links[name]} target="_blank" rel="noopener noreferrer" onClick=${go}>${children}</a>`;
}

function Credit({ g }) {
  return html`<section class="panel"><h2>Whose work this is</h2>
    <p class="muted" style="margin:0">${g.credit}</p>
    <div class="row b-links"><${Page} g=${g} name="cad">Manual and 3D model<//><${Page} g=${g} name="playlist">Videos (Chinese)<//><${Page} g=${g} name="replica">microduck-replica<//><${Page} g=${g} name="pollen">Pollen Robotics<//><${Page} g=${g} name="licence">Licence<//></div></section>`;
}

const Mark = ({ state }) => html`<span class="b-mark ${state}" aria-hidden="true">${state === 'done' ? '✓' : ''}</span>`;
const wait = (g) => (g.battery ? null : 'First check your battery');

/** Every row of the overview: where it leads and how far it is. */
function rows(g) {
  const part = (id) => g.steps.filter((s) => s.stage === id);
  const range = (ss) => `Steps ${ss[0].n} to ${ss[ss.length - 1].n}`;
  const out = [
    { title: 'Check your battery', href: '#/build/battery', done: !!g.battery, sub: g.battery ? `${g.batteries.find((b) => b.id === g.battery).name}: the guide shows its wiring` : 'There are two kinds, with different wiring' },
    { title: 'Get the parts', href: '#/build/parts', done: g.missing === 0, sub: g.missing ? `${g.missing} ${g.missing === 1 ? 'line' : 'lines'} not ticked yet` : 'You have everything' },
  ];
  for (const st of g.stages) {
    const ss = part(st.id), n = ss.filter((s) => s.done).length, next = ss.find((s) => !s.done) || ss[0];
    out.push({ title: st.title, href: `#/build/step/${next.n}`, done: n === ss.length, sub: `${range(ss)}${n && n < ss.length ? ` · ${n} of ${ss.length} done` : ''}` });
  }
  out.push({ title: 'SD card and Wi-Fi', href: '#/build/card', done: g.walk.connected === true, sub: 'Write the card, then connect the duck to Geas' });
  out.push({ title: 'Check, then walk', href: '#/build/walk', done: false, sub: 'Servos, neck and balance sensor, then the first steps' });
  return out;
}

export function buildState(g) {
  if (!g?.started) return null;
  return g.next ? (g.battery || g.done ? `Step ${g.next} of ${g.total}` : 'Just started') : 'Built';
}

function ServoMap({ fitted }) {
  const at = { 30: [180, 150], 31: [180, 112], 32: [180, 74], 33: [180, 36], 34: [262, 74] };
  [[132, 196], [104, 232], [104, 272], [104, 312], [104, 352]].forEach((p, i) => { at[10 + i] = p; at[20 + i] = [360 - p[0], p[1]]; });
  const line = (a, b) => html`<line x1=${a[0]} y1=${a[1]} x2=${b[0]} y2=${b[1]} />`;
  const pairs = [[30, 31], [31, 32], [32, 33], [32, 34], ...[10, 20].flatMap((k) => [0, 1, 2, 3].map((i) => [k + i, k + i + 1]))];
  return html`<svg class="b-map" viewBox="0 0 360 392" role="img" aria-label=${`${fitted.length} of 15 servos fitted: ${fitted.join(', ') || 'none yet'}`}>
    <g class="ln">${pairs.map(([a, b]) => line(at[a], at[b]))}${[30, 10, 20].map((k) => line(at[k], [180, 196]))}</g>
    <rect x="154" y="182" width="52" height="28" rx="6" /><text x="180" y="200" text-anchor="middle">hub</text>
    ${Object.entries(at).map(([id, [x, y]]) => html`<g class=${fitted.includes(+id) ? 'on' : ''}><circle cx=${x} cy=${y} r="15" /><text x=${x} y=${y + 4} text-anchor="middle">${id}</text></g>`)}
    ${[['head', 180, 14, 'middle'], ['jaw', 284, 78, 'start'], ['neck', 202, 136, 'start'], ['right leg', 104, 386, 'middle'], ['left leg', 256, 386, 'middle']].map(([t, x, y, a]) => html`<text class="nm" x=${x} y=${y} text-anchor=${a}>${t}</text>`)}</svg>`;
}

function Overview({ g, change }) {
  const sure = useRef(false);
  const [ask, setAsk] = useState(false);
  const list = rows(g);
  const at = list.findIndex((r) => !r.done && r.title !== 'Get the parts');
  const now = list[at];
  const step = g.steps.find((s) => s.n === g.next);
  const title = at >= 2 && at < 8 && step ? `Step ${step.n}: ${step.title}` : now.title;
  const again = () => { if (!sure.current) { sure.current = true; setAsk(true); return; } sure.current = false; setAsk(false); change({ reset: true }); };
  return html`<main>
    <div><h1>Build a duck</h1><p class="lede">From a box of parts to a first walk, in ${g.total} steps. Your progress is kept on this computer.</p></div>
    <section class="panel b-now"><div class="row"><div class="grow"><div class="muted small">${g.started ? 'Next' : 'Start here'}</div><h2 class="b-big">${title}</h2></div>
      <a class="btn primary" href=${now.href} onClick=${() => !g.started && change({ start: true })}>${g.started ? 'Continue' : 'Start'}</a></div></section>
    <div class="b-cols"><section class="panel b-list">${list.map((r, i) => html`<a class="b-row ${i === at ? 'now' : ''}" href=${r.href} aria-current=${i === at ? 'step' : undefined}>
        <${Mark} state=${r.done ? 'done' : i === at ? 'now' : ''} /><span class="two"><span>${r.title}</span><small>${r.sub}</small></span>${r.done ? html`<span class="sr">done</span>` : null}</a>`)}</section>
      <div class="b-side"><section class="panel"><h2>${g.fitted.length} of ${g.servos} servos fitted</h2><p class="muted small" style="margin:0">Each number is a servo's ID.</p><${ServoMap} fitted=${g.fitted} /></section>
        <section class="panel"><h2>Before you start</h2><ul class="b-ul">${g.before.map((t) => html`<li>${t}</li>`)}</ul></section></div></div>
    <${Credit} g=${g} />
    ${g.started ? html`<div class="row"><button type="button" class="btn" onClick=${again}>${ask ? 'Press again to clear all progress' : 'Start over'}</button></div>` : null}
  </main>`;
}

/** Simple drawings of the two batteries, to tell them apart. */
function BatteryPicture({ id }) {
  return id === 'np-f550'
    ? html`<svg viewBox="0 0 200 120" role="img" aria-label="A flat block with three small metal contacts"><rect x="44" y="14" width="112" height="92" rx="8" class="a" /><rect x="58" y="30" width="84" height="46" rx="3" class="b" /><text x="100" y="58" text-anchor="middle">NP-F550</text>${[72, 94, 116].map((x) => html`<rect x=${x} y="94" width="12" height="6" class="m" />`)}</svg>`
    : html`<svg viewBox="0 0 200 120" role="img" aria-label="Two round cells side by side, with a red and a black wire and a yellow plug"><rect x="14" y="22" width="106" height="34" rx="9" class="a" /><rect x="14" y="60" width="106" height="34" rx="9" class="a" /><path d="M120 46C140 46 140 50 158 52" class="r" /><path d="M120 72C140 72 140 66 158 64" class="k" /><rect x="158" y="44" width="30" height="28" rx="4" class="y" /><text x="67" y="44" text-anchor="middle">18650</text><text x="67" y="82" text-anchor="middle">18650</text></svg>`;
}

function Battery({ g, change }) {
  const [pick, setPick] = useState(g.battery);
  const [ticks, setTicks] = useState(g.battery ? [true, true, true] : []);
  const [warned, setWarned] = useState(false);
  const b = g.batteries.find((x) => x.id === pick);
  const choose = (id) => { setPick(id); setTicks(id === g.battery ? [true, true, true] : []); setWarned(false); };
  const undone = g.battery && pick !== g.battery && g.steps.some((s) => s.wired && s.done);
  const save = async () => {
    if (undone && !warned) { setWarned(true); return; }
    if (await change({ battery: pick, checked: true })) location.hash = '#/build';
  };
  return html`<main>
    <div><a href="#/build">Build a duck</a><h1>Check your battery</h1><p class="lede">The duck can be wired in two ways, and your battery decides which one. Look at the battery itself before you choose: the two wirings must not be mixed.</p></div>
    <div class="grid" role="group" aria-label="Which battery do you have?">${g.batteries.map((x) => html`<button type="button" class="panel b-bat" aria-pressed=${pick === x.id ? 'true' : 'false'} onClick=${() => choose(x.id)}>
      <${BatteryPicture} id=${x.id} /><b>${x.name}</b><span>${x.looks}</span><span class="muted small">${x.size}</span></button>`)}</div>
    ${b ? html`<section class="panel"><h2>Hold it in your hand and check</h2>
      ${b.checks.map((c, i) => html`<label class="b-tick"><input type="checkbox" checked=${!!ticks[i]} onChange=${(e) => setTicks(b.checks.map((_, k) => (k === i ? e.target.checked : !!ticks[k])))} /><span>${c}</span></label>`)}
      <p class="muted" style="margin:0">Your wiring: ${b.path}</p>
      ${b.pending ? html`<div class="msg"><b>Not finished yet.</b> ${b.pending}</div>` : null}
      ${undone && warned ? html`<div class="msg bad" role="alert">You already did wiring steps for the other battery. Those steps will be open again, because the wiring is different. Take the old wiring out first.</div>` : null}
      <div class="row"><button type="button" class="btn primary" disabled=${!b.checks.every((_, i) => ticks[i])} onClick=${save}>${undone && warned ? 'Yes, switch the wiring' : `Use the ${b.name} wiring`}</button></div></section>` : null}
    <section class="panel"><h2>Yours looks different?</h2><p class="muted" style="margin:0">Stop here and ask us. Another battery may not fit, or may give too much voltage for the servos.</p></section>
  </main>`;
}

function Parts({ g, change }) {
  const [show, setShow] = useState('all');
  const filters = [['all', 'Everything'], ['miss', 'Not ticked'], ['kit', 'In the kit'], ['print', 'To print'], ['buy', 'To buy']];
  const fits = (p) => show === 'all' || (show === 'miss' ? !p.have && p.source !== 'optional' && p.source !== 'tool' : show === 'kit' ? p.source === 'kit' || p.source === 'check' : p.source === show);
  const groups = [...new Set(g.parts.map((p) => p.group))].map((n) => [n, g.parts.filter((p) => p.group === n && fits(p))]).filter(([, ps]) => ps.length);
  return html`<main>
    <div><a href="#/build">Build a duck</a><h1>Get the parts</h1><p class="lede">Tick what you have. "In the kit" means the kit from Armature's shop. "Check your kit" means we are not sure that it is in yours.</p></div>
    <div class="stats"><div class="stat"><b>In the kit</b><small>Servos, boards, camera, distance sensor, speaker, battery, charger, fuse, switch, cables and wire, the servo ID board, bearings and screws</small></div><div class="stat"><b>You print</b><small>28 pieces: about 68 g PETG, 165 g PLA and 37 g TPU</small></div><div class="stat"><b>You buy</b><small>7 plates, best in metal, and a microSD card</small></div></div>
    ${wait(g) ? html`<div class="msg">A few parts depend on your battery. <a href="#/build/battery">Check your battery</a> to see them too.</div>` : null}
    <div class="row" role="group" aria-label="Show">${filters.map(([k, t]) => html`<button type="button" class="btn b-pick" aria-pressed=${show === k ? 'true' : 'false'} onClick=${() => setShow(k)}>${t}</button>`)}<span class="grow"></span><span class="muted" role="status">${g.missing ? `${g.missing} not ticked` : 'You have everything'}</span></div>
    ${groups.map(([n, ps]) => html`<section class="panel scroll"><h2>${n}</h2><table class="t b-parts"><thead><tr><th scope="col">Have it</th><th scope="col">Part</th><th scope="col">Quantity</th><th scope="col">Details</th><th scope="col">Where from</th></tr></thead>
      <tbody>${ps.map((p) => html`<tr key=${p.id}><td><input type="checkbox" aria-label=${`I have: ${p.name}`} checked=${p.have} onChange=${(e) => change({ have: p.id, on: e.target.checked })} /></td><th scope="row">${p.name}</th><td class="mono">${p.qty}</td><td class="muted">${p.about}</td><td><span class="chip">${SOURCE[p.source]}</span></td></tr>`)}</tbody></table></section>`)}
    ${groups.length ? null : html`<p class="muted">Nothing here.</p>`}
    <section class="panel"><h2>Print files</h2><p class="muted" style="margin:0">They belong to the authors of the original build and are not part of Geas. Their licence allows personal use, not commercial use. Pick the Feetech HD-1910 version: parts for the other servo do not fit.</p><div><${Page} g=${g} name="cad">Open the authors' page<//></div></section>
  </main>`;
}

function Sketch({ g, n }) {
  const canvas = useRef(null), view = useRef(null);
  const [apart, setApart] = useState(70);
  const [none, setNone] = useState(false);
  useEffect(() => {
    try { view.current = guideView(canvas.current); } catch { view.current = null; }
    if (!view.current) setNone(true);
    return () => view.current?.close();
  }, []);
  useEffect(() => { view.current?.show(g.steps, n, apart / 100); }, [g.steps, n, apart]);
  const step = g.steps.find((s) => s.n === n);
  if (none) return null;
  return html`<section class="panel b-sketch"><canvas ref=${canvas} role="img" aria-label=${`Sketch of the duck at step ${n}: ${step.title}`}></canvas>
    <div class="row"><label for="apart">Take it apart</label><input id="apart" type="range" min="0" max="100" value=${apart} onInput=${(e) => setApart(+e.target.value)} /></div>
    <p class="muted small" style="margin:0"><i class="b-key new"></i>New in this step <i class="b-key here"></i>Also used here. Our own simple sketch: shapes and places are rough. Drag to turn it, scroll to come closer. For the real parts, see the <${Page} g=${g} name="cad">authors' 3D model<//>.</p></section>`;
}

function Check({ c, i, n, change }) {
  const [v, setV] = useState(c.answer == null ? '' : String(c.answer));
  useEffect(() => { setV(c.answer == null ? '' : String(c.answer)); }, [c.answer]);
  const give = (value) => change({ step: n, check: c.id, value });
  const id = `check-${c.id}`;
  const lo = -4, hi = 14, at = (x) => `${Math.max(0, Math.min(100, ((x - lo) / (hi - lo)) * 100))}%`;
  return html`<section class="panel"><h2>${i + 1}. ${c.title}</h2>
    ${c.kind === 'tick' ? html`<label class="b-tick"><input type="checkbox" checked=${c.answer === true} onChange=${(e) => give(e.target.checked)} /><span>${c.text}</span></label>` : html`<p class="muted" style="margin:0">${c.text}</p>`}
    ${c.kind === 'short' ? html`<div class="row" role="group" aria-label="What does the meter do?">${[['climbs', 'It climbs, or reads high'], ['zero', 'It stays near zero']].map(([k, t]) => html`<button type="button" class="btn b-pick" aria-pressed=${c.answer === k ? 'true' : 'false'} onClick=${() => give(k)}>${t}</button>`)}</div>` : null}
    ${c.kind === 'volts' ? html`<form class="row" onSubmit=${(e) => { e.preventDefault(); give(v); }}><label for=${id}>Your meter says</label><input class="b-num" id=${id} type="text" inputmode="decimal" autocomplete="off" value=${v} onInput=${(e) => setV(e.target.value)} /><span>volts</span><button class="btn" type="submit" disabled=${!v.trim()}>Check it</button></form>
      <div class="b-scale" aria-hidden="true"><i class="ok" style=${`left:${at(c.low)};width:calc(${at(c.high)} - ${at(c.low)})`}></i>${typeof c.answer === 'number' ? html`<i class="pin" style=${`left:${at(c.answer)}`}></i>` : null}<small style=${`left:${at(0)}`}>0 V</small><small class="ok" style=${`left:${at((c.low + c.high) / 2)}`}>${c.label}</small></div>` : null}
    ${c.says ? html`<p class="b-says ${c.level}" role="status">${c.says}</p>` : null}</section>`;
}

function Step({ g, n, change, clear }) {
  const s = g.steps.find((x) => x.n === n);
  const [laid, setLaid] = useState({});
  useEffect(() => { setLaid({}); clear(); scrollTo(0, 0); }, [n]);
  if (!s) return html`<main><h1>No such step</h1><a href="#/build">Build a duck</a></main>`;
  const stage = g.stages.find((x) => x.id === s.stage), ss = g.steps.filter((x) => x.stage === s.stage);
  const lay = [...(s.lay || []), ...(s.bearings || []).map((b) => `${b.qty} × ${b.size}`), ...(s.screws || []).map((b) => `${b.qty} screws, ${b.size}`)];
  const go = (k) => { location.hash = k < 1 || k > g.total ? '#/build' : `#/build/step/${k}`; };
  const done = async () => { if (s.done || await change({ step: n, done: true })) go(n + 1); };
  const noBattery = s.wired && !g.battery;
  const pending = s.stage === 'trunk' || n === 14 ? g.batteries.find((b) => b.id === g.battery)?.pending : null;
  return html`<main>
    <div class="row" style="align-items:flex-end"><div class="grow"><a href="#/build">Build a duck</a> <span class="muted small">${stage.title}</span><h1>${n}. ${s.title}</h1></div>
      <button type="button" class="btn" onClick=${() => go(n - 1)}>Back</button>
      <button type="button" class="btn primary" disabled=${!!s.blocked} onClick=${done}>${s.done ? 'Next step' : n === g.total ? 'Done' : 'Done, next step'}</button></div>
    ${s.blocked ? html`<div class="msg" role="status">${s.blocked} ${noBattery ? html`<a href="#/build/battery">Check your battery</a>` : null}</div>` : null}
    ${pending ? html`<div class="msg"><b>Not finished yet.</b> ${pending}</div>` : null}
    ${s.warn && !noBattery ? html`<div class="msg bad"><b>Careful.</b> ${s.warn}</div>` : null}
    <div class="b-cols"><div class="b-main">
      ${noBattery ? html`<section class="panel"><h2>This step depends on your battery</h2><p class="muted" style="margin:0">Look at your battery first. Then the guide shows the wiring that belongs to it.</p><div><a class="btn primary" href="#/build/battery">Check your battery</a></div></section>` : html`
      <section class="panel"><h2>What to do</h2><ol class="b-do">${s.do.map((t) => html`<li>${t}</li>`)}</ol>
        ${s.note ? html`<p class="muted" style="margin:0">${s.note}</p>` : null}
        <div class="row b-links">${(s.video || []).map((v, i, a) => html`<${Page} g=${g} name=${v}>${a.length > 1 ? `Video ${i + 1} (Chinese)` : 'Watch the video (Chinese)'}<//>`)}
          ${s.link ? html`<${Page} g=${g} name=${s.link}>Armature's full wiring guide<//>` : null}
          <span class="muted small">${s.missing ? 'Not in the original manual' : s.manual ? `Original manual, step ${s.manual}` : ''}</span></div></section>
      ${(s.checks || []).map((c, i) => html`<${Check} key=${`${n}-${c.id}`} c=${c} i=${i} n=${n} change=${change} />`)}`}
      ${s.show && !noBattery ? html`<${Sketch} g=${g} n=${n} />` : null}
    </div><div class="b-side">
      ${lay.length && !noBattery ? html`<section class="panel"><h2>Lay these out first</h2>${lay.map((t) => html`<label class="b-tick" key=${t}><input type="checkbox" checked=${!!laid[t]} onChange=${(e) => setLaid({ ...laid, [t]: e.target.checked })} /><span>${t}</span></label>`)}</section>` : null}
      ${s.pins ? html`<section class="panel"><h2>Which pin is which</h2><table class="t"><thead><tr><th scope="col">Socket</th><th scope="col">Pin 1</th><th scope="col">Pin 2</th><th scope="col">Pin 3</th></tr></thead><tbody><tr><th scope="row">1.2 mm</th><td>Ground</td><td>Power</td><td>Data</td></tr><tr><th scope="row">2.0 mm</th><td>Data</td><td>Power</td><td>Ground</td></tr></tbody></table></section>` : null}
      <nav class="panel b-list" aria-label=${stage.title}>${ss.map((x) => html`<a class="b-row ${x.n === n ? 'now' : ''}" href=${`#/build/step/${x.n}`} aria-current=${x.n === n ? 'step' : undefined}><span class="mono">${x.n}</span><span class="grow">${x.title}</span>${x.done ? html`<span class="b-done">done</span>` : null}</a>`)}</nav>
      ${s.done ? html`<button type="button" class="btn" onClick=${() => change({ step: n, done: false })}>Mark as not done</button>` : null}
    </div></div>
  </main>`;
}

function Card({ g, change, ducks }) {
  return html`<main>
    <div><a href="#/build">Build a duck</a><h1>SD card and Wi-Fi</h1><p class="lede">The duck's computer starts from a microSD card. Write it once, then bring the duck onto your Wi-Fi.</p></div>
    <section class="panel"><h2>1. Write the card</h2><ol class="b-do"><li>Download the image that the guide names, and check it with its sha256 file.</li><li>Write it to a 32 or 64 GB card with balenaEtcher or Raspberry Pi Imager. Everything on the card is erased.</li><li>With the duck switched off and its battery out, push the card into the Radxa.</li></ol><div><${Page} g=${g} name="sdcard">Open the SD card guide<//></div></section>
    <section class="panel"><h2>2. Bring it onto your Wi-Fi</h2><ol class="b-do"><li>Put the duck on its stand, or hold it, and switch it on.</li><li>On this computer, join the Wi-Fi called Microduck-Hotspot. The guide has its password.</li><li>Open 10.42.0.1:8000 in your browser, go to More, then Wi-Fi Settings, and choose your own network.</li></ol></section>
    <section class="panel"><h2>3. Add it to Geas</h2><p class="muted" style="margin:0">${ducks.length ? `Geas knows ${ducks.map((d) => d.nickname).join(', ')}.` : 'Geas has no duck yet.'}</p>
      <div class="row"><a class="btn ${ducks.length ? '' : 'primary'}" href="#/add">Add hardware</a></div>
      <label class="b-tick"><input type="checkbox" checked=${g.walk.connected === true} disabled=${!ducks.length} onChange=${(e) => change({ walk: 'connected', value: e.target.checked })} /><span>My new duck is in Geas</span></label>
      <div><a class="btn primary" href="#/build/walk">Next: check, then walk</a></div></section>
  </main>`;
}

const LEVEL = { ok: 'ok', bad: 'bad', unknown: '' };
function Walk({ g, change, ducks, api, openDuck, refreshOpen, StopDuck, openIds }) {
  const [id, setId] = useState(ducks[0]?.id);
  const duck = ducks.find((d) => d.id === id) || ducks[0];
  const [r, setR] = useState(null);
  const [busy, setBusy] = useState(false);
  useEffect(() => { setR(null); }, [duck?.id]);
  const look = async () => { setBusy(true); setR(await api(`/api/ducks/${duck.id}/ready`)); setBusy(false); };
  const w = g.walk, tick = (k, t) => html`<label class="b-tick"><input type="checkbox" checked=${w[k] === true} onChange=${(e) => change({ walk: k, value: e.target.checked })} /><span>${t}</span></label>`;
  const studio = async () => { await openDuck(duck); refreshOpen(); };
  const built = !g.next, fine = r?.ok && r.ready.ok;
  const why = !built ? `Finish step ${g.next} first.` : !duck ? 'Add your duck to Geas first.' : !fine ? 'Do the reading in part 1 first. Every line has to be green.' : !g.walk_ok ? 'Finish parts 2 and 3 first.' : null;
  return html`<main>
    <div class="row" style="align-items:flex-end"><div class="grow"><a href="#/build">Build a duck</a><h1>Check, then walk</h1><p class="lede">A reversed servo or a tilted balance sensor can make a good walk fail. Find that here, before you train anything.</p></div>${duck ? html`<${StopDuck} duck=${duck} open=${openIds.includes(duck.id)} />` : null}</div>
    <div class="b-cols"><div class="b-main">
      <section class="panel"><h2>1. Is everything there?</h2>
        ${duck ? html`<div class="row">${ducks.length > 1 ? html`<label for="b-duck">Duck</label><select id="b-duck" value=${duck.id} onChange=${(e) => setId(e.target.value)}>${ducks.map((d) => html`<option value=${d.id}>${d.nickname}</option>`)}</select>` : null}
          <button type="button" class="btn ${fine ? '' : 'primary'}" disabled=${busy} onClick=${look}>${busy ? 'Reading…' : r ? 'Read again' : `Read ${duck.nickname}`}</button><span class="muted small">Geas only reads. It sends the duck no commands.</span></div>` : html`<p class="muted" style="margin:0">Geas has no duck yet. <a href="#/build/card">SD card and Wi-Fi</a></p>`}
        ${r && !r.ok ? html`<div class="msg bad" role="status">${r.error}</div>` : null}
        ${r?.ok ? html`<ul class="b-ready" role="status">${r.ready.lines.map((l) => html`<li><span class="dot ${LEVEL[l.level]}"></span><span class="two"><span>${l.title}</span>${l.detail ? html`<small>${l.detail}</small>` : null}</span><span class="sr">${l.level}</span></li>`)}${r.ready.hottest_c == null ? null : html`<li><span class="dot"></span><span>Warmest servo: ${Math.round(r.ready.hottest_c)} °C</span></li>`}</ul>` : null}
        ${tick('stall', "Stall protection is on. It comes switched off, and without it a jammed servo can burn out. In the duck's Studio: evaluation page, Harden Servo Protection.")}</section>
      <section class="panel"><h2>2. Which way does the neck lean?</h2><p class="muted" style="margin:0">Hold the duck. In its Studio, let it stand, and look from the side. Look at the neck, not the head: the head can look level even when the neck is wrong.</p>
        ${tick('held', 'I am holding the duck, or it is on its stand')}
        <div class="row" role="group" aria-label="Which way does the neck lean?">${[['back', 'Back, toward the tail'], ['forward', 'Forward']].map(([k, t]) => html`<button type="button" class="btn b-pick" disabled=${!w.held} aria-pressed=${w.neck === k ? 'true' : 'false'} onClick=${() => change({ walk: 'neck', value: k })}>${t}</button>`)}</div>
        ${w.neck === 'back' ? html`<p class="b-says ok" role="status">Good. The neck servos turn the right way.</p>` : null}
        ${w.neck === 'forward' ? html`<p class="b-says bad" role="status">Servo 30 is probably reversed. Switch torque off, flip its direction on the Servos page of the duck's Studio, write the calibration to the duck, and look again. Then check servo 31 the same way.</p>` : null}</section>
      <section class="panel"><h2>3. Level the balance sensor</h2><p class="muted" style="margin:0">Do IMU Setup in the duck's Studio, with the duck standing. It is good when the error is under 1°.</p>${tick('imu', 'IMU Setup is done, and the error is under 1°')}</section>
      <section class="panel b-now"><h2>4. First walk</h2><ol class="b-do"><li>Put the duck on a flat floor that is not slippery, with your hands ready.</li><li>In the duck's Studio, check that the Walk slot holds the walk you want to try.</li><li>Press Start once. It stands. Wait until it is still.</li><li>Press Start again. Now the walk is in control: leave the duck alone for 60 seconds.</li><li>Then push the stick forward, gently.</li></ol>
        <div class="row"><button type="button" class="btn primary" disabled=${!!why} onClick=${studio}>Open ${duck ? `${duck.nickname}'s` : "the duck's"} Studio to walk</button><span class="muted small" role="status">${why || 'The duck walks from its own Studio. Its E-STOP works there, and here while it is open.'}</span></div></section>
    </div><div class="b-side">
      <section class="panel"><h2>Which walk?</h2><p class="muted" style="margin:0">Geas does not ship a walk for a real duck yet. The one on the original SD card is by kissqy and is free for personal use only, not for a company.</p><div class="row"><a class="btn" href="#/new">Train your own</a><a class="btn" href="#/deploy">Deploy to the duck</a></div></section>
      <section class="panel"><h2>Weigh it</h2><p class="muted" style="margin:0">With its battery, a finished duck weighs about 800 to 820 g. Write yours down: training works better with the real weight.</p></section>
      <section class="panel"><h2>It falls?</h2><p class="muted" style="margin:0">The guide lists what usually causes it, for each way of falling.</p><div><${Page} g=${g} name="walking">From built to walking<//></div></section></div></div>
  </main>`;
}

export function BuildPage(p) {
  const { route, build, ducks } = p;
  const { g, error, change, clear } = build;
  if (!g) return html`<main><h1>Build a duck</h1><p class="muted">${error ? EMPTY : 'Loading…'}</p></main>`;
  const [, , page, n] = route.split('/');
  const at = { g, change, clear, ducks };
  const view = page === 'battery' ? html`<${Battery} ...${at} />` : page === 'parts' ? html`<${Parts} ...${at} />`
    : page === 'step' ? html`<${Step} ...${at} n=${+n} />` : page === 'card' ? html`<${Card} ...${at} />`
    : page === 'walk' ? html`<${Walk} ...${at} api=${p.api} openDuck=${p.openDuck} refreshOpen=${p.refreshOpen} StopDuck=${p.StopDuck} openIds=${p.openIds} />` : html`<${Overview} ...${at} />`;
  return html`<div class="build">${error ? html`<div class="msg bad b-err" role="alert">${error}</div>` : null}${view}</div>`;
}
