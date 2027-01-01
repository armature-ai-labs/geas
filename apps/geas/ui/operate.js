// SPDX-License-Identifier: Apache-2.0
// Operate: type to a simulated duck and watch what it really does. The work is done by `geas operate`
// (crates/geas-cli/src/operate), which the desktop app runs; app/src-tauri/src/operate.rs carries the messages.
import { html, useState, useEffect, useRef, useCallback } from './vendor/preact-htm.module.js';
import { duckView } from './duckview.js';

const tauri = window.__TAURI__;
const call = (cmd, args) => tauri.core.invoke(cmd, args || {});
const TRY = ['Walk half a metre forward', 'Turn around', 'Look left, then nod', 'Come back to where you started'];
// The address of Geas's own engine.
const OURS = 'geas';
const OTHER = 'other';

// Choices for next time. Never a key.
const KEEP = 'geas.operate';
const kept = () => { try { return JSON.parse(localStorage.getItem(KEEP)) || {}; } catch { return {}; } };
const keep = (v) => { try { localStorage.setItem(KEEP, JSON.stringify(v)); } catch { /* not kept */ } };

// The conversation, built from the events in order.
export function conversation(events) {
  const out = [];
  let open = null, busy = null;
  for (const e of events) {
    if (e.ev === 'person') out.push({ kind: 'you', text: e.text });
    else if (e.ev === 'say') out.push({ kind: 'duck', text: e.text, by: e.by });
    else if (e.ev === 'thinking') busy = `Asking ${e.model}`;
    else if (e.ev === 'answered') { open = open || { answers: 0, seconds: 0, cost: 0 }; open.answers += 1; open.seconds += e.seconds; open.cost += e.cost || 0; open.model = e.model; }
    else if (e.ev === 'step_began') { out.push({ kind: 'step', skill: e.skill, going: true }); busy = 'The duck is moving'; }
    else if (e.ev === 'step') {
      const s = out.findLast((x) => x.kind === 'step' && x.going);
      if (s) Object.assign(s, e.report, { going: false });
    } else if (e.ev === 'switched') out.push({ kind: 'note', text: `${e.why}. Going on with ${e.to}.` });
    else if (e.ev === 'offer') out.push({ kind: 'offer', id: e.id, text: e.text });
    else if (e.ev === 'offer_answered') { const o = out.find((x) => x.kind === 'offer' && x.id === e.id); if (o) o.answer = e.yes; }
    else if (e.ev === 'emergency_stop') out.push({ kind: 'note', bad: true, text: 'Emergency stop.' });
    else if (e.ev === 'stood_up') out.push({ kind: 'note', text: 'Back at the start.' });
    else if (e.ev === 'problem') out.push({ kind: 'note', bad: true, text: e.text });
    else if (e.ev === 'done') {
      if (e.error) out.push({ kind: 'note', bad: true, text: e.error });
      if (open) out.push({ kind: 'meta', text: `${open.model} · thought for ${open.seconds.toFixed(1)} of ${e.seconds.toFixed(1)} s · ${e.tokens.toLocaleString()} tokens${open.cost ? ` · $${open.cost.toFixed(4)}` : ''}` });
      open = null; busy = null;
    }
  }
  return { items: out, busy };
}

const MARK = { reached: ['ok', '✓'], 'fell short': ['warn', '~'], 'fell over': ['bad', '✕'], 'stopped by the person': ['', '■'] };
function Item({ x, answer }) {
  if (x.kind === 'step') {
    const [cls, mark] = x.going ? ['', '…'] : MARK[x.result] || ['bad', '✕'];
    return html`<li class="op-step"><span class="op-mark ${cls}" aria-hidden="true">${mark}</span>
      <span><b>${x.going ? x.skill.replaceAll('_', ' ') : x.asked}</b>${x.going ? null : html`<br /><small>${x.result === 'reached' ? 'Measured' : x.result.charAt(0).toUpperCase() + x.result.slice(1)}: ${x.measured}</small>`}</span></li>`;
  }
  if (x.kind === 'offer') {
    return html`<li class="op-offer"><span>Keep this for next time? “${x.text}”</span>
      ${x.answer === undefined ? html`<span class="row"><button type="button" class="btn primary" onClick=${() => answer(x.id, true)}>Keep</button>
        <button type="button" class="btn" onClick=${() => answer(x.id, false)}>No</button></span>` : html`<small class="muted">${x.answer ? 'Kept' : 'Not kept'}</small>`}</li>`;
  }
  return html`<li class="op-${x.kind}${x.bad ? ' bad' : ''}">${x.kind === 'you' ? html`<span class="sr">You: </span>` : x.kind === 'duck' ? html`<span class="sr">Duck: </span>` : null}${x.text}</li>`;
}

function where(d) {
  if (!d?.position) return 'Starting the simulation';
  const { forward: x, left: y } = d.position, deg = Math.round((d.heading * 180) / Math.PI);
  const how = { fallen: 'Fallen over', stopped: 'Stopped', moving: 'Moving' }[d.status] || 'Standing';
  if (Math.hypot(x, y) < 0.05) return `${how} at its start${Math.abs(deg) > 4 ? `, turned ${Math.abs(deg)}° ${deg < 0 ? 'right' : 'left'}` : ''}`;
  return `${how} ${Math.abs(x).toFixed(2)} m ${x < 0 ? 'behind' : 'in front'}, ${Math.abs(y).toFixed(2)} m ${y < 0 ? 'right' : 'left'} of its start, turned ${Math.abs(deg)}° ${deg < 0 ? 'right' : 'left'}`;
}

function Picker({ providers, choice, setChoice, names, local, ask, onKey, chosen }) {
  const [key, setKey] = useState('');
  const [err, setErr] = useState(null);
  const p = providers.find((x) => x.id === choice.provider);
  const list = choice.provider === 'local' ? local.find((s) => s.url === choice.url)?.models || [] : names[choice.provider]?.models || [];
  const problem = names[choice.provider]?.error;
  const pick = (id) => setChoice({ ...choice, provider: id, model: choice.last?.[id] || '' });
  const model = (v) => setChoice({ ...choice, model: v, last: { ...choice.last, [choice.provider]: v } });
  const server = (url) => setChoice({ ...choice, url: url === OTHER ? 'http://' : url, model: local.find((s) => s.url === url)?.models[0] || '' });
  const save = async (e) => {
    e.preventDefault(); setErr(null);
    try { await call('models_key_set', { provider: p.id, key }); setKey(''); onKey(p.id); } catch (x) { setErr(String(x)); }
  };
  const spare = local.flatMap((s) => s.models.map((m) => ({ name: m, url: s.url })));
  return html`<section class="panel"><h2>Who thinks for the duck</h2>
    <div class="row"><div class="field small-field"><label for="op-where">Where</label>
      <select id="op-where" value=${choice.provider} onChange=${(e) => pick(e.target.value)}><option value="local">On this computer</option>
        ${providers.map((x) => html`<option value=${x.id}>${x.label}</option>`)}</select></div>
      ${choice.provider === 'local' && (local.length || choice.url) ? html`<div class="field small-field"><label for="op-server">Server</label>
        <select id="op-server" value=${local.some((s) => s.url === choice.url) ? choice.url : OTHER} onChange=${(e) => server(e.target.value)}>
          ${local.map((s) => html`<option value=${s.url}>${s.name}</option>`)}<option value=${OTHER}>Another address</option></select></div>` : null}
      ${p && !p.has_key ? null : html`<div class="field"><label for="op-model">Model</label>
        ${choice.provider === 'local' && choice.url === OURS && list.length ? html`<select id="op-model" value=${choice.model} onChange=${(e) => model(e.target.value)}>
          ${list.includes(choice.model) ? null : html`<option value=${choice.model}>${choice.model ? `${choice.model} (not there any more)` : 'Choose'}</option>`}
          ${list.map((m) => html`<option value=${m}>${m.split('/').pop().replace(/\.gguf$/, '')}</option>`)}</select>` : html`
        <input id="op-model" type="text" list="op-models" value=${choice.model} placeholder=${list.length ? 'Choose or type' : 'Model name'} spellcheck="false" onInput=${(e) => model(e.target.value)} />
        <datalist id="op-models">${list.map((m) => html`<option value=${m} />`)}</datalist>`}</div>`}</div>
    ${choice.provider === 'local' && !local.some((s) => s.url === choice.url) && (local.length || choice.url) ? html`<div class="field"><label for="op-url">Address (OpenAI format)</label>
      <input id="op-url" type="text" value=${choice.url} placeholder="http://192.168.1.20:8000/v1" spellcheck="false" onInput=${(e) => setChoice({ ...choice, url: e.target.value })} /></div>` : null}
    ${choice.provider === 'local' && !local.length ? html`<p class="muted small" style="margin:0">No model found on this computer. Put a Qwen3.5 model file (.gguf) in the workspace's models folder and Geas runs it itself, or start Ollama or LM Studio with a model that can use tools. Then look again.</p>
      <div class="row"><button type="button" class="btn" onClick=${() => ask()}>Look again</button>
        ${choice.url ? null : html`<button type="button" class="btn" onClick=${() => setChoice({ ...choice, url: 'http://' })}>Enter an address</button>`}</div>` : null}
    ${p && !p.has_key ? html`<form class="row" onSubmit=${save}><div class="field"><label for="op-key">${p.label} API key</label>
        <input id="op-key" type="password" autocomplete="off" value=${key} onInput=${(e) => setKey(e.target.value)} /></div>
        <button class="btn" disabled=${!key.trim()} style="align-self:flex-end">Save in the keychain</button></form>` : null}
    ${err || problem ? html`<div class="msg bad" role="status">${err || problem}</div>` : null}
    ${p && spare.length ? html`<label class="check"><input type="checkbox" checked=${!!choice.spare} onChange=${(e) => setChoice({ ...choice, spare: e.target.checked ? spare[0] : null })} />
      <span>If it can't be reached, go on with ${choice.spare && spare.length > 1 ? html`<select value=${choice.spare.name} onChange=${(e) => setChoice({ ...choice, spare: spare.find((s) => s.name === e.target.value) })}>${spare.map((s) => html`<option>${s.name}</option>`)}</select>` : spare[0].name} on this computer</span></label>` : null}
    <p class="muted small" style="margin:0">${p ? `What you type, where the duck is and its notes go to ${p.label}.` : chosen && choice.url !== OURS && !/^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])[:/]/.test(choice.url) ? 'What you type, where the duck is and its notes go to that address.' : 'Nothing you type leaves this computer.'}</p></section>`;
}

function Memory({ memory, send }) {
  const [text, setText] = useState('');
  const [sure, setSure] = useState(false);
  const skills = Object.entries(memory?.skills || {});
  const add = (e) => { e.preventDefault(); if (text.trim()) send({ do: 'keep', text }); setText(''); };
  return html`<section class="panel"><h2>What it remembers</h2>
    ${memory?.notes?.length ? html`<ul class="op-notes">${memory.notes.map((n) => html`<li><span>${n.text}</span><button type="button" class="btn" aria-label=${`Delete: ${n.text}`} onClick=${() => send({ do: 'forget', id: n.id })}>Delete</button></li>`)}</ul>`
      : html`<p class="muted small" style="margin:0">Nothing yet. It asks before it keeps anything.</p>`}
    <form class="row" onSubmit=${add}><div class="field"><label for="op-note">Add a note</label><input id="op-note" type="text" maxlength="200" value=${text} onInput=${(e) => setText(e.target.value)} /></div>
      <button class="btn" disabled=${!text.trim()} style="align-self:flex-end">Add</button></form>
    ${skills.length ? html`<details><summary>How its skills have gone</summary><table class="t"><thead><tr><th>Skill</th><th>Reached</th><th>Fell</th></tr></thead>
      <tbody>${skills.map(([k, r]) => html`<tr><th scope="row">${k}</th><td>${r.reached} of ${r.tried}</td><td>${r.fell}</td></tr>`)}</tbody></table></details>` : null}
    <div class="row">${sure ? html`<span class="small">Delete its notes, skill records and all past conversations?</span>
        <button type="button" class="btn" onClick=${() => { send({ do: 'forget_all' }); setSure(false); }}>Delete all</button><button type="button" class="btn" onClick=${() => setSure(false)}>Cancel</button>`
      : html`<button type="button" class="btn" onClick=${() => setSure(true)}>Forget everything</button>`}</div></section>`;
}

export function Operate() {
  const [choice, setChoice] = useState(() => ({ provider: 'local', url: '', model: '', ...kept() }));
  const [open, setOpen] = useState(null);
  const [look, setLook] = useState(null);
  const [events, setEvents] = useState([]);
  const [duck, setDuck] = useState(null);
  const [memory, setMemory] = useState(null);
  const [local, setLocal] = useState([]);
  const [names, setNames] = useState({});
  const [walks, setWalks] = useState([]);
  const [text, setText] = useState('');
  const [error, setError] = useState(null);
  const canvas = useRef(null), view = useRef(null), list = useRef(null), field = useRef(null);
  useEffect(() => keep(choice), [choice]);

  const send = useCallback(async (message) => {
    setError(null);
    try { await call('operate_send', { message }); return true; } catch (e) { setError(String(e)); return false; }
  }, []);
  const start = useCallback(async (policy) => {
    try {
      const s = await call('operate_open', { policy: policy || null });
      setOpen(s); setLook((l) => l || s.look); setEvents(s.events); setDuck(s.duck); setMemory(s.memory);
      setError(s.ended ? s.errors.join('\n') : null);
      return s;
    } catch (e) { setError(String(e)); return null; }
  }, []);

  useEffect(() => {
    if (!tauri) return undefined;
    let dead = false, off = () => {};
    const on = ({ payload: e }) => {
      if (e.ev === 'duck') { view.current?.pose(e); setDuck((d) => (d && d.status === e.status && JSON.stringify(d.position) === JSON.stringify(e.position) && d.heading === e.heading ? d : e)); }
      else if (e.ev === 'hello') start(kept().policy);
      // Not started again by itself: the page says why, with a button.
      else if (e.ev === 'ended') { setOpen((o) => ({ ...o, ended: true })); setError(e.errors.join('\n') || 'The simulated duck ended.'); }
      else if (e.ev === 'memory') setMemory(e.memory);
      else if (e.ev === 'local') setLocal(e.servers);
      else if (e.ev === 'models') setNames((n) => ({ ...n, [e.provider]: e }));
      else if (e.ev === 'new_talk') setEvents([]);
      else setEvents((v) => [...v, e]);
    };
    (async () => {
      const f = await tauri.event.listen('operate', on);
      if (dead) { f(); return; }
      off = f;
      const ok = await start(kept().policy);
      if (ok && !ok.ended) send({ do: 'find_local' });
      const o = await call('overview').catch(() => null);
      setWalks((o?.runs || []).filter((r) => (r.task_kind || '') !== 'get-up' && !(r.task || '').startsWith('standup') && r.checkpoints.some((c) => c >= 1000)).slice(0, 30));
    })();
    return () => { dead = true; off(); };
  }, [start, send]);

  useEffect(() => {
    if (!look || !canvas.current) return undefined;
    try { view.current = duckView(canvas.current, look); } catch (e) { setError(`The duck cannot be drawn: ${e.message}`); }
    view.current?.pose(duck);
    return () => { view.current?.close(); view.current = null; };
  }, [look]);

  const providers = open?.providers || [];
  useEffect(() => {
    if (choice.provider !== 'local' && providers.find((p) => p.id === choice.provider)?.has_key && !names[choice.provider]) send({ do: 'models', provider: choice.provider });
  }, [choice.provider, open, names, send]);
  useEffect(() => {
    if (local.length && !choice.url) setChoice((c) => ({ ...c, url: local[0].url, model: c.model || local[0].models[0] || '' }));
  }, [local]);

  const { items, busy } = conversation(events);
  useEffect(() => { list.current?.scrollTo({ top: list.current.scrollHeight }); }, [events.length]);
  useEffect(() => {
    const key = (e) => { if (e.key === 'Escape' && !e.repeat) { e.preventDefault(); send({ do: 'emergency_stop' }); } };
    addEventListener('keydown', key);
    return () => removeEventListener('keydown', key);
  }, [send]);

  if (!tauri) return html`<main><h1>Operate</h1><section class="panel"><h2>Open the desktop app</h2><p class="muted" style="margin:0">The simulated duck runs in the Geas desktop app, not in a browser.</p></section></main>`;

  const chosen = !!choice.model.trim() && (choice.provider !== 'local' || !!choice.url);
  const say = async (t) => {
    const s = { provider: choice.provider, model: choice.model.trim(), url: choice.url };
    const models = [s, ...(choice.provider !== 'local' && choice.spare ? [{ provider: 'local', model: choice.spare.name, url: choice.spare.url }] : [])];
    // "stop" needs no model; whether it is one is for the program to say.
    if (await send({ do: 'say', text: t, models: chosen ? models : [] })) setText('');
    field.current?.focus();
  };
  const down = duck?.status === 'stopped' || duck?.status === 'fallen';
  const policy = open?.hello?.policy || '';
  const run = policy.split('/').slice(-2, -1)[0];
  const change = (v) => { const c = { ...choice, policy: v }; setChoice(c); keep(c); setOpen(null); setEvents([]); start(v); };
  return html`<main class="op">
    <div><h1>Operate</h1><p class="lede">Type to a simulated duck. It picks a skill, does it, and Geas measures what really happened. No real robot moves from this screen.</p></div>
    ${error ? html`<div class="msg bad" role="alert" style="white-space:pre-wrap">${error}${open?.ended ? html` <button type="button" class="btn" onClick=${() => start(choice.policy)}>Start again</button>` : null}</div>` : null}
    <div class="op-cols">
      <section class="panel op-chat" aria-label="Conversation">
        <div class="row"><h2 class="grow">Conversation</h2><button type="button" class="btn" disabled=${!!busy || !items.length} onClick=${() => send({ do: 'new_talk' })}>New</button></div>
        <ol class="op-list" ref=${list} role="log">${items.length ? items.map((x) => html`<${Item} x=${x} answer=${(id, yes) => send({ do: 'offer', id, yes })} />`) : html`<li class="op-try">${chosen ? html`<p class="muted">Try one of these, or type your own.</p>` : html`<p>First choose who thinks for the duck: a model on this computer, or one in the cloud with your own key. <a href="#op-where" onClick=${(e) => { e.preventDefault(); const w = document.getElementById('op-where'); w?.scrollIntoView({ block: 'center' }); w?.focus(); }}>Choose a model</a></p>`}
          <span class="row">${TRY.map((t) => html`<button type="button" class="btn" disabled=${!chosen || down} onClick=${() => say(t)}>${t}</button>`)}</span></li>`}
          ${busy ? html`<li class="op-meta">${busy}…</li>` : null}</ol>
        <form class="row op-say" onSubmit=${(e) => { e.preventDefault(); if (text.trim()) say(text); }}>
          <label class="sr" for="op-text">Say something to the duck</label>
          <input id="op-text" ref=${field} type="text" autocomplete="off" maxlength="1000" value=${text} onInput=${(e) => setText(e.target.value)}
            placeholder=${!chosen ? 'Choose a model first' : busy ? 'Type stop to end this' : 'Ask the duck to do something'} />
          <button class="btn primary" disabled=${!text.trim()}>Send</button></form>
      </section>
      <div class="op-side">
        <section class="panel op-duck" aria-label="The simulated duck">
          <canvas ref=${canvas} role="img" aria-label=${`Simulated duck. ${where(duck)}`}></canvas>
          <div class="row"><span class="chip">Simulated</span><span class="small grow">${where(duck)}</span></div>
          <div class="row">${down ? html`<button type="button" class="btn primary" disabled=${!!busy} onClick=${() => send({ do: 'stand_up' })}>Stand up at the start</button>`
            : html`<button type="button" class="btn" disabled=${!busy} onClick=${() => send({ do: 'halt' })}>Stop, stay standing</button>
              <button type="button" class="btn estop" onClick=${() => send({ do: 'emergency_stop' })}><i></i>Emergency stop<small class="mono">Esc</small></button>`}</div>
          <div class="field"><label for="op-policy">Walks with</label><select id="op-policy" value=${choice.policy || ''} disabled=${!!busy} onChange=${(e) => change(e.target.value)}>
            <option value="">The newest one packed for a duck${!choice.policy && run ? ` (${run})` : ''}</option>
            ${walks.map((r) => html`<option value=${`${r.path}/model_${r.checkpoints[r.checkpoints.length - 1]}.npz`}>${r.name}</option>`)}</select></div>
        </section>
        <${Picker} providers=${providers} choice=${choice} setChoice=${setChoice} names=${names} local=${local} chosen=${chosen} ask=${() => send({ do: 'find_local' })}
          onKey=${async (id) => { await start(choice.policy); setNames((n) => ({ ...n, [id]: undefined })); }} />
        <${Memory} memory=${memory} send=${send} />
      </div>
    </div></main>`;
}
