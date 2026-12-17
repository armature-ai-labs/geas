// SPDX-License-Identifier: Apache-2.0
// Geas for Mac: four views over the Rust commands in src-tauri/src/main.rs.
"use strict";
const T = window.__TAURI__;
const call = (cmd, args) => T.core.invoke(cmd, args || {});
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const n0 = (x) => (x == null ? "—" : Math.round(x).toLocaleString("en-IN"));
const n2 = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));
const dur = (s) => {
  if (s == null) return "—";
  const m = Math.round(s / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
};
const TASK = { velocity: "Walk", standup: "Get up", "standup-roll": "Roll, then get up", "standup-roll2": "Roll, then kneel", "standup-smooth": "Get up, smooth" };
const MOTOR = { hd1910: "HD-1910", xl330: "XL330" };
const runTitle = (r) => `${MOTOR[r.motor] || r.motor || "?"} ${(TASK[r.task] || r.task || "run").toLowerCase()}${r.seed != null ? `, seed ${r.seed}` : ""}`;
const where = (r) => (r.cloud ? `JarvisLabs ${r.cloud.gpu}` : r.physics === "gpu" ? "GPU" : "CPU");
const learnerOf = (r) => (r.learner || r.learner_toml || (r.cloud ? "torch" : "mlx"));
const dateOf = (r) => {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(r.name);
  if (!m) return "";
  return new Date(+m[1], +m[2] - 1, +m[3]).toLocaleDateString("en-GB", { day: "numeric", month: "short" });
};

let timer = null;
function poll(fn, ms) {
  clearInterval(timer);
  timer = fn ? setInterval(fn, ms) : null;
}
function toast(msg, ms = 6000) {
  const d = document.createElement("div");
  d.className = "toast";
  d.textContent = msg;
  document.body.appendChild(d);
  setTimeout(() => d.remove(), ms);
}
function navOn(key) {
  document.querySelectorAll("[data-nav]").forEach((a) => a.classList.toggle("on", a.dataset.nav === key));
}

async function loadSys() {
  try {
    const s = await call("system_info");
    const w = wsInfo || {};
    $("#sys").innerHTML = `<b>${esc((s.chip || "Mac").replace("Apple ", ""))}${s.gpu_cores ? ` · ${esc(s.gpu_cores)}-core GPU` : ""}</b><br>` +
      `${s.memory_gb ? `${Math.round(s.memory_gb)} GB memory<br>` : ""}geas ${s.geas_ok ? "built" : "<span style='color:var(--bad)'>not built</span>"}${s.commit ? ` · ${esc(s.commit)}` : ""}<br>` +
      `Geas app ${esc(w.app_version || "")} · <a href="#/setup" title="${esc(w.path || "")}">workspace</a>`;
  } catch (e) {
    $("#sys").textContent = String(e);
  }
}

// Mean episode reward against iteration, as an SVG line; x runs to the planned iterations.
function chart(curve, iters, label) {
  if (!curve || curve.length < 2) return `<div class="empty">No iterations logged yet.</div>`;
  const W = 760, H = 220;
  const xs = curve.map((p) => p[0]), ys = curve.map((p) => p[1]);
  const xmax = Math.max(iters || 0, xs[xs.length - 1], 1);
  let lo = Math.min(0, ...ys), hi = Math.max(...ys);
  const span = hi - lo || 1;
  const stepRaw = span / 4, mag = 10 ** Math.floor(Math.log10(stepRaw));
  const step = [1, 2, 2.5, 5, 10].map((k) => k * mag).find((s) => s >= stepRaw);
  lo = Math.floor(lo / step) * step;
  hi = Math.ceil(hi / step) * step;
  const X = (x) => (x / xmax) * W, Y = (y) => H - ((y - lo) / (hi - lo)) * H;
  let grid = "", ylab = "";
  for (let v = lo; v <= hi + 1e-9; v += step) {
    grid += `<line x1="0" y1="${Y(v).toFixed(1)}" x2="${W}" y2="${Y(v).toFixed(1)}"/>`;
    ylab += `<text x="-8" y="${(Y(v) + 4).toFixed(1)}">${Math.round(v)}</text>`;
  }
  let xlab = "";
  for (let i = 0; i <= 4; i++) {
    const v = (xmax * i) / 4;
    xlab += `<text x="${X(v).toFixed(1)}" y="${H + 22}">${n0(v)}</text>`;
  }
  const d = curve.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)} ${Y(p[1]).toFixed(1)}`).join(" ");
  const last = curve[curve.length - 1];
  return `<svg class="chart" viewBox="-48 -10 820 250" role="img" aria-label="${esc(label)}">
    <g stroke="#2C2C29" stroke-width="1">${grid}</g>
    <g fill="#A7A49C" font-size="11" font-family="Space Mono, monospace" text-anchor="end">${ylab}</g>
    <g fill="#A7A49C" font-size="11" font-family="Space Mono, monospace" text-anchor="middle">${xlab}</g>
    <path d="${d}" fill="none" stroke="#E0703A" stroke-width="2" stroke-linejoin="round"/>
    <circle cx="${X(last[0]).toFixed(1)}" cy="${Y(last[1]).toFixed(1)}" r="3.5" fill="#E0703A"/>
  </svg>`;
}

function statusBadge(s) {
  if (s === "running") return `<span class="badge run"><span class="dot"></span> running</span>`;
  if (s === "finished") return `<span class="badge ok">finished</span>`;
  if (s === "stopped") return `<span class="badge todo">stopped</span>`;
  return `<span class="badge todo">${esc(s)}</span>`;
}
function liveBanner(runs) {
  return runs.filter((r) => r.status === "running").map((r) =>
    `<a class="live" href="#/run/${encodeURIComponent(r.name)}"><span class="dot"></span><span>Training now: ${esc(runTitle(r))}${r.physics === "gpu" ? " on Geas GPU physics" : ""}</span>
     <span class="muted">iteration ${n0(r.last_iter)} of ${n0(r.iters)} · ${n2(r.iter_s)} s per iteration${r.eta_s != null ? ` · about ${dur(r.eta_s)} left` : ""}</span><span style="margin-left:auto">Open</span></a>`).join("");
}

// ---------- Runs ----------
let runFilter = "all";
async function viewRuns() {
  navOn("runs");
  const o = await call("overview");
  const keep = (r) => runFilter === "all" || (runFilter === "walk" ? r.task === "velocity" : runFilter === "getup" ? (r.task || "").startsWith("standup") : r.physics === runFilter);
  const runs = o.runs.filter(keep);
  const f = (k, l) => `<button class="btn${runFilter === k ? " primary" : ""}" data-f="${k}" aria-pressed="${runFilter === k}">${l}</button>`;
  const rows = runs.map((r) => {
    const ev = r.eval && r.eval.result && (r.eval.result.rust_env || r.eval.result);
    return `<tr class="click" data-run="${esc(r.name)}">
      <td class="muted">${esc(dateOf(r))}</td>
      <th scope="row" style="font-weight:400">${esc(runTitle(r))}</th>
      <td><span class="chip${r.physics === "gpu" ? " gpu" : ""}">${esc(where(r))}</span></td>
      <td>${statusBadge(r.status)}</td>
      <td class="num">${n0(r.last_iter)}${r.iters ? ` / ${n0(r.iters)}` : ""}</td>
      <td class="num">${r.iter_s != null ? n2(r.iter_s) + " s" : "—"}</td>
      <td class="num">${r.reward != null ? n2(r.reward, 1) : "—"}</td>
      <td class="num">${ev && ev.falls_per_env_min != null ? n2(ev.falls_per_env_min, 3) : "—"}</td>
      <td class="num">${ev && ev.fwd_ratio != null ? Math.round(ev.fwd_ratio * 100) + "%" : "—"}</td>
      <td>${r.duck_packages.length ? "duck package" : "—"}</td></tr>`;
  }).join("");
  $("#view").innerHTML = `
    ${liveBanner(o.runs)}
    <div class="head"><div><div class="kicker">Runs · ${o.runs.length} in ${esc(o.workspace.split("/").slice(-1)[0])}</div><h1>Every run, scored the same way</h1></div>
      <div class="btns"><a class="btn primary" href="#/new">New run</a></div></div>
    <div class="btns" role="group" aria-label="Filter">${f("all", "All")}${f("walk", "Walk")}${f("getup", "Get up")}${f("gpu", "GPU physics")}${f("cpu", "CPU physics")}</div>
    <section class="panel scroll" style="padding:4px 8px">
      ${runs.length ? `<table class="t"><thead><tr><th>Date</th><th>Run</th><th>Physics</th><th>Status</th><th class="num">Iterations</th><th class="num">Per iteration</th><th class="num">Reward</th><th class="num">Falls / robot-min</th><th class="num">Speed vs cmd</th><th>Export</th></tr></thead><tbody>${rows}</tbody></table>`
        : `<div class="empty">No runs here yet.</div>`}
    </section>
    <div class="small muted">Reward: mean of the last 20 iterations. Falls and speed: the newest geas eval of the run (our simulator).</div>`;
  document.querySelectorAll("[data-f]").forEach((b) => (b.onclick = () => { runFilter = b.dataset.f; viewRuns(); }));
  document.querySelectorAll("[data-run]").forEach((tr) => (tr.onclick = () => (location.hash = `#/run/${encodeURIComponent(tr.dataset.run)}`)));
  poll(o.runs.some((r) => r.status === "running") ? () => location.hash.startsWith("#/runs") && viewRuns() : null, 5000);
}

// ---------- Run detail ----------
let busy = {};
async function viewRun(name, keepScroll) {
  navOn("runs");
  let r;
  try { r = await call("run_detail", { name }); } catch (e) { $("#view").innerHTML = `<div class="empty">${esc(e)}</div>`; return; }
  const ev = r.eval && r.eval.result;
  const ours = ev && (ev.rust_env || ev);
  const rep = ev && ev.replica_env;
  const video = ev && ev.replay && ev.replay.file ? T.core.convertFileSrc(`${r.eval.dir}/${ev.replay.file}`) : null;
  const lastCk = r.checkpoints.length ? r.checkpoints[r.checkpoints.length - 1] : null;
  const tile = (k, v) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`;
  const ckRows = [...r.checkpoints].reverse().slice(0, 8).map((c) => `<tr><th scope="row" style="font-weight:400">${n0(c)}</th>
      <td><button class="btn" data-eval="${c}" ${busy.eval ? "disabled" : ""}>Evaluate</button></td>
      <td><button class="btn" data-export="${c}" ${busy.export ? "disabled" : ""}>Duck package</button></td></tr>`).join("");
  const scroll = $("#view").scrollTop;
  const opened = [...document.querySelectorAll("#view details")].map((d) => d.open);
  const playing = document.querySelector("#view video");
  const vt = playing ? playing.currentTime : 0;
  $("#view").innerHTML = `
    <div class="head"><div>
      <div class="kicker">Run · ${esc(dateOf(r))} · ${esc(r.status)}</div>
      <h1>${esc(runTitle(r))}</h1>
      <div class="chips"><span class="chip">${esc(TASK[r.task] || r.task)} task</span><span class="chip">microDuck ${esc(MOTOR[r.motor] || r.motor)}</span>
        <span class="chip">${esc(learnerOf(r).toUpperCase())} learner</span><span class="chip${r.physics === "gpu" ? " gpu" : ""}">${r.physics === "gpu" ? "Geas GPU physics" : "MuJoCo C physics"}</span>
        ${r.cloud ? `<span class="chip">JarvisLabs ${esc(r.cloud.gpu)}${r.cloud.spot ? " spot" : ""} · ${esc(r.cloud.state)}${r.cloud.instances && r.cloud.instances.length > 1 ? ` · ${r.cloud.instances.length} instances` : ""}${r.cloud.est_cost != null ? ` · about ${r.cloud.currency === "INR" ? "Rs " + n0(r.cloud.est_cost) : n2(r.cloud.est_cost) + " " + esc(r.cloud.currency)}` : ""}</span>` : ""}
        <span class="chip">${n0(r.envs)} robots</span></div></div>
      <div class="btns">
        ${r.status === "running" && r.status ? `<button class="btn danger" id="stop">Stop</button>` : ""}
        <button class="btn" id="finder">Show in Finder</button>
        ${lastCk != null ? `<button class="btn" data-eval="${lastCk}" ${busy.eval ? "disabled" : ""}>${busy.eval ? "Evaluating..." : "Evaluate"}</button>
        <button class="btn primary" data-export="${lastCk}" ${busy.export ? "disabled" : ""}>${busy.export ? "Exporting..." : "Export for the duck"}</button>` : ""}
      </div></div>
    <section class="tiles" aria-label="Summary">
      ${tile("Iterations", `${n0(r.last_iter)}${r.iters ? ` / ${n0(r.iters)}` : ""}`)}
      ${tile(r.status === "running" ? "Time left" : "Wall clock", r.status === "running" ? dur(r.eta_s) : dur(r.elapsed_s))}
      ${tile("Per iteration", r.iter_s != null ? `${n2(r.iter_s)} s` : "—")}
      ${tile("Reward (last 20)", r.reward != null ? n2(r.reward, 1) : "—")}
      ${tile("Falls / robot-min", ours && ours.falls_per_env_min != null ? n2(ours.falls_per_env_min, 3) : "—")}
      ${tile("Speed vs command", ours && ours.fwd_ratio != null ? Math.round(ours.fwd_ratio * 100) + "%" : "—")}
    </section>
    <div class="row">
      <section class="panel grow"><div class="head" style="align-items:baseline"><h2>Mean episode reward</h2><span class="small muted">${r.curve.length} points</span></div>
        ${chart(r.curve, r.iters, `Mean reward over ${n0(r.last_iter)} iterations`)}</section>
      <section class="panel side2"><h2>Replay${r.eval ? ` · checkpoint ${n0(r.eval.checkpoint)}` : ""}</h2>
        ${video ? `<video src="${esc(video)}" controls loop muted playsinline></video><div class="small muted" style="margin-top:8px">${esc(ev.replay.sim || "")}</div>`
          : `<div class="empty">Evaluate a checkpoint to render a replay.</div>`}
        ${ours ? `<div style="margin-top:12px">
          <div class="kv"><span>Velocity error, our sim</span><span>${n2(ours.lin_err, 3)} m/s</span></div>
          <div class="kv"><span>Yaw-rate error, our sim</span><span>${n2(ours.yaw_err, 3)} rad/s</span></div>
          ${rep ? `<div class="kv"><span>Falls / robot-min, replica sim</span><span>${n2(rep.falls_per_env_min, 3)}</span></div>
          <div class="kv"><span>Speed vs command, replica sim</span><span>${Math.round(rep.fwd_ratio * 100)}%</span></div>` : ""}</div>` : ""}
      </section>
    </div>
    <div class="row">
      <section class="panel grow"><h2>Reward terms, last iteration</h2>
        ${r.terms.length ? `<div class="terms">${r.terms.map(([k, v]) => `<div><span>${esc(k.replace(/_/g, " "))}</span><span>${n2(v, 3)}</span></div>`).join("")}</div>` : `<div class="empty">None logged.</div>`}</section>
      <section class="panel side2"><h2>Checkpoints</h2>
        ${ckRows ? `<div class="scroll"><table class="t"><thead><tr><th>Iteration</th><th>Score</th><th>Export</th></tr></thead><tbody>${ckRows}</tbody></table></div>` : `<div class="empty">No checkpoints yet.</div>`}
        ${r.duck_packages.length ? `<div class="small muted" style="margin-top:8px">Packages: ${r.duck_packages.map(esc).join(", ")}</div>` : ""}</section>
    </div>
    <section class="panel"><details><summary style="cursor:pointer">Training log</summary><pre class="code" id="log" style="margin-top:10px">Loading...</pre></details>
      ${r.config ? `<details style="margin-top:8px"><summary style="cursor:pointer">Config (geas.toml)</summary><pre class="code" style="margin-top:10px">${esc(r.config)}</pre></details>` : ""}</section>`;
  if (keepScroll) {
    document.querySelectorAll("#view details").forEach((d, i) => { if (opened[i]) d.open = true; });
    const v = document.querySelector("#view video");
    if (v && vt) v.currentTime = vt;
    $("#view").scrollTop = scroll;
  }
  call("log_tail", { name, lines: 120 }).then((t) => { const l = $("#log"); if (l) l.textContent = t || "No train.log in this run folder."; });
  const st = $("#stop");
  if (st) st.onclick = async () => { try { await call("stop_run", { name }); toast("Stopping: the run saves nothing more after this."); } catch (e) { toast(String(e)); } };
  $("#finder").onclick = () => call("reveal", { path: r.path }).catch((e) => toast(String(e)));
  document.querySelectorAll("[data-eval]").forEach((b) => (b.onclick = () => runEval(name, +b.dataset.eval)));
  document.querySelectorAll("[data-export]").forEach((b) => (b.onclick = () => runExport(name, +b.dataset.export)));
  poll(r.status === "running" ? () => location.hash === `#/run/${encodeURIComponent(name)}` && viewRun(name, true) : null, 3000);
}
async function runEval(name, ck) {
  busy.eval = true; viewRun(name, true);
  toast(`Evaluating checkpoint ${ck}: about a minute, plus the replay video.`);
  try { await call("evaluate", { name, checkpoint: ck }); toast("Evaluation done."); }
  catch (e) { toast(`Evaluation failed:\n${String(e).slice(-800)}`, 15000); }
  busy.eval = false; viewRun(name, true);
}
let lastExport = null;
async function runExport(name, ck) {
  busy.export = true; viewRun(name, true);
  try {
    const out = await call("export_duck", { name, checkpoint: ck });
    lastExport = { name, ck, ...out };
    location.hash = `#/deploy/${encodeURIComponent(name)}`;
  } catch (e) { toast(`Export failed:\n${String(e).slice(-800)}`, 15000); }
  busy.export = false;
}

// ---------- New run ----------
const form = { motor: "hd1910", task: "velocity", physics: "gpu", envs: 4096, iters: 3000, seed: 3, where: "mac", gpu: "L4" };
let cloudAcct = null, cloudGpus = null, cloudKey = "", armed = false;
const rs = (c, x) => (c === "INR" ? `Rs ${n0(x)}` : `${n2(x)} ${c}`);
async function loadCloud(force) {
  const key = `${form.iters}/${form.envs}`;
  if (!force && cloudKey === key && cloudAcct) return;
  cloudKey = key;
  try { cloudAcct = await call("cloud_status"); } catch (e) { cloudAcct = { signed_in: false, installed: true, error: String(e) }; }
  cloudGpus = null;
  if (cloudAcct.signed_in) {
    try { cloudGpus = await call("cloud_gpus", { iters: form.iters, envs: form.envs }); } catch (e) { cloudGpus = []; toast(String(e)); }
  }
}
function cloudSection() {
  if (form.where !== "cloud") return "";
  const a = cloudAcct;
  if (!a) return `<div class="small muted">Checking your JarvisLabs account...</div>`;
  if (!a.installed) return `<div class="panel" style="padding:12px"><b>JarvisLabs' CLI is not installed</b><div class="small muted">In Terminal: <code>uv tool install jarvislabs</code>, then come back here.</div></div>`;
  if (!a.signed_in) return `<div class="panel" style="padding:12px;display:flex;flex-direction:column;gap:8px">
      <b>Sign in with your JarvisLabs API token</b>
      <div class="small muted">Create one at jarvislabs.ai/settings/api-keys. Geas checks it with JarvisLabs and keeps it in their CLI's config file (readable only by you), not in this app. Runs are billed to your JarvisLabs balance.</div>
      <label class="f">API token<input id="jltok" type="password" autocomplete="off" spellcheck="false" placeholder="paste the token"></label>
      <button class="btn primary" id="jlsign" style="align-self:flex-start">Sign in</button></div>`;
  const g = cloudGpus;
  const rows = (g || []).map((o) => `<button type="button" class="card${form.gpu === o.gpu ? " on" : ""}" aria-pressed="${form.gpu === o.gpu}" data-gpu="${esc(o.gpu)}" ${o.free > 0 ? "" : "disabled"}>
      <b>${esc(o.gpu)}</b><span class="sub">${o.vcpus} vCPU · ${esc(o.vram)} GB · ${o.free > 0 ? `${o.free} free` : "none free"} · ${esc(o.region)}</span>
      <span class="meta">${rs(o.currency, o.price_per_hour)} per hour${o.spot_price_per_hour ? ` (spot ${rs(o.currency, o.spot_price_per_hour)})` : ""} · this run about ${dur(o.minutes * 60)}, ${rs(o.currency, form.spot ? o.spot_cost : o.cost)}${form.spot ? " on spot" : ""}</span></button>`).join("");
  return `<div class="small muted">Signed in to JarvisLabs · balance ${rs(a.currency, a.balance)}${a.geas_instances && a.geas_instances.length ? ` · <span style="color:var(--warn)">${a.geas_instances.length} Geas instance(s) still running</span>` : ""}</div>
    <div class="small muted">On a cloud box our Rust env runs on its CPU cores (MuJoCo C) and the PyTorch learner on its GPU, so vCPUs set the speed. Geas downloads the run and destroys the instance when training ends, when you press Stop, or after 4 hours.</div>
    <div style="display:flex;flex-direction:column;gap:8px">${g == null ? `<div class="small muted">Loading GPUs...</div>` : rows || `<div class="empty">No GPUs listed.</div>`}</div>
    <div class="seg" role="radiogroup" aria-label="Instance type">
      <button role="radio" aria-checked="${!form.spot}" class="${!form.spot ? "on" : ""}" data-spot="0">On-demand</button>
      <button role="radio" aria-checked="${!!form.spot}" class="${form.spot ? "on" : ""}" data-spot="1">Spot (cheaper)</button></div>
    ${form.spot ? `<div class="small muted">JarvisLabs can take a spot instance back. Geas copies each checkpoint to this Mac as it is saved, and if the instance goes away it starts a new one and resumes from the last checkpoint (up to 3 times).</div>` : ""}`;
}
const ROBOTS = [
  ["hd1910", "Armature Duck 2.0", "microDuck, Feetech HD-1910 servos", "14 joints · servo model 1910_m6"],
  ["xl330", "microDuck XL330", "microDuck, Dynamixel XL330 servos", "14 joints · servo model xl330_m6"],
];
const SKILLS = [
  ["velocity", "Follow speed and turn commands, head and body poses", 3000],
  ["standup", "Rise from face down, face up or sitting", 15000],
  ["standup-smooth", "Get up with joint-speed limits for real servos", 3000],
  ["standup-roll2", "Roll onto the belly, kneel, then stand", 6000],
];
let pastRuns = [];
function perIter() {
  // Seconds per iteration: the newest finished run with the same physics and task, scaled by robots.
  const same = pastRuns.find((r) => r.physics === form.physics && r.task === form.task && r.iter_s && r.envs);
  if (same) return { s: same.iter_s * (form.envs / same.envs), from: runTitle(same) };
  return { s: (form.physics === "gpu" ? 0.75 : 1.71) * (form.envs / 4096), from: "HD-1910 walking runs" };
}
async function viewNew() {
  navOn("new");
  try { pastRuns = (await call("overview")).runs; } catch (e) { pastRuns = []; }
  if (form.where === "cloud") await loadCloud(false);
  const cloud = form.where === "cloud";
  const offer = cloud && cloudGpus ? cloudGpus.find((o) => o.gpu === form.gpu) : null;
  const est = offer ? { s: ((offer.minutes - 10) * 60) / Math.max(1, form.iters), from: `JarvisLabs walking runs (about 1 s per iteration on 28 vCPU), scaled to ${offer.vcpus} vCPU, plus about 10 min of setup on the box` } : perIter();
  const card = (on, attrs, inner) => `<button type="button" class="card${on ? " on" : ""}" aria-pressed="${on}" ${attrs}>${inner}</button>`;
  $("#view").innerHTML = `
    <div class="row">
      <div class="grow" style="display:flex;flex-direction:column;gap:24px">
        <div><div class="kicker">New run</div><h1>Teach a robot a skill</h1></div>
        <section><h2 class="soft" style="font-weight:400">1 · Robot</h2><div class="pick">
          ${ROBOTS.map(([k, t, s, m]) => card(form.motor === k, `data-motor="${k}"`, `<b>${t}</b><span class="sub">${s}</span><span class="meta">${m}</span>`)).join("")}
        </div></section>
        <section><h2 class="soft" style="font-weight:400">2 · Skill</h2><div style="display:flex;flex-direction:column;gap:8px">
          ${SKILLS.map(([k, d, it]) => card(form.task === k, `data-task="${k}" data-iters="${it}"`, `<b>${TASK[k]}</b><span class="meta">${d} · ${n0(it)} iterations suggested</span>`)).join("")}
        </div></section>
        <section style="display:flex;flex-direction:column;gap:12px"><h2 class="soft" style="font-weight:400;margin:0">3 · Where to train</h2>
          <div class="seg" role="radiogroup" aria-label="Where to train">
            <button role="radio" aria-checked="${!cloud}" class="${!cloud ? "on" : ""}" data-where="mac">This Mac</button>
            <button role="radio" aria-checked="${cloud}" class="${cloud ? "on" : ""}" data-where="cloud">JarvisLabs cloud GPU</button></div>
          ${cloudSection()}
        </section>
        <section style="display:flex;flex-direction:column;gap:12px"><h2 class="soft" style="font-weight:400;margin:0">4 · Settings</h2>
          ${cloud ? "" : `<div class="seg" role="radiogroup" aria-label="Physics">
            <button role="radio" aria-checked="${form.physics === "gpu"}" class="${form.physics === "gpu" ? "on" : ""}" data-phys="gpu">Geas GPU physics</button>
            <button role="radio" aria-checked="${form.physics === "cpu"}" class="${form.physics === "cpu" ? "on" : ""}" data-phys="cpu">MuJoCo C on CPU</button></div>`}
          <div class="fields">
            <label class="f">Robots in parallel<input id="envs" type="number" min="64" max="65536" step="64" value="${form.envs}"><span>${cloud ? "4,096 matches the speed and cost estimate" : "16k to 32k fills the GPU"}</span></label>
            <label class="f">Iterations<input id="iters" type="number" min="1" max="100000" value="${form.iters}"><span>24 steps per robot each</span></label>
            <label class="f">Seed<input id="seed" type="number" min="0" value="${form.seed}"><span>run 3 seeds before you trust it</span></label>
          </div>
          ${!cloud && form.physics === "gpu" ? `<div class="small muted">GPU physics includes the robot's parts touching each other (MuJoCo's mesh collisions). Check the result with a CPU replay before it goes on the duck.</div>` : ""}
        </section>
      </div>
      <aside class="panel side2" style="display:flex;flex-direction:column;gap:14px">
        <h2 style="margin:0">This run</h2>
        ${cloud && !offer ? `<div class="small muted">${cloudAcct && cloudAcct.signed_in ? "Pick a GPU with free capacity to see time and cost." : "Sign in to JarvisLabs to see GPUs, time and cost."}</div>` : `
        <div class="tiles" style="grid-template-columns:repeat(2,minmax(0,1fr))">
          <div class="tile"><div class="k">Per iteration</div><div class="v">~${n2(est.s)} s</div></div>
          <div class="tile"><div class="k">Estimated time</div><div class="v">~${offer ? dur(offer.minutes * 60) : dur(est.s * form.iters)}</div></div>
          ${offer ? `<div class="tile"><div class="k">Estimated cost${form.spot ? " (spot)" : ""}</div><div class="v">~${rs(offer.currency, form.spot ? offer.spot_cost : offer.cost)}</div></div><div class="tile"><div class="k">At most (4 h)</div><div class="v">${rs(offer.currency, (form.spot ? offer.spot_price_per_hour : offer.price_per_hour) * 4)}</div></div>` : ""}</div>
        <div class="small muted">Estimate from ${esc(est.from)}.</div>`}
        <pre class="code">geas train --task ${form.task} --motor ${form.motor} \\
  ${cloud ? `--cloud jarvislabs --gpu ${esc(form.gpu)}${form.spot ? " --spot" : ""}` : `--physics ${form.physics} --learner mlx`} \\
  --envs ${form.envs} --iters ${form.iters} --seed ${form.seed}</pre>
        <div class="small muted">The run folder keeps geas.toml, so it repeats from the command line.</div>
        <button class="btn primary" id="start" style="justify-content:center" ${cloud && !offer ? "disabled" : ""}>${cloud ? (armed && offer ? `Create ${form.spot ? "spot " : ""}${esc(form.gpu)} and start billing (~${rs(offer.currency, form.spot ? offer.spot_cost : offer.cost)})` : "Start on JarvisLabs") : "Start training"}</button>
        ${cloud && armed ? `<div class="small muted">Click again to confirm. Billing runs until Geas destroys the instance.</div>` : ""}
      </aside>
    </div>`;
  const re = () => viewNew();
  document.querySelectorAll("[data-motor]").forEach((b) => (b.onclick = () => { form.motor = b.dataset.motor; re(); }));
  document.querySelectorAll("[data-task]").forEach((b) => (b.onclick = () => { form.task = b.dataset.task; form.iters = +b.dataset.iters; re(); }));
  document.querySelectorAll("[data-phys]").forEach((b) => (b.onclick = () => { form.physics = b.dataset.phys; re(); }));
  document.querySelectorAll("[data-where]").forEach((b) => (b.onclick = () => { form.where = b.dataset.where; armed = false; re(); }));
  document.querySelectorAll("[data-gpu]").forEach((b) => (b.onclick = () => { form.gpu = b.dataset.gpu; armed = false; re(); }));
  document.querySelectorAll("[data-spot]").forEach((b) => (b.onclick = () => { form.spot = b.dataset.spot === "1"; armed = false; re(); }));
  if ($("#jlsign")) $("#jlsign").onclick = async () => {
    const tok = $("#jltok").value.trim();
    if (!tok) return;
    $("#jlsign").disabled = true;
    try { await call("cloud_login", { token: tok }); $("#jltok").value = ""; toast("Signed in to JarvisLabs"); await loadCloud(true); re(); }
    catch (e) { toast(String(e), 10000); $("#jlsign").disabled = false; }
  };
  ["envs", "iters", "seed"].forEach((k) => ($("#" + k).onchange = (e) => { form[k] = Math.max(0, parseInt(e.target.value || "0", 10)); re(); }));
  $("#start").onclick = async () => {
    if (cloud && !armed) { armed = true; re(); return; }
    armed = false;
    $("#start").disabled = true;
    const args = { task: form.task, motor: form.motor, physics: cloud ? "cpu" : form.physics, envs: form.envs, iters: form.iters, seed: form.seed,
                   cloud: cloud ? "jarvislabs" : null, gpu: cloud ? form.gpu : null, spot: cloud ? !!form.spot : null };
    try { const name = await call("start_run", args); location.hash = `#/run/${encodeURIComponent(name)}`; }
    catch (e) { toast(String(e), 10000); $("#start").disabled = false; }
  };
  poll(null);
}

// ---------- Deploy ----------
async function viewDeploy(name) {
  navOn("deploy");
  poll(null);
  const o = await call("overview");
  const withPkg = o.runs.filter((r) => r.duck_packages.length || r.checkpoints.length);
  if (!name) {
    $("#view").innerHTML = `<div><div class="kicker">Deploy · Armature Duck 2.0</div><h1>Pick a run to put on the duck</h1></div>
      <section class="panel scroll" style="padding:4px 8px"><table class="t"><thead><tr><th>Run</th><th>Status</th><th>Packages</th></tr></thead><tbody>
      ${withPkg.map((r) => `<tr class="click" data-dep="${esc(r.name)}"><th scope="row" style="font-weight:400">${esc(runTitle(r))} <span class="muted">${esc(dateOf(r))}</span></th><td>${statusBadge(r.status)}</td><td>${r.duck_packages.map(esc).join(", ") || "—"}</td></tr>`).join("")}
      </tbody></table></section>`;
    document.querySelectorAll("[data-dep]").forEach((tr) => (tr.onclick = () => (location.hash = `#/deploy/${encodeURIComponent(tr.dataset.dep)}`)));
    return;
  }
  const r = await call("run_detail", { name });
  const ex = lastExport && lastExport.name === name ? lastExport : null;
  const ours = r.eval && r.eval.result && (r.eval.result.rust_env || r.eval.result);
  const rep = r.eval && r.eval.result && r.eval.result.replica_env;
  const res = ex && ex.result;
  const outText = ex ? ex.output : "";
  const ok = (b) => `<span class="badge ${b ? "ok" : "todo"}">${b ? "PASS" : "CHECK"}</span>`;
  const pkg = res ? res.package : r.duck_packages.length ? `${r.path}/${r.duck_packages[r.duck_packages.length - 1]}` : null;
  $("#view").innerHTML = `
    <div><div class="kicker">Deploy · Armature Duck 2.0</div><h1>From the simulator to the duck</h1>
      <div class="soft" style="margin-top:8px">${esc(runTitle(r))} · ${ex ? `checkpoint ${n0(ex.ck)}` : "latest package"} · walk slot</div></div>
    <div class="row">
      <section class="panel grow"><h2>Checks before it goes on the duck</h2><ul class="checks">
        <li><span>Replay in our simulator<br><span class="small muted">${ours ? `${n2(ours.falls_per_env_min, 3)} falls per robot-minute, ${Math.round(ours.fwd_ratio * 100)}% of commanded speed` : "run Evaluate on the run page"}</span></span>${ok(!!ours)}</li>
        <li><span>Replay in the replica simulator<br><span class="small muted">${rep ? `${n2(rep.falls_per_env_min, 3)} falls per robot-minute` : "geas eval --replica"}</span></span>${ok(!!rep)}</li>
        <li><span>ONNX matches the trained network<br><span class="small muted">shape test obs[1,61] to actions[1,14]</span></span>${ok(!!pkg)}</li>
        <li><span>Duck Studio importer checks<br><span class="small muted">the checks Studio v2.2 runs on import</span></span>${ok(!!pkg)}</li>
        <li><span>robotd contract parser<br><span class="small muted">${/contract parser: accepted/.test(outText) ? "accepted" : "set GEAS_DUCK_VALIDATOR to run it here"}</span></span>${ok(/contract parser: accepted/.test(outText))}</li>
        ${r.physics === "gpu" ? `<li><span>Trained on GPU physics<br><span class="small muted">replay it on CPU MuJoCo (falls, leg crossing) before the duck</span></span><span class="badge todo">CHECK</span></li>` : ""}
      </ul>
      <div class="btns" style="margin-top:14px">${pkg ? `<button class="btn primary" id="reveal">Show package in Finder</button>` : `<a class="btn primary" href="#/run/${encodeURIComponent(name)}">Export from the run page</a>`}</div></section>
      <aside class="side2" style="display:flex;flex-direction:column;gap:20px">
        <section class="panel"><h2>Set on the duck (Studio)</h2>
          <div class="kv"><span>Walk / Hold slot</span><span>this package</span></div>
          <div class="kv"><span>Stand (Standalone) slot</span><span>empty</span></div>
          <div class="kv"><span>Walk action scale</span><span>1.0</span></div>
          <div class="kv"><span>Head and legs lowpass</span><span>1.0 and 1.0</span></div>
          <div class="kv"><span>Voltage adaptation</span><span>off</span></div>
          <div class="small muted" style="margin-top:10px">Geas policies are trained without target filters at action scale 1.0. A model in the Stand slot runs whenever the command is near zero.</div></section>
        <section class="panel"><h2>Package</h2><div class="small" style="word-break:break-all">${pkg ? esc(pkg.split("/").slice(-1)[0]) : "none yet"}</div>
          ${res && res.onnx_sha256 ? `<div class="kv"><span>ONNX sha256</span><span>${esc(res.onnx_sha256.slice(0, 12))}...</span></div>` : ""}</section>
      </aside>
    </div>
    ${outText ? `<section class="panel"><details><summary style="cursor:pointer">Export output</summary><pre class="code" style="margin-top:10px">${esc(outText.slice(-6000))}</pre></details></section>` : ""}`;
  const rv = $("#reveal");
  if (rv) rv.onclick = () => call("reveal", { path: pkg }).catch((e) => toast(String(e)));
}


// ---------- Workspace setup ----------
let wsInfo = null;
async function loadWs() {
  try { wsInfo = await call("workspace_info"); } catch (e) { wsInfo = null; }
  return wsInfo;
}
async function viewSetup() {
  navOn("");
  const w = (await loadWs()) || {};
  const state = !w.valid ? `<span style="color:var(--bad)">not a Geas workspace</span>` : !w.geas_ok ? `<span style="color:var(--warn)">found, but geas is not built yet</span>` : "ready";
  $("#view").innerHTML = `
    <div style="max-width:760px;display:flex;flex-direction:column;gap:20px">
      <div><div class="kicker">Setup</div><h1>Geas workspace</h1></div>
      <section class="panel" style="display:flex;flex-direction:column;gap:10px">
        <div class="kv"><span>In use</span><span>${esc(w.path || "")}</span></div>
        <div class="kv"><span>Set by</span><span>${esc(w.source || "")}</span></div>
        <div class="kv"><span>State</span><span>${state}</span></div>
        <div class="kv"><span>App version</span><span>${esc(w.app_version || "")}</span></div>
      </section>
      <section class="panel" style="display:flex;flex-direction:column;gap:12px">
        <h2 style="margin:0">Choose a workspace</h2>
        <div class="small muted">The app trains, evaluates and exports through a Geas workspace: the folder with the trainers, robot files and run folders. Either:</div>
        <ol class="small" style="margin:0;padding-left:18px;line-height:1.7">
          <li>Download <b>geas-&lt;version&gt;-macos-arm64.tar.gz</b> from the GitHub release, unpack it, and run <code>scripts/setup.sh</code> in it once (fetches the robot models, makes the Python environments).</li>
          <li>Or clone the geas repo, then <code>cargo build --release</code> and <code>scripts/setup.sh</code>.</li>
        </ol>
        <label class="f">Workspace folder<input id="wspath" type="text" spellcheck="false" placeholder="~/geas-${esc(w.app_version || "<version>")}-macos-arm64" value="${esc(w.valid ? w.path : "")}"><span>Paste the folder's path (in Finder: right-click the folder, hold Option, Copy as Pathname)</span></label>
        <div><button class="btn primary" id="wsset">Use this folder</button></div>
      </section>
    </div>`;
  $("#wsset").onclick = async () => {
    const path = $("#wspath").value.trim();
    if (!path) return;
    try {
      wsInfo = await call("set_workspace", { path });
      toast(wsInfo.geas_ok ? "Workspace set" : "Workspace set; run scripts/setup.sh in it to build geas", 8000);
      loadSys();
      if (wsInfo.geas_ok) location.hash = "#/runs"; else viewSetup();
    } catch (e) { toast(String(e), 10000); }
  };
}

// ---------- Router ----------
async function route() {
  const h = decodeURIComponent(location.hash || "#/runs");
  try {
    if (!wsInfo) await loadWs();
    if (h === "#/setup" || !wsInfo || !wsInfo.valid || !wsInfo.geas_ok) await viewSetup();
    else if (h.startsWith("#/run/")) await viewRun(h.slice(6));
    else if (h === "#/new") await viewNew();
    else if (h.startsWith("#/deploy/")) await viewDeploy(h.slice(9));
    else if (h === "#/deploy") await viewDeploy(null);
    else await viewRuns();
  } catch (e) {
    $("#view").innerHTML = `<div class="empty">${esc(e)}</div>`;
  }
  $("#view").focus?.();
}
window.addEventListener("hashchange", () => { poll(null); route(); });
loadWs().then(() => { loadSys(); route(); });
