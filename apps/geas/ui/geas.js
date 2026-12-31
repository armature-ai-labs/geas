// SPDX-License-Identifier: Apache-2.0
// Train, Runs, Deploy and Serve: the views of the first Geas app (apps/geas-desktop), moved into this app on
// 20 Dec 2026. They draw into <main id="view"> (app.js mounts it for these routes) over the Rust commands in
// app/src-tauri/src/geas.rs. They need the desktop app: in a browser there is no __TAURI__ to call.
const T = window.__TAURI__;
const call = (cmd, args) => {
  if (!T) return Promise.reject(new Error("Training, runs and serving work in the Geas desktop app, not in a browser."));
  return T.core.invoke(cmd, args || {});
};
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const n0 = (x) => (x == null ? "—" : Math.round(x).toLocaleString("en-IN"));
const n2 = (x, d = 2) => (x == null ? "—" : Number(x).toFixed(d));
const dur = (s) => {
  if (s == null) return "—";
  const m = Math.round(s / 60);
  return m < 60 ? `${m} min` : `${Math.floor(m / 60)} h ${m % 60} min`;
};
// Names for runs from before Geas kept the task in the run folder.
const TASK = { velocity: "Walk", standup: "Get up", "standup-roll": "Roll, then get up", "standup-roll2": "Roll, then kneel", "standup-smooth": "Get up, smooth" };
const MOTOR = { hd1910: "HD-1910", xl330: "XL330" };
const taskTitle = (r) => r.task_title || TASK[r.task] || r.task || "run";
const kindOf = (r) => r.task_kind || ((r.task || "").startsWith("standup") ? "get-up" : "walk");
const lower1 = (s) => s.charAt(0).toLowerCase() + s.slice(1);
const runTitle = (r) => `${MOTOR[r.motor] || r.motor || "?"} ${lower1(taskTitle(r))}${r.seed != null ? `, seed ${r.seed}` : ""}`;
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
    ($("#sys") || {}).innerHTML = `<b>${esc((s.chip || "Mac").replace("Apple ", ""))}${s.gpu_cores ? ` · ${esc(s.gpu_cores)}-core GPU` : ""}</b><br>` +
      `${s.memory_gb ? `${Math.round(s.memory_gb)} GB memory<br>` : ""}geas ${s.geas_ok ? "built" : "<span style='color:var(--bad)'>not built</span>"}${s.commit ? ` · ${esc(s.commit)}` : ""}<br>` +
      `Geas app ${esc(w.app_version || "")} · <a href="#/setup" title="${esc(w.path || "")}">workspace</a>`;
  } catch (e) {
    ($("#sys") || {}).textContent = String(e);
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
  const keep = (r) => runFilter === "all" || (runFilter === "walk" ? kindOf(r) === "walk" : runFilter === "getup" ? kindOf(r) === "get-up" : r.physics === runFilter);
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
      <div class="chips"><span class="chip">${esc(taskTitle(r))}</span><span class="chip">microDuck ${esc(MOTOR[r.motor] || r.motor)}</span>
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
let tasks = [], tasksWhy = "";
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
  try { tasks = await call("task_list"); tasksWhy = ""; } catch (e) { tasks = []; tasksWhy = String(e); }
  const own = tasks.filter((t) => !t.builtin);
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
          ${tasksWhy ? `<div class="empty">${esc(tasksWhy)}</div>` : ""}
          ${own.concat(tasks.filter((t) => t.builtin)).map((t) => t.error
            ? `<div class="panel" style="padding:12px"><b>This task file cannot be used</b><pre class="code" style="white-space:pre-wrap;word-break:break-word">${esc(t.error)}</pre></div>`
            : card(form.task === t.name, `data-task="${esc(t.name)}" data-iters="${t.iterations}"`, `<b>${esc(t.title)}</b>${t.builtin ? "" : `<span class="sub">Your task · projects/${esc(t.name)}</span>`}<span class="meta">${esc(t.about)} · ${n0(t.iterations)} iterations suggested</span>${(t.warnings || []).map((w) => `<span class="meta" style="color:var(--warn)">${esc(w)}</span>`).join("")}`)).join("")}
          <div class="small muted">Make your own in Terminal: <code>geas new my-walk --from velocity-real</code>, change projects/my-walk/task.toml, and it shows up here.</div>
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
        <pre class="code">geas train --task ${esc(form.task)} --motor ${form.motor} \\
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


// ---------- Serve (geas serve: SmolVLA for LeRobot robot clients) ----------
// Measured 17 Dec 2026 on an M2 Max, two 640x480 cameras (docs/geas-serve.md).
const PRECS = {
  smolvla: [
    ["float16", "fp16", "recommended", 128, "0.09%"],
    ["bfloat16", "bf16", "", 146, "0.55%"],
    ["float32", "fp32", "reference", 154, "0"],
  ],
  // pi0 (18 Dec 2026): float32 is the fastest on an M2 Max for this model, and the reference.
  pi0: [
    ["float32", "fp32", "recommended", 661, "0"],
    ["float16", "fp16", "", 839, "0.1%"],
    ["bfloat16", "bf16", "", 864, "1.4%"],
  ],
};
// pi0.5 (19 Dec 2026): Rust on ggml from a GGUF; precision is set by the file (f16 matches PyTorch).
PRECS.pi05 = [["float32", "GGUF", "Rust on ggml", 591, "0"]];
const TARGET = { smolvla: 150, pi0: 800, pi05: 800 }; // ms per chunk; pi0 fits LeRobot's ~0.83 s window at 30 Hz
const KIND = { smolvla: "SmolVLA", pi0: "pi0", pi05: "pi0.5" };
const srv = { model: null, dtype: "float16", fps: 30, port: 8080, remote: false, cams: {}, task: "", armPort: "", armId: "",
  limits: true, maxSpeed: 180, maxJump: 20, leadPort: "", leadId: "", dataset: "so101_demos", episodes: 50, epSeconds: 30 };
const base = (p) => String(p || "").split("/").filter(Boolean).pop() || "";
const ago = (s) => (s < 60 ? `${Math.round(s)} s` : dur(s));

async function serveDot() {
  try {
    const s = await call("serve_status");
    const d = $("#servedot");
    if (d) d.hidden = !s.running;
  } catch (e) { /* the dot is a hint only */ }
}

async function viewServe() {
  navOn("serve");
  const s = await call("serve_status");
  if (s.running) return viewServeRunning(s);
  return viewServeSetup(s);
}

async function viewServeSetup(last) {
  const [models, env] = await Promise.all([call("serve_models"), call("serve_env")]);
  if (!srv.model || !models.some((m) => m.path === srv.model)) srv.model = models.length ? models[0].path : srv.model;
  const m = models.find((x) => x.path === srv.model) || null;
  const kind = (m && m.kind) || "smolvla";
  const PREC = PRECS[kind] || PRECS.smolvla;
  if (srv.kind !== kind) { srv.kind = kind; srv.dtype = PREC[0][0]; }
  const mcams = m ? m.cameras : [];
  const defaults = ["front", "wrist", ""];
  mcams.forEach((c, i) => { if (!(c in srv.cams)) srv.cams[c] = defaults[i] ?? ""; });
  const envOk = env.python && env.lerobot && env.mlx;
  if (!srv.portSet && env.free_port) srv.port = env.free_port;
  const failed = last && last.status && last.status.state === "failed" ? last : null;
  const ended = last && last.settings && !last.running && !last.settings.stopped && !failed ? last : null;
  $("#view").innerHTML = `
    <div><div class="kicker">Serve · preview</div><h1>Run a robot policy on this Mac</h1>
      <div class="small soft" style="margin-top:8px;max-width:760px">The Mac's GPU runs the model; the robot's computer sends camera frames and joint positions and gets back the next ${m && m.chunk ? m.chunk : 50} actions. Any LeRobot robot client (LeRobot 0.6.1) works as it is.</div></div>
    ${failed || ended ? `<div class="panel" style="border-color:#6B2E22"><h2>The last server stopped${failed ? ` with an error` : ""}</h2>
      <div class="small" style="color:#F2B3A6">${esc((failed && failed.status.error) || "it exited; the log is below")}</div>
      <details style="margin-top:10px"><summary class="small" style="cursor:pointer">Server log</summary><pre class="code" style="margin-top:8px">${esc((last.log || []).join("\n"))}</pre></details></div>` : ""}
    <div class="row">
      <div class="grow" style="display:flex;flex-direction:column;gap:20px">
        <section class="panel" style="display:flex;flex-direction:column;gap:12px"><h2 style="margin:0">1 · Model</h2>
          ${models.length ? `<div class="pick" style="grid-template-columns:1fr">${models.map((x) => `<button type="button" class="card${x.path === srv.model ? " on" : ""}" aria-pressed="${x.path === srv.model}" data-model="${esc(x.path)}">
            <b>${esc(x.name)}</b><span class="sub">${KIND[x.kind] || x.kind} · ${x.cameras.length} camera input${x.cameras.length === 1 ? "" : "s"} (${esc(x.cameras.join(", "))}) · ${(x.kind === "pi0" || x.kind === "pi05") && x.joints === 32 ? "up to 32" : (x.joints ?? "?")} joints · ${x.chunk ?? "?"} actions per chunk</span>
            <span class="meta">${esc(x.path)} · ${n0(x.size_mb)} MB</span></button>`).join("")}</div>`
            : `<div class="empty" style="padding:16px;text-align:left">No SmolVLA or pi0 checkpoints found. Put one in a <b>models/</b> folder next to the workspace (for example <b>smolvla_base</b> or <b>pi0_base</b> from Hugging Face: lerobot/smolvla_base, lerobot/pi0_base), or give its folder below.</div>`}
          <label class="f">Or a checkpoint folder on this Mac<input id="mpath" type="text" spellcheck="false" placeholder="~/models/my_so101_policy"></label>
        </section>
        <section class="panel" style="display:flex;flex-direction:column;gap:12px"><h2 style="margin:0">2 · Speed and precision</h2>
          <div class="small muted">Two cameras at 640 x 480, measured on an M2 Max. Difference = how far the actions move from full precision.</div>
          <div class="pick" role="radiogroup" aria-label="Precision" style="grid-template-columns:repeat(auto-fit,minmax(170px,1fr))">${PREC.map(([k, n, note, ms, diff]) => `<button type="button" role="radio" class="card${srv.dtype === k ? " on" : ""}" aria-checked="${srv.dtype === k}" data-dtype="${k}">
            <span><b>${n}</b>${note ? ` · <span class="soft small">${note}</span>` : ""}</span><span style="font-size:22px">${ms} ms</span><span class="meta">difference ${diff}</span></button>`).join("")}</div>
        </section>
        <section class="panel" style="display:flex;flex-direction:column;gap:12px"><h2 style="margin:0">3 · Robot and cameras</h2>
          <div class="fields">
            <label class="f">Robot control rate (Hz)<input id="sfps" type="number" min="1" max="200" value="${srv.fps}"><span>actions are 1/rate apart</span></label>
            <label class="f">Port<input id="sport" type="number" min="1024" max="65535" value="${srv.port}"><span>a free one is suggested</span></label>
          </div>
          ${mcams.length ? `<div class="scroll"><table class="t"><thead><tr><th>Model input</th><th>Robot camera name</th></tr></thead><tbody>
            ${mcams.map((c) => `<tr><th scope="row" style="font-weight:400">${esc(c)}</th><td><input data-cam="${esc(c)}" type="text" spellcheck="false" value="${esc(srv.cams[c] || "")}" placeholder="(not used)" aria-label="Robot camera for ${esc(c)}" style="width:100%;background:var(--deep);border:1px solid var(--line2);border-radius:6px;padding:7px 10px;color:var(--text)"></td></tr>`).join("")}
          </tbody></table></div><div class="small muted">Use the names the robot client gives its cameras (its --robot.cameras keys). Inputs left empty are not used.</div>` : ""}
        </section>
        <section class="panel" style="display:flex;flex-direction:column;gap:12px"><h2 style="margin:0">4 · Safety limits</h2>
          <div class="seg" role="radiogroup" aria-label="Safety limits">
            <button role="radio" aria-checked="${srv.limits}" class="${srv.limits ? "on" : ""}" data-limits="1">On</button>
            <button role="radio" aria-checked="${!srv.limits}" class="${!srv.limits ? "on" : ""}" data-limits="0">Off</button></div>
          ${srv.limits ? `<div class="fields">
            <label class="f">Joint speed limit<input id="smax" type="number" min="1" max="2000" value="${srv.maxSpeed}"><span>degrees per second; gripper 200 %/s</span></label>
            <label class="f">First-step jump limit<input id="sjump" type="number" min="1" max="360" value="${srv.maxJump}"><span>degrees from where the arm is</span></label>
          </div>` : ""}
          <div class="small muted">Every chunk is checked before it leaves this Mac: no joint moves faster than the limit, and a chunk cannot start far from where the arm is. Degrees are LeRobot 0.6.1's default for the SO-101. A Hold button stops the arm while serving. These are software limits: keep a hand on the arm's power switch.</div>
        </section>
      </div>
      <aside class="side2" style="display:flex;flex-direction:column;gap:20px">
        <section class="panel" style="display:flex;flex-direction:column;gap:12px"><h2 style="margin:0">Who can connect</h2>
          <div class="seg" role="radiogroup" aria-label="Who can connect">
            <button role="radio" aria-checked="${!srv.remote}" class="${!srv.remote ? "on" : ""}" data-remote="0">Only this Mac</button>
            <button role="radio" aria-checked="${srv.remote}" class="${srv.remote ? "on" : ""}" data-remote="1">This network</button></div>
          <div class="small muted">${srv.remote ? `Listens on all of this Mac's addresses, port ${srv.port}: for an arm on its own computer.` : `127.0.0.1:${srv.port}: the robot client runs on this Mac.`}</div>
          <div class="small" style="color:#EAB779;line-height:1.6;border:1px solid #4A3A22;background:#1E1912;border-radius:6px;padding:10px 12px">LeRobot's protocol has no password, and anyone who can connect can run code on this Mac. Open it to the network only on a cable or a private lab network you trust.</div>
        </section>
        <section class="panel"><h2>Ready to serve</h2>
          <div class="kv"><span>Serve environment</span><span style="color:${env.python ? "var(--ok)" : "var(--bad)"}">${env.python ? "installed" : "missing"}</span></div>
          <div class="kv"><span>LeRobot protocol</span><span>${esc(env.lerobot || "missing")}</span></div>
          <div class="kv"><span>MLX</span><span>${esc(env.mlx || "missing")}</span></div>
          <div class="kv"><span>First chunk after start</span><span>after loading and warm-up</span></div>
          ${envOk ? "" : `<div class="small muted" style="margin-top:10px">Set it up once in the workspace: <b>${esc(env.setup)}</b></div>`}
          <button class="btn primary" id="sstart" style="margin-top:14px;justify-content:center;width:100%" ${envOk && (m || false) ? "" : "disabled"}>Start serving</button>
        </section>
      </aside>
    </div>`;
  const re = () => viewServeSetup(last);
  const keep = () => {
    if ($("#smax")) srv.maxSpeed = Math.max(1, parseFloat($("#smax").value || "180"));
    if ($("#sjump")) srv.maxJump = Math.max(1, parseFloat($("#sjump").value || "20"));
    srv.fps = Math.max(1, parseInt($("#sfps").value || "30", 10));
    const pv = Math.max(1024, parseInt($("#sport").value || "8080", 10));
    if (pv !== srv.port) srv.portSet = true;
    srv.port = pv;
    document.querySelectorAll("[data-cam]").forEach((i) => (srv.cams[i.dataset.cam] = i.value.trim()));
  };
  document.querySelectorAll("[data-model]").forEach((b) => (b.onclick = () => { keep(); srv.model = b.dataset.model; re(); }));
  document.querySelectorAll("[data-dtype]").forEach((b) => (b.onclick = () => { keep(); srv.dtype = b.dataset.dtype; re(); }));
  document.querySelectorAll("[data-remote]").forEach((b) => (b.onclick = () => { keep(); srv.remote = b.dataset.remote === "1"; re(); }));
  document.querySelectorAll("[data-limits]").forEach((b) => (b.onclick = () => { keep(); srv.limits = b.dataset.limits === "1"; re(); }));
  $("#mpath").onchange = () => { const v = $("#mpath").value.trim(); if (v) { keep(); srv.model = v; toast("Using that folder; it is checked when the server starts"); $("#sstart").disabled = !envOk; } };
  $("#sstart").onclick = async () => {
    keep();
    $("#sstart").disabled = true;
    // Only the selected model's cameras: srv.cams also remembers names typed for other models.
    const rename = Object.entries(srv.cams).filter(([c, r]) => r && mcams.includes(c)).map(([c, r]) => [r, c]);
    try {
      const s = await call("serve_start", { model: srv.model, dtype: srv.dtype, port: srv.port, fps: srv.fps, allowRemote: srv.remote, rename,
        limits: srv.limits, maxSpeed: srv.maxSpeed, maxJump: srv.maxJump });
      serveDot();
      viewServeRunning(s);
    } catch (e) { toast(String(e), 10000); $("#sstart").disabled = false; }
  };
  poll(null);
}

function serveCommand(s) {
  const st = s.status || {}, set = s.settings || {};
  const host = set.allow_remote ? (s.lan_ip || "[THIS MAC'S ADDRESS]") : "127.0.0.1";
  const cams = Object.entries(set.rename || []).length ? set.rename : [];
  let names = (Array.isArray(cams) ? cams : []).map((p) => p[0]).filter(Boolean);
  if (!names.length) names = st.model_cameras || [];
  const camCfg = names.map((n, i) => `${n}: {type: opencv, index_or_path: ${i}, width: 640, height: 480, fps: ${set.fps || 30}}`).join(", ");
  return [
    "python -m lerobot.async_inference.robot_client \\",
    `  --server_address=${host}:${set.port || 8080} \\`,
    `  --robot.type=so101_follower --robot.port=${srv.armPort || "[ARM SERIAL PORT]"} --robot.id=${srv.armId || "[ARM ID]"} \\`,
    `  --robot.cameras="{${camCfg}}" \\`,
    `  --robot.max_relative_target=${set.limits === false ? 20 : Math.max(1, Math.round(Math.max(set.max_jump || 20, (set.max_speed || 180) / (set.fps || 30))))} \\`,
    `  --task="${(srv.task || st.task || "[WHAT THE ARM SHOULD DO]").replace(/"/g, "'")}" \\`,
    `  --policy_type=${set.kind || "smolvla"} --pretrained_name_or_path="${String(set.model || "").replace(/"/g, '\\"')}" \\`,
    ...(set.kind === "pi0" || set.kind === "pi05" ? ["  --chunk_size_threshold=0.7 \\"] : []),
    `  --actions_per_chunk=${st.chunk || 50} --fps=${set.fps || 30}`,
  ].join("\n");
}

function recordCommand(s) {
  const set = s.settings || {}, st = s.status || {};
  let names = (Array.isArray(set.rename) ? set.rename : []).map((p) => p[0]).filter(Boolean);
  if (!names.length) names = st.model_cameras || [];
  const camCfg = names.map((n, i) => `${n}: {type: opencv, index_or_path: ${i}, width: 640, height: 480, fps: ${set.fps || 30}}`).join(", ");
  const ds = (srv.dataset || "so101_demos").replace(/[^A-Za-z0-9_.-]/g, "_");
  return [
    "lerobot-record \\",
    `  --robot.type=so101_follower --robot.port=${srv.armPort || "[ARM SERIAL PORT]"} --robot.id=${srv.armId || "[ARM ID]"} \\`,
    `  --robot.cameras="{${camCfg}}" \\`,
    `  --teleop.type=so101_leader --teleop.port=${srv.leadPort || "[LEADER ARM SERIAL PORT]"} --teleop.id=${srv.leadId || "[LEADER ARM ID]"} \\`,
    `  --dataset.repo_id=armature/${ds} --dataset.root=./datasets/${ds} \\`,
    `  --dataset.single_task="${(srv.task || st.task || "[WHAT THE ARM SHOULD DO]").replace(/"/g, "'")}" \\`,
    `  --dataset.num_episodes=${srv.episodes || 50} --dataset.episode_time_s=${srv.epSeconds || 30} --dataset.reset_time_s=10 \\`,
    `  --dataset.fps=${set.fps || 30} --dataset.push_to_hub=false --display_data=true`,
  ].join("\n");
}

function latencyChart(series, target = 150) {
  if (!series || series.length < 2) return `<div class="empty">The chart starts when the robot sends frames.</div>`;
  const W = 760, H = 180, lo = Math.min(target * 0.66, ...series) - 5, hi = Math.max(target * 1.07, ...series) + 5;
  const y = (v) => H - 20 - ((v - lo) / (hi - lo)) * (H - 40);
  const x = (i) => 40 + (i * (W - 50)) / Math.max(1, series.length - 1);
  const ticks = [lo, (lo + hi) / 2, hi].map((v) => Math.round(v / 10) * 10);
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img" aria-label="Round trip per chunk, last ${series.length} chunks, median ${Math.round(series.slice().sort((a, b) => a - b)[series.length >> 1])} ms">
    <g font-size="10" fill="#A7A49C">${ticks.map((t) => `<line x1="40" x2="${W}" y1="${y(t)}" y2="${y(t)}" stroke="#2C2C29"/><text x="0" y="${y(t) + 4}">${t}</text>`).join("")}
    <line x1="40" x2="${W}" y1="${y(target)}" y2="${y(target)}" stroke="#E0703A" stroke-dasharray="4 4"/><text x="${W - 70}" y="${y(target) - 6}">${target} target</text></g>
    <polyline fill="none" stroke="#FFFFFF" stroke-width="1.6" points="${series.map((v, i) => `${x(i).toFixed(0)},${y(v).toFixed(0)}`).join(" ")}"/></svg>`;
}

function serveLive(s) {
  const st = s.status || {}, set = s.settings || {}, L = s.latency || {};
  const since = st.last_obs_at ? s.now - st.last_obs_at : null;
  const connected = since != null && since < 3;
  const state = st.state || "starting";
  const cams = st.cameras ? Object.entries(st.cameras).map(([a, b]) => `${esc(a)} → ${esc(b)}`).join(", ") : "";
  $("#srv-state").textContent = !s.running ? "stopped" : connected ? "serving a robot" : state;
  $("#srv-sub").textContent = `${set.dtype === "float16" ? "fp16" : set.dtype === "bfloat16" ? "bf16" : "fp32"} · ${set.allow_remote ? `this network (${s.lan_ip || "?"}:${set.port})` : `only this Mac (127.0.0.1:${set.port})`} · up ${ago(s.now - (st.started || set.started))}`;
  $("#srv-live").innerHTML = !s.running
    ? `<span class="small" style="color:#F2B3A6">The server is not running${st.error ? `: ${esc(st.error)}` : ""}.</span>`
    : connected
      ? `<span style="display:flex;align-items:center;gap:8px"><span class="dot ok"></span><b>Robot connected</b></span><span class="small soft">${st.joints ?? "?"} joints · ${set.fps} Hz</span>${cams ? `<span class="small soft">cameras ${cams}</span>` : ""}${st.task ? `<span class="small soft">task "${esc(st.task)}"</span>` : ""}`
      : ["loading model", "warming up"].includes(state)
        ? `<span style="display:flex;align-items:center;gap:8px"><span class="dot"></span>${state === "loading model" ? "Loading the model" : "Warming up the GPU kernels"}...</span>`
        : `<span style="display:flex;align-items:center;gap:8px"><span class="dot"></span>Waiting for a robot client${since != null ? ` (last frame ${ago(since)} ago)` : ""}</span>`;
  const f = (v) => (v == null ? "—" : `${Math.round(v)} ms`);
  $("#srv-tiles").innerHTML = `
    <div class="tile"><div class="k">Model time, median</div><div class="v">${f(L.inference_median)}</div><div class="small muted">last ${Math.min(100, L.count || 0)} chunks</div></div>
    <div class="tile"><div class="k">${s.round_trip_kind === "client" ? "Round trip, median" : "Frame in to actions, median"}</div><div class="v">${f(L.round_trip_median)}</div><div class="small muted">${L.round_trip_p90 != null ? `90% under ${Math.round(L.round_trip_p90)} ms · ` : ""}target ${TARGET[set.kind] || 150}</div></div>
    <div class="tile"><div class="k">Chunks served</div><div class="v">${n0(st.chunks || 0)}</div><div class="small muted">${st.actions_per_chunk || st.chunk || 50} actions each</div></div>
    <div class="tile"><div class="k">Frames skipped</div><div class="v">${n0(st.skipped || 0)}</div><div class="small muted">same as the last one used</div></div>`;
  $("#srv-chart").innerHTML = latencyChart(L.series, TARGET[set.kind] || 150);
  const inf = L.inference_median, srvm = L.server_median, rt = L.round_trip_median;
  $("#srv-time").innerHTML = inf == null ? `<div class="small muted">After the first chunk.</div>` : `
    <div class="kv"><span>Model on the GPU</span><span>${f(inf)}</span></div>
    <div class="kv"><span>Waiting and preparing frames</span><span>${f(Math.max(0, srvm - inf))}</span></div>
    ${s.round_trip_kind === "client" ? `<div class="kv"><span>Client and network</span><span>${f(Math.max(0, rt - srvm))}</span></div>` : `<div class="kv"><span>Network</span><span class="muted">measured on the robot side</span></div>`}`;
  $("#srv-log").textContent = (s.log || []).join("\n");
  $("#srv-cmd").textContent = serveCommand(s);
  if ($("#rec-cmd")) $("#rec-cmd").textContent = recordCommand(s);
}

function viewServeRunning(s) {
  const set = s.settings || {};
  $("#view").innerHTML = `
    <div class="head"><div><div class="kicker">Serve · <span id="srv-state"></span></div><h1>${esc(base(set.model))} on this Mac</h1>
      <div class="small soft" id="srv-sub" style="margin-top:8px"></div></div>
      <div class="btns"><button class="btn" id="srv-change">Change model</button><button class="btn primary" id="srv-stop">Stop serving</button></div></div>
    <div class="live" id="srv-live"></div>
    <div class="tiles" id="srv-tiles"></div>
    <div class="row">
      <section class="panel grow"><div style="display:flex;justify-content:space-between;gap:12px;align-items:baseline"><h2>${s.round_trip_kind === "client" ? "Round trip" : "Frame in to actions"} per chunk</h2><span class="small muted">last 60 chunks</span></div>
        <div id="srv-chart"></div>
        <div class="small muted" style="margin-top:8px">The arm keeps acting from the previous chunk while the next one is computed, so this time covers a few of its control steps.</div></section>
      <aside class="side2" style="display:flex;flex-direction:column;gap:20px">
        <section class="panel"><h2>Where the time goes</h2><div id="srv-time"></div></section>
        <section class="panel"><h2>Safety</h2>
          <div class="kv"><span>Limits</span><span>${set.limits === false ? "off" : `${set.max_speed || 180} °/s · jump ${set.max_jump || 20}°`}</span></div>
          <div class="kv"><span>Chunks limited</span><span id="srv-lim">0</span></div>
          <button class="btn" id="srv-hold" style="margin-top:12px;justify-content:center;width:100%">Hold the arm</button>
          <div class="small muted" style="margin-top:8px">Hold sends the arm's own position back, so it stops within about a second. Software only: keep a hand on the power switch.</div>
        </section>
        <section class="panel"><h2>Log</h2>
          <div class="kv"><span>Latency log</span><span>on</span></div>
          <div class="small muted" style="word-break:break-all;margin-top:6px">${esc(set.latency || "")}</div>
        </section>
      </aside>
    </div>
    <section class="panel" style="display:flex;flex-direction:column;gap:12px">
      <div class="head" style="align-items:center"><h2 style="margin:0">Start the arm (run this where the arm is plugged in, in a LeRobot 0.6.1 environment)</h2><div class="btns"><button class="btn" id="srv-sim">Test with a simulated arm (30 s)</button><button class="btn" id="srv-copy">Copy command</button></div></div>
      <div class="fields">
        <label class="f">Task<input id="srv-task" type="text" value="${esc(srv.task)}" placeholder="Pick up the red cube and place it in the box"></label>
        <label class="f">Arm serial port<input id="srv-arm" type="text" spellcheck="false" value="${esc(srv.armPort)}" placeholder="/dev/tty.usbmodem..."></label>
        <label class="f">Arm id (its calibration)<input id="srv-armid" type="text" spellcheck="false" value="${esc(srv.armId)}" placeholder="my_follower"></label>
      </div>
      <pre class="code" id="srv-cmd" style="white-space:pre;overflow-x:auto"></pre>
    </section>
    <section class="panel" style="display:flex;flex-direction:column;gap:12px">
      <div class="head" style="align-items:center"><h2 style="margin:0">Record demonstrations for fine-tuning (with the leader arm, where the arms are plugged in)</h2><div class="btns"><button class="btn" id="rec-copy">Copy command</button></div></div>
      <div class="small muted">Fine-tuning needs every frame at the full control rate, so demos are recorded on the arm's computer with LeRobot, not by this server (the robot client sends it a frame only about once a second). About 50 demos of one task is a good start. Needs LeRobot with its dataset extra on that computer: <b>pip install 'lerobot[dataset]==0.6.1'</b>. The dataset folder is then used to fine-tune the model.</div>
      <div class="fields">
        <label class="f">Dataset name<input id="rec-ds" type="text" spellcheck="false" value="${esc(srv.dataset)}"></label>
        <label class="f">Demos<input id="rec-n" type="number" min="1" max="1000" value="${srv.episodes}"></label>
        <label class="f">Seconds per demo<input id="rec-sec" type="number" min="5" max="600" value="${srv.epSeconds}"></label>
        <label class="f">Leader arm serial port<input id="rec-lp" type="text" spellcheck="false" value="${esc(srv.leadPort)}" placeholder="/dev/tty.usbmodem..."></label>
        <label class="f">Leader arm id<input id="rec-lid" type="text" spellcheck="false" value="${esc(srv.leadId)}" placeholder="my_leader"></label>
      </div>
      <pre class="code" id="rec-cmd" style="white-space:pre;overflow-x:auto"></pre>
    </section>
    <section class="panel"><details><summary class="small" style="cursor:pointer">Server log</summary><pre class="code" id="srv-log" style="margin-top:8px"></pre></details></section>`;
  let cur = s;
  serveLive(cur);
  const upd = () => { $("#srv-cmd").textContent = serveCommand(cur); $("#rec-cmd").textContent = recordCommand(cur); };
  const holdBtn = () => {
    const h = !!cur.hold;
    $("#srv-hold").textContent = h ? "Release the arm" : "Hold the arm";
    $("#srv-hold").classList.toggle("primary", h);
    $("#srv-lim").textContent = n0((cur.status || {}).chunks_limited || 0);
  };
  holdBtn();
  upd();
  $("#srv-hold").onclick = async () => {
    try { cur = await call("serve_hold", { on: !cur.hold }); holdBtn(); toast(cur.hold ? "Holding: the arm stays where it is" : "Released: the model drives the arm again"); } catch (e) { toast(String(e), 8000); }
  };
  [["#rec-ds", "dataset"], ["#rec-lp", "leadPort"], ["#rec-lid", "leadId"]].forEach(([id, k]) => ($(id).oninput = (e) => { srv[k] = e.target.value.trim(); upd(); }));
  [["#rec-n", "episodes"], ["#rec-sec", "epSeconds"]].forEach(([id, k]) => ($(id).oninput = (e) => { srv[k] = Math.max(1, parseInt(e.target.value || "1", 10)); upd(); }));
  $("#rec-copy").onclick = async () => {
    try { await navigator.clipboard.writeText(recordCommand(cur)); toast("Command copied"); } catch (e) { toast("Could not copy: select the command and copy it"); }
  };
  $("#srv-task").oninput = (e) => { srv.task = e.target.value; upd(); };
  $("#srv-arm").oninput = (e) => { srv.armPort = e.target.value.trim(); upd(); };
  $("#srv-armid").oninput = (e) => { srv.armId = e.target.value.trim(); upd(); };
  $("#srv-sim").onclick = async () => {
    try { await call("serve_sim", { seconds: 30 }); toast("A simulated SO-101 is sending frames for 30 s"); } catch (e) { toast(String(e), 8000); }
  };
  $("#srv-copy").onclick = async () => {
    try { await navigator.clipboard.writeText(serveCommand(cur)); toast("Command copied"); } catch (e) { toast("Could not copy: select the command and copy it"); }
  };
  const stop = async (thenSetup) => {
    $("#srv-stop").disabled = $("#srv-change").disabled = true;
    try { await call("serve_stop"); } catch (e) { toast(String(e)); }
    serveDot();
    if (thenSetup) viewServeSetup(null); else viewServe();
  };
  $("#srv-stop").onclick = () => stop(false);
  $("#srv-change").onclick = () => stop(true);
  poll(async () => {
    try {
      cur = await call("serve_status");
      if (!$("#srv-live")) return;
      serveLive(cur);
      holdBtn();
      const d = $("#servedot");
      if (d) d.hidden = !cur.running;
    } catch (e) { /* keep the last view */ }
  }, 1000);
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

// ---------- Router (called by app.js) ----------
export const isGeasRoute = (r) => r === "/setup" || r === "/new" || r === "/runs" || r === "/serve" || r === "/deploy"
  || r.startsWith("/run/") || r.startsWith("/deploy/");

export async function geasRoute() {
  const h = decodeURIComponent(location.hash || "#/runs");
  if (!$("#view")) return;
  try {
    if (!wsInfo) await loadWs();
    if (h === "#/setup" || !wsInfo || !wsInfo.valid || !wsInfo.geas_ok) await viewSetup();
    else if (h.startsWith("#/run/")) await viewRun(h.slice(6));
    else if (h === "#/new") await viewNew();
    else if (h === "#/serve") await viewServe();
    else if (h.startsWith("#/deploy/")) await viewDeploy(h.slice(9));
    else if (h === "#/deploy") await viewDeploy(null);
    else await viewRuns();
  } catch (e) {
    if ($("#view")) $("#view").innerHTML = `<div class="empty">${esc(e)}</div>`;
  }
}

// Leaving these views: stop their polling.
export function geasLeave() { poll(null); }

// The green dot on Serve in the sidebar.
export { serveDot };
if (T) { serveDot(); setInterval(serveDot, 5000); }

// macOS slows timers in background apps (App Nap): when the window comes back, reload views that only show data.
const refresh = () => {
  const h = decodeURIComponent(location.hash || "");
  if ($("#view") && (h === "#/runs" || h.startsWith("#/run/"))) { poll(null); geasRoute(); }
};
window.addEventListener("focus", refresh);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
