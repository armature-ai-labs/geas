// SPDX-License-Identifier: Apache-2.0
// Draws the duck's electronics (WebGL 2, no library): boards with their real copper, parts, cables. Millimetres.
// What is where comes from boards/duck.json and boards/hat.json; nothing about the duck is written down here.
// Drag to turn, Shift or the right button and drag to move, scroll to come closer, click a part.
import { mul, cross, sub, unit, camera } from './duckview.js';

const VS = `#version 300 es
uniform mat4 vp, m; in vec3 p, n, c; in vec2 uv; in float k; out vec3 w, vn, vc; out vec2 t; out float mk;
void main() { vec4 q = m * vec4(p, 1.0); w = q.xyz; vn = mat3(m) * n; vc = c; t = uv; mk = k; gl_Position = vp * q; }`;
const FS = `#version 300 es
precision highp float; uniform vec3 eye; uniform sampler2D tex; uniform int pic, faint; uniform vec4 tint; in vec3 w, vn, vc; in vec2 t; in float mk; out vec4 o;
void main() {
  if (pic == 0 && (mk < 0.5) != (faint == 1)) discard;
  vec3 n = normalize(vn), e = normalize(eye - w), c = pic == 1 ? texture(tex, t).rgb : vc;
  c = mix(c, tint.rgb, tint.a);
  if (dot(n, e) < 0.0) n = -n;
  vec3 up = normalize(vec3(0.35, -0.45, 1.0));
  float l = 0.46 + 0.34 * max(dot(n, up), 0.0) + 0.30 * max(dot(n, e), 0.0);
  float shine = pow(max(dot(n, normalize(up + e)), 0.0), 40.0) * 0.16;
  c = c * l + shine;
  if (mk < 0.5) c = mix(c, vec3(dot(c, vec3(0.33))), 0.6) * 0.4 + 0.02;
  if (mk > 1.5) c = mix(c, vec3(0.95, 0.5, 0.25), 0.45) + 0.06;
  o = vec4(c, faint == 1 ? 0.3 : 1.0);
}`;
const rgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);
const C = Object.fromEntries(Object.entries({ black: '#232325', grey: '#55565a', white: '#e9e6dc', green: '#3aa05c', silver: '#c3c4c6', gold: '#d6b25e', tan: '#b08b5e', cream: '#d8cfb4', red: '#cf3a2c', yellow: '#dcc23c',
  blue: '#3a66b8', servo: '#3c3e43', sole: '#8f3327', cell: '#31536e' }).map(([k, v]) => [k, rgb(v)]));
export const STRAND = { power: C.red, ground: [0.1, 0.1, 0.11], data: C.white, three: C.red, sense: C.blue, sound: C.yellow, picture: [0.78, 0.8, 0.84] };
const MASK = '#0c5a44'; // solder mask of the HAT in the photos

/** Triangles of one group, and where each part's are. */
class Solid {
  constructor() { this.v = []; this.parts = []; this.cur = null; }
  part(id) { this.cur = { id, from: this.v.length / 9, n: 0, min: [1e9, 1e9, 1e9], max: [-1e9, -1e9, -1e9] }; this.parts.push(this.cur); }
  tri(a, b, c, col, na, nb, nc) {
    const n = na || unit(cross(sub(b, a), sub(c, a)));
    for (const [q, m] of [[a, n], [b, nb || n], [c, nc || n]]) {
      this.v.push(...q, ...m, ...col);
      for (let i = 0; i < 3; i++) { this.cur.min[i] = Math.min(this.cur.min[i], q[i]); this.cur.max[i] = Math.max(this.cur.max[i], q[i]); }
    }
    this.cur.n += 3;
  }
  quad(a, b, c, d, col) { this.tri(a, b, c, col); this.tri(a, c, d, col); }
  /** A box with its upright edges and top cut a little, so that light shows its shape. */
  box(x0, y0, z0, x1, y1, z1, col, cut = 0) {
    const ring = (z, k) => [[x0 + k, y0 + k, z], [x1 - k, y0 + k, z], [x1 - k, y1 - k, z], [x0 + k, y1 - k, z]];
    const up = z1 >= z0 ? 1 : -1, e = Math.min(cut, Math.abs(z1 - z0) / 2), L = [ring(z0, 0), ring(z1 - up * e, 0), ring(z1, cut)];
    for (let r = 0; r < 2; r++) for (let i = 0; i < 4; i++) this.quad(L[r][i], L[r][(i + 1) % 4], L[r + 1][(i + 1) % 4], L[r + 1][i], col);
    this.quad(...L[2], col);
    this.quad(...[...L[0]].reverse(), col);
  }
  disc(x, y, z0, z1, r, col, sides = 24) {
    for (let i = 0; i < sides; i++) {
      const [a, b] = [i, i + 1].map((k) => [Math.cos((k / sides) * 2 * Math.PI), Math.sin((k / sides) * 2 * Math.PI)]);
      const q = (u, z) => [x + u[0] * r, y + u[1] * r, z];
      this.tri(q(a, z0), q(b, z0), q(b, z1), col, [...a, 0], [...b, 0], [...b, 0]); this.tri(q(a, z0), q(b, z1), q(a, z1), col, [...a, 0], [...b, 0], [...a, 0]);
      this.tri([x, y, z1], q(a, z1), q(b, z1), col); this.tri([x, y, z0], q(a, z0), q(b, z0), col);
    }
  }
  /** A wire along points, or a flat ribbon. */
  tube(pts, r, col, flat = 1) {
    const sides = flat > 1 ? 4 : 7, rings = [];
    let side = null;
    pts.forEach((p, i) => {
      const f = unit(sub(pts[Math.min(i + 1, pts.length - 1)], pts[Math.max(i - 1, 0)]));
      side = side ? unit(sub(side, f.map((v) => v * (side[0] * f[0] + side[1] * f[1] + side[2] * f[2])))) : unit(cross(f, Math.abs(f[2]) > 0.9 ? [1, 0, 0] : [0, 0, 1]));
      const u = cross(side, f);
      rings.push(Array.from({ length: sides }, (_, k) => {
        const a = ((k + 0.5) / sides) * 2 * Math.PI, n = side.map((s, j) => s * Math.cos(a) + u[j] * Math.sin(a));
        return [p.map((v, j) => v + r * (side[j] * Math.cos(a) * flat + u[j] * Math.sin(a))), n];
      }));
    });
    for (let i = 0; i + 1 < rings.length; i++) for (let k = 0; k < sides; k++) {
      const a = rings[i][k], b = rings[i][(k + 1) % sides], c = rings[i + 1][(k + 1) % sides], d = rings[i + 1][k];
      this.tri(a[0], b[0], c[0], col, a[1], b[1], c[1]); this.tri(a[0], c[0], d[0], col, a[1], c[1], d[1]);
    }
  }
}

const kindOf = (p) => p.kind || (/^(TP|FID)/.test(p.ref) ? 'pad' : /Dynamixel/.test(p.value) ? 'jst' : /Screw/.test(p.value) ? 'screw' : /JST SH/.test(p.value) ? 'qwiic' : /Header/.test(p.value) ? 'socket'
  : p.ref === 'C19' ? 'can' : p.ref[0] === 'L' ? 'coil' : /^(R|TH|FB)/.test(p.ref) ? 'r' : p.ref[0] === 'C' ? 'c' : /^(MK|Y)/.test(p.ref) ? 'metal' : 'chip');

/** One part on a board: z is the board's face, s is 1 for its top and -1 for its bottom. */
function part(S, p, face, s) {
  const k = kindOf(p), { x, y, w, d, h } = p, z = (v) => face + s * v, x0 = x - w / 2, x1 = x + w / 2, y0 = y - d / 2, y1 = y + d / 2;
  const long = w >= d, pins = (p.pads?.filter((q) => /^\d+$/.test(q[0])).length || p.pins?.length || 2);
  const along = (i, n, pitch) => { const o = (i - (n - 1) / 2) * pitch; return long ? [x + o, y] : [x, y + o]; };
  if (k === 'pad') return;
  if (k === 'chip') { S.box(x0, y0, z(0.05), x1, y1, z(h), C.black, 0.12); S.disc(x0 + 0.5, y1 - 0.5, z(h), z(h + 0.02), 0.16, C.grey, 10); }
  else if (k === 'r' || k === 'c') {
    const e = Math.max(w, d) * 0.22, body = k === 'r' ? C.black : C.tan;
    if (long) { S.box(x0 + e, y0, z(0), x1 - e, y1, z(h), body); S.box(x0, y0, z(0), x0 + e, y1, z(h * 0.98), C.silver); S.box(x1 - e, y0, z(0), x1, y1, z(h * 0.98), C.silver); }
    else { S.box(x0, y0 + e, z(0), x1, y1 - e, z(h), body); S.box(x0, y0, z(0), x1, y0 + e, z(h * 0.98), C.silver); S.box(x0, y1 - e, z(0), x1, y1, z(h * 0.98), C.silver); }
  } else if (k === 'can') { S.box(x0, y0, z(0), x1, y1, z(1.1), C.black, 0.4); S.disc(x, y, z(1.1), z(h), w * 0.46, C.silver, 28); S.box(x0 + 0.9, y - w * 0.3, z(h), x0 + 2.2, y + w * 0.3, z(h + 0.02), C.black); }
  else if (k === 'coil') S.box(x0, y0, z(0), x1, y1, z(h), C.grey, 0.7);
  else if (k === 'metal') S.box(x0, y0, z(0), x1, y1, z(h), C.silver, 0.2);
  else if (k === 'gold') { S.disc(x, y, z(0), z(h), w * 0.42, C.gold, 16); S.disc(x, y, z(h), z(h + 0.1), w * 0.15, C.black, 10); }
  else if (k === 'lens') { S.box(x0, y0, z(0), x1, y1, z(h * 0.55), C.black, 0.3); S.disc(x, y, z(h * 0.55), z(h), w * 0.38, C.grey); S.disc(x, y, z(h), z(h + 0.05), w * 0.22, [0.05, 0.06, 0.12]); }
  else if (k === 'jst' || k === 'qwiic' || k === 'ffc') {
    const col = k === 'jst' ? C.white : C.cream, t = Math.min(w, d) * 0.16, deep = h * 0.35;
    S.box(x0, y0, z(0), x1, y1, z(h - deep), col);
    S.box(x0, y0, z(h - deep), x1, y0 + t, z(h), col); S.box(x0, y1 - t, z(h - deep), x1, y1, z(h), col);
    S.box(x0, y0 + t, z(h - deep), x0 + t, y1 - t, z(h), col); S.box(x1 - t, y0 + t, z(h - deep), x1, y1 - t, z(h), col);
    if (k !== 'ffc') { const n = Math.min(pins, 4), step = (Math.max(w, d) - 2 * t) / (n + 0.4); for (let i = 0; i < n; i++) { const [a, b] = along(i, n, step); S.box(a - 0.28, b - 0.28, z(h - deep), a + 0.28, b + 0.28, z(h * 0.95), C.gold); } }
  } else if (k === 'screw') {
    S.box(x0, y0, z(0), x1, y1, z(h), C.green, 0.5);
    for (let i = 0; i < 2; i++) { const [a, b] = long || Math.abs(w - d) < 1.5 ? [x + (i - 0.5) * w / 2, y] : along(i, 2, d / 2); S.disc(a, b, z(h), z(h + 0.06), 1.25, C.silver, 18); S.box(a - 0.9, b - 0.18, z(h + 0.06), a + 0.9, b + 0.18, z(h + 0.1), C.grey); }
  } else if (k === 'pins') {
    const n = p.ref === 'GPIO' ? 20 : 6, rows = p.ref === 'GPIO' ? 2 : 1;
    S.box(x0, y0, z(0), x1, y1, z(2.4), C.black);
    for (let r = 0; r < rows; r++) for (let i = 0; i < n; i++) { const a = x + (i - (n - 1) / 2) * 2.54, b = y + (r - (rows - 1) / 2) * 2.54; S.box(a - 0.32, b - 0.32, z(2.4), a + 0.32, b + 0.32, z(h), C.gold); }
  } else if (k === 'socket') {
    S.box(x0, y0, z(0), x1, y1, z(h), C.black);
    for (let r = 0; r < 2; r++) for (let i = 0; i < 20; i++) { const a = x + (i - 9.5) * 2.54, b = y + (r - 0.5) * 2.54; S.box(a - 0.5, b - 0.5, z(h), a + 0.5, b + 0.5, z(h + 0.03), C.gold); }
  } else if (k === 'port') {
    S.box(x0, y0, z(0), x1, y1, z(h), C.silver, 0.5);
    const out = y < 0 ? y0 : y1, q = y < 0 ? -0.2 : 0.2; S.box(x0 + 0.9, out, z(0.8), x1 - 0.9, out + q, z(h - 0.8), C.black);
  } else S.box(x0, y0, z(0), x1, y1, z(h), C.grey, 0.2);
}

/** A part of the duck that is not on a board. */
function item(S, i) {
  const [x0, y0, z0, x1, y1, z1] = i.box, X = (x0 + x1) / 2, Y = (y0 + y1) / 2;
  if (i.kind === 'servo') { S.box(x0, y0, z0, x1, y1, z1, C.servo, 1.5); S.box(x0 + 3, y0 + 3, z1, x1 - 3, y1 - 3, z1 + 0.3, C.grey); }
  else if (i.kind === 'battery') { for (const s of [-1, 1]) { S.disc(X, Y + s * 9.6, z0, z1 - 2, 9.2, C.cell, 30); S.disc(X, Y + s * 9.6, z1 - 2, z1, 5, C.silver); } }
  else if (i.kind === 'switch') { S.box(x0, y0, z0, x1, y1, z1, C.black, 0.8); S.box(X - 3, y0 + 2, z1, X + 3, Y, z1 + 2.5, C.red, 0.6); S.box(X - 3, Y, z1, X + 3, y1 - 2, z1 + 1, C.red, 0.4); }
  else if (i.kind === 'fuse') { S.box(x0 + 1, y0 + 4, z0 + 1, x1 - 1, y1 - 4, z1, [0.82, 0.6, 0.22], 0.8); S.box(x0 + 2, y0, z0 + 2, x1 - 2, y0 + 4, z1 - 2, C.silver); S.box(x0 + 2, y1 - 4, z0 + 2, x1 - 2, y1, z1 - 2, C.silver); }
  else if (i.kind === 'speaker') { S.box(x0, y0, z0, x1, y1, z1 - 2, C.black, 1); S.disc(X, Y, z1 - 2, z1, 12, C.grey, 30); S.disc(X, Y, z1, z1 + 0.5, 5, C.black); }
  else S.box(x0, y0, z0, x1, y1, z1, C.sole, 2);
}

/** The face of a board as a picture: copper, holes, pads and print. `lit`: net number to colour. */
function paint(b, side, lit) {
  const k = b.tracks ? 26 : 16, c = document.createElement('canvas');
  c.width = Math.round(b.w * k); c.height = Math.round(b.h * k);
  const g = c.getContext('2d'), X = (x) => (x + b.w / 2) * k, Y = (y) => (b.h / 2 - y) * k, any = lit && Object.keys(lit).length;
  const mask = b.color || MASK;
  g.fillStyle = mask; g.fillRect(0, 0, c.width, c.height);
  g.lineCap = 'round';
  for (const pass of [0, 1]) for (const [s, x0, y0, x1, y1, w, net] of b.tracks || []) {
    if (s !== side || !!lit?.[net] !== !!pass) continue;
    g.strokeStyle = pass ? lit[net] : any ? 'rgba(255,255,255,0.05)' : 'rgba(160,255,215,0.17)'; g.lineWidth = Math.max(w, pass ? 0.3 : 0) * k;
    g.beginPath(); g.moveTo(X(x0), Y(y0)); g.lineTo(X(x1), Y(y1)); g.stroke();
  }
  const dot = (x, y, r, f) => { g.fillStyle = f; g.beginPath(); g.arc(X(x), Y(y), r * k, 0, 7); g.fill(); };
  for (const [x, y, net] of b.vias || []) { dot(x, y, 0.3, lit?.[net] || (any ? '#33493f' : '#4c8f74')); dot(x, y, 0.13, '#0a0f0d'); }
  for (const [x, y, d] of b.holes || []) { if (d > 1.5) dot(x, y, d / 2 + 0.9, '#c9a95a'); dot(x, y, d / 2, '#0b0b0a'); }
  for (const p of b.parts) for (const [, x, y, w, h, round, net, hole] of p.pads || []) {
    if (!hole && p.side !== side) continue;
    g.fillStyle = lit?.[net] || (any ? '#5d5a50' : '#cfc49c');
    if (round) { g.beginPath(); g.arc(X(x), Y(y), (Math.max(w, h) / 2) * k, 0, 7); g.fill(); } else g.fillRect(X(x - w / 2), Y(y + h / 2), w * k, h * k);
    if (hole) dot(x, y, hole / 2, '#0b0b0a');
  }
  g.fillStyle = any ? 'rgba(235,235,225,0.35)' : 'rgba(240,240,232,0.92)'; g.textAlign = 'center'; g.textBaseline = 'middle';
  if (side === 1) for (const [t, x, y] of b.text || []) { const L = t.split('\n'), z = L.length > 1 ? 1.05 : 1.15; g.font = `600 ${z * k}px 'Space Mono', monospace`; L.forEach((l, i) => g.fillText(l, X(x), Y(y) + (i - (L.length - 1) / 2) * z * 1.2 * k)); }
  if (side === 1 && !b.tracks) { g.font = `600 ${1.1 * k}px 'Space Mono', monospace`; for (const p of b.parts) if (!p.side && /^(J|CN|U|F)\d/.test(p.ref)) g.fillText(p.ref, X(p.x), Y(Math.min(b.h / 2 - 1, p.y + p.d / 2 + 0.9))); }
  return c;
}

/** The outline of a board: a rectangle with round corners. */
function outline(b) {
  const r = b.r || 0.5, o = [];
  for (const [sx, sy, a0] of [[1, 1, 0], [-1, 1, 90], [-1, -1, 180], [1, -1, 270]]) for (let i = 0; i <= 5; i++) { const a = ((a0 + i * 18) * Math.PI) / 180; o.push([sx * (b.w / 2 - r) + r * Math.cos(a), sy * (b.h / 2 - r) + r * Math.sin(a)]); }
  return o;
}

const point = (m, p) => [0, 1, 2].map((i) => m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2] + m[12 + i]);
const turn = (m, p) => [0, 1, 2].map((i) => m[i] * p[0] + m[4 + i] * p[1] + m[8 + i] * p[2]);
const place = (at, x, y) => { const z = cross(x, y); return new Float32Array([...x, 0, ...y, 0, ...z, 0, ...at, 1]); };

/**
 * data: duck.json, with the HAT from hat.json as boards.hat. Parts are called 'hat/J13', or 'battery'.
 * on: { pick(id), hover(id, x, y) }. Returns null where there is no WebGL 2.
 */
export function boardView(canvas, data, on = {}) {
  const gl = canvas.getContext('webgl2', { antialias: true });
  if (!gl) return null;
  const prog = gl.createProgram();
  for (const [t, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
    const s = gl.createShader(t);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog, s);
  }
  ['p', 'n', 'c', 'uv', 'k'].forEach((a, i) => gl.bindAttribLocation(prog, i, a));
  gl.linkProgram(prog); gl.useProgram(prog);
  const u = Object.fromEntries(['vp', 'm', 'eye', 'tex', 'pic', 'faint', 'tint'].map((n) => [n, gl.getUniformLocation(prog, n)]));
  const load = (S) => {
    const vao = gl.createVertexArray(), vb = gl.createBuffer(), kb = gl.createBuffer(), n = S.v.length / 9;
    gl.bindVertexArray(vao);
    gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(S.v), gl.STATIC_DRAW);
    for (let i = 0; i < 3; i++) { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, 3, gl.FLOAT, false, 36, i * 12); }
    gl.bindBuffer(gl.ARRAY_BUFFER, kb); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(n).fill(1), gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(4); gl.vertexAttribPointer(4, 1, gl.FLOAT, false, 0, 0);
    return { vao, vb, kb, n, parts: S.parts, free() { gl.deleteVertexArray(vao); gl.deleteBuffer(vb); gl.deleteBuffer(kb); } };
  };

  // --- the solids ---
  const groups = {}, where = {}; // where: part -> { group, at (top centre, in the group), min, max }
  const note = (g, parts) => parts.forEach((p) => { where[p.id] = { group: g, min: p.min, max: p.max, at: [(p.min[0] + p.max[0]) / 2, (p.min[1] + p.max[1]) / 2, (p.min[2] + p.max[2]) / 2] }; });
  for (const [name, b] of Object.entries(data.boards)) {
    const S = new Solid(), O = outline(b), edge = rgb('#8c8a4e');
    S.part(`${name}/`);
    O.forEach((a, i) => { const q = O[(i + 1) % O.length]; S.quad([...a, 0], [...q, 0], [...q, b.t], [...a, b.t], edge); });
    for (const p of b.parts) {
      if (p.box) { const [x0, y0, x1, y1, h] = p.box, [ox, oy] = b.origin; Object.assign(p, { x: (x0 + x1) / 2 - ox, y: (y0 + y1) / 2 - oy, w: x1 - x0, d: y1 - y0, h }); }
      if (p.fit === false) continue;
      S.part(`${name}/${p.ref}`);
      if (kindOf(p) === 'pad') S.box(p.x - p.w / 2, p.y - p.d / 2, p.side < 0 ? 0 : b.t, p.x + p.w / 2, p.y + p.d / 2, p.side < 0 ? -0.05 : b.t + 0.05, C.gold);
      part(S, p, p.side < 0 ? 0 : b.t, p.side < 0 ? -1 : 1);
    }
    const g = (groups[name] = load(S)), faces = [1, -1].map((side) => {
      const v = [], z = side > 0 ? b.t + 0.005 : -0.005, one = ([x, y]) => v.push(x, y, z, 0, 0, side, x / b.w + 0.5, 0.5 - y / b.h);
      for (let i = 1; i + 1 < O.length; i++) [O[0], O[i], O[i + 1]].forEach(one);
      const vao = gl.createVertexArray(); gl.bindVertexArray(vao); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
      [[0, 3, 0], [1, 3, 12], [3, 2, 24]].forEach(([i, n, o]) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 32, o); });
      const tex = gl.createTexture(); gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      return { side, vao, n: v.length / 8, tex };
    });
    g.board = b; g.faces = faces;
    g.print = (lit) => faces.forEach((f) => { gl.bindTexture(gl.TEXTURE_2D, f.tex); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, paint(b, f.side, lit)); gl.generateMipmap(gl.TEXTURE_2D); });
    g.print(null);
    note(name, S.parts);
  }
  { const S = new Solid(); for (const i of data.duck.items) { S.part(i.id); item(S, i); } groups.duck = load(S); note('duck', S.parts); }
  const servos = new Set(data.duck.items.filter((i) => i.kind === 'servo').map((i) => i.id));
  const nets = data.boards.hat?.nets || [];

  // --- what is shown, and where ---
  const ONE = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  let view = 'duck', apart = 0, at = {}, way = null, sel = null, colours = {}, cables = null;
  const SHOW = { duck: ['duck', 'hub', 'imu', 'hat', 'radxa', 'camera', 'tof'], head: ['hat', 'radxa'], imu: ['imu'], hub: ['hub'], eyes: ['camera', 'tof'] };
  const cam = { around: -0.9, above: 0.5, away: 430, to: [0, 0, 20] }, want = { ...cam, to: [...cam.to] };
  const LOOK = { duck: [-2.35, 0.3, 470, [-2, 0, 22]], head: [-1.9, 0.75, 104, [0, 0, 2]], imu: [-1.9, 0.9, 62, [0, 0, 2]], hub: [-1.9, 0.8, 62, [0, 0, 3]], eyes: [-1.8, 0.9, 80, [0, 0, 0]] };
  const settle = () => {
    at = {};
    if (view === 'duck') {
      for (const [n, p] of Object.entries(data.duck.places)) at[n] = place(p.at.map((v, i) => v + p.pull[i] * apart), p.x, p.y);
      at.duck = ONE;
      const S = new Solid();
      for (const [a, b, kind] of data.duck.cables) cable(S, a, b, kind);
      cables?.free(); cables = load(S);
    } else if (view === 'head') {
      const gap = 11 + 24 * apart;
      at.hat = place([0, 0, gap / 2], [1, 0, 0], [0, 1, 0]);
      at.radxa = place([0, -0.45, -gap / 2 - data.boards.radxa.t], [1, 0, 0], [0, 1, 0]);
    } else if (view === 'eyes') { at.camera = place([-12, 0, 0], [1, 0, 0], [0, 1, 0]); at.tof = place([14, 0, 0], [1, 0, 0], [0, 1, 0]); } else at[view] = ONE;
    marks();
  };
  /** Where a cable leaves a part, and its direction there. */
  const plug = (id, far) => {
    const w = where[id], m = at[w.group];
    if (w.group !== 'duck') { const top = id.startsWith('camera/FFC') ? w.min[2] : w.max[2]; return [point(m, [w.at[0], w.at[1], top]), turn(m, [0, 0, top === w.min[2] ? -1 : 1])]; }
    // Servos have their plugs on the back; take the face that looks at the other end.
    const d = sub(far, w.at), e = d.map((v, i) => Math.abs(v) / (w.max[i] - w.min[i])), i = e.indexOf(Math.max(...e)), n = [0, 0, 0];
    n[i] = Math.sign(d[i]) || 1;
    const p = [...w.at]; p[i] = n[i] > 0 ? w.max[i] : w.min[i];
    return [p, n];
  };
  const middle = (id) => point(at[where[id].group], where[id].at);
  function cable(S, a, b, kind) {
    const [p, pn] = plug(a, middle(b)), [q, qn] = plug(b, middle(a)), names = data.duck.strands[kind], far = Math.hypot(...sub(q, p)), r = kind === 'plus' || kind === 'minus' ? 1.3 : 0.75, k = Math.min(30, 5 + far * 0.4);
    const sideways = unit(cross(sub(q, p).map((v) => v + 1e-3), [0.3, 0.2, 1]));
    names.forEach((n, i) => {
      S.part(`cable:${a}:${b}:${n}`);
      const o = sideways.map((v) => v * (i - (names.length - 1) / 2) * r * 2.1), pts = [];
      for (let s = 0; s <= 22; s++) {
        const t = s / 22, c = [(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t * t * (1 - t), t ** 3];
        pts.push([0, 1, 2].map((j) => c[0] * p[j] + c[1] * (p[j] + pn[j] * k) + c[2] * (q[j] + qn[j] * k) + c[3] * q[j] + o[j]));
      }
      S.tube(pts, kind === 'ribbon' ? 0.35 : r, STRAND[n], kind === 'ribbon' ? 20 : 1);
    });
  }

  // --- what is lit ---
  const inWay = (id) => {
    const w = data.ways[way];
    if (id.startsWith('cable:')) return id.endsWith(`:${way}`);
    const [b, r] = id.split('/');
    if (b === 'hat') { const p = data.boards.hat.parts.find((x) => x.ref === r); return !!p?.pads?.some((q) => w.nets.includes(nets[q[6]])); }
    return !!w.parts?.some((x) => x === id || (x === 'servos' && servos.has(id)) || (x.endsWith('/*') && x.slice(0, -1) === `${b}/`));
  };
  function marks() {
    for (const g of [...Object.values(groups), cables]) {
      if (!g) continue;
      const k = new Float32Array(g.n);
      for (const p of g.parts) k.fill(p.id === sel ? 2 : way && !inWay(p.id) ? 0 : 1, p.from, p.from + p.n);
      gl.bindBuffer(gl.ARRAY_BUFFER, g.kb); gl.bufferData(gl.ARRAY_BUFFER, k, gl.DYNAMIC_DRAW);
    }
  }
  const light = () => {
    const lit = way ? Object.fromEntries(data.ways[way].nets.map((n) => [nets.indexOf(n), data.ways[way].color]).filter(([i]) => i > 0)) : null;
    groups.hat?.print(lit);
    marks();
  };

  // --- drawing ---
  let frame = 0, eye = [0, 0, 1], vp = ONE, dirty = 3;
  const labels = new Map();
  const draw = () => {
    frame = requestAnimationFrame(draw);
    const ratio = Math.min(devicePixelRatio, 2), wide = Math.round(canvas.clientWidth * ratio), high = Math.round(canvas.clientHeight * ratio);
    if (!wide || !high) return;
    if (canvas.width !== wide || canvas.height !== high) { canvas.width = wide; canvas.height = high; dirty = 3; }
    let gone = 0;
    for (const k of ['around', 'above', 'away']) { const d = want[k] - cam[k]; cam[k] += d * 0.2; gone += Math.abs(d) / (k === 'away' ? want.away : 1); }
    cam.to = cam.to.map((v, i) => { const d = want.to[i] - v; gone += Math.abs(d) / want.away; return v + d * 0.2; });
    if (gone > 2e-4) dirty = 2;
    if (dirty <= 0) return;
    dirty--;
    const { around, above, to } = cam, away = cam.away * Math.max(1, 1.35 / (wide / high));
    eye = [to[0] + away * Math.cos(above) * Math.cos(around), to[1] + away * Math.cos(above) * Math.sin(around), to[2] + away * Math.sin(above)];
    vp = camera(eye, to, wide / high, away * 0.05, away * 6);
    gl.viewport(0, 0, wide, high);
    gl.clearColor(0.055, 0.055, 0.052, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.uniformMatrix4fv(u.vp, false, vp); gl.uniform3fv(u.eye, eye); gl.uniform1i(u.tex, 0);
    const solids = (faint) => {
      gl.uniform1i(u.pic, 0); gl.uniform1i(u.faint, faint);
      for (const [g, m] of [...SHOW[view].map((n) => [groups[n], at[n]]), ...(view === 'duck' && cables ? [[cables, ONE]] : [])]) { gl.uniformMatrix4fv(u.m, false, m); gl.bindVertexArray(g.vao); gl.drawArrays(gl.TRIANGLES, 0, g.n); }
    };
    solids(0);
    gl.uniform1i(u.pic, 1);
    for (const n of SHOW[view]) for (const f of groups[n].faces || []) {
      gl.uniformMatrix4fv(u.m, false, at[n]); gl.bindTexture(gl.TEXTURE_2D, f.tex); gl.bindVertexArray(f.vao);
      gl.vertexAttrib1f(4, way && n !== 'hat' ? 0 : 1); gl.drawArrays(gl.TRIANGLES, 0, f.n);
    }
    if (way) { // what does not belong to the chosen wire, as a faint shape
      gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      solids(1);
      gl.depthMask(true); gl.disable(gl.BLEND);
      if (view === 'duck' && cables) { // its cables in its own colour, in front of everything
        gl.clear(gl.DEPTH_BUFFER_BIT); gl.uniform1i(u.faint, 0); gl.uniform4f(u.tint, ...rgb(data.ways[way].color), 0.85);
        gl.uniformMatrix4fv(u.m, false, ONE); gl.bindVertexArray(cables.vao); gl.drawArrays(gl.TRIANGLES, 0, cables.n);
        gl.uniform4f(u.tint, 0, 0, 0, 0);
      }
    }
    const taken = [];
    for (const [id, el] of labels) {
      const w = where[id], shown = w && SHOW[view].includes(w.group);
      const s = shown && screen(id.endsWith('/') ? [0, 0, 0] : w.at, at[w.group]), W = el.textContent.length * 7 + 14;
      // No label on top of another, and none for the far side of a board.
      const ok = s && s[0] > W / 2 && s[1] > 12 && s[0] < canvas.clientWidth - W / 2 && s[1] < canvas.clientHeight - 8 && (id === sel || facing(id)) && !taken.some((t) => Math.abs(t[0] - s[0]) < (t[2] + W) / 2 && Math.abs(t[1] - s[1]) < 21);
      if (ok) taken.push([s[0], s[1], W]);
      el.style.display = ok ? 'block' : 'none';
      if (ok) el.style.transform = `translate(-50%, -130%) translate(${s[0].toFixed(1)}px, ${s[1].toFixed(1)}px)`;
    }
  };
  const screen = (p, m) => { const [x, y, z] = point(m, p), q = [0, 1, 3].map((i) => vp[i] * x + vp[4 + i] * y + vp[8 + i] * z + vp[12 + i]); return q[2] > 0 ? [(q[0] / q[2] / 2 + 0.5) * canvas.clientWidth, (0.5 - q[1] / q[2] / 2) * canvas.clientHeight] : null; };
  const facing = (id) => { const [b, r] = id.split('/'), B = data.boards[b]; if (!r || !B || view === 'duck') return true; const s = B.parts.find((x) => x.ref === r)?.side < 0 ? -1 : 1, n = turn(at[b], [0, 0, s]), d = sub(eye, middle(id)); return n[0] * d[0] + n[1] * d[1] + n[2] * d[2] > 0; };

  /** The part under the pointer: the nearest box that the line of sight goes through. */
  const under = (e) => {
    const r = canvas.getBoundingClientRect(), nx = ((e.clientX - r.left) / r.width) * 2 - 1, ny = 1 - ((e.clientY - r.top) / r.height) * 2, k = Math.tan(0.35);
    const f = unit(sub(cam.to, eye)), s = unit(cross(f, [0, 0, 1])), v = cross(s, f), dir = f.map((a, i) => a + s[i] * nx * k * (r.width / r.height) + v[i] * ny * k);
    let best = null, near = 1e9;
    for (const n of SHOW[view]) {
      const m = at[n], d = sub(eye, [m[12], m[13], m[14]]), back = (q) => [0, 4, 8].map((c) => q[0] * m[c] + q[1] * m[c + 1] + q[2] * m[c + 2]), o = back(d), l = back(dir);
      for (const p of groups[n].parts) {
        let t0 = 0, t1 = 1e9;
        for (let i = 0; i < 3; i++) { const a = (p.min[i] - 0.15 - o[i]) / l[i], b = (p.max[i] + 0.15 - o[i]) / l[i]; t0 = Math.max(t0, Math.min(a, b)); t1 = Math.min(t1, Math.max(a, b)); }
        if (t0 < t1 && t0 < near) { near = t0; best = p.id; }
      }
    }
    return best;
  };
  const held = { id: null, x: 0, y: 0, far: 0, pan: false };
  const fingers = new Map();
  let pinch = 0;
  const ear = {
    pointerdown(e) { fingers.set(e.pointerId, [e.clientX, e.clientY]); canvas.setPointerCapture(e.pointerId); Object.assign(held, { id: e.pointerId, x: e.clientX, y: e.clientY, far: 0, pan: e.button === 2 || e.shiftKey }); pinch = 0; },
    pointermove(e) {
      if (!fingers.has(e.pointerId)) { if (e.pointerType === 'mouse') on.hover?.(under(e), e.offsetX, e.offsetY); return; }
      fingers.set(e.pointerId, [e.clientX, e.clientY]);
      if (fingers.size === 2) { const [a, b] = [...fingers.values()], l = Math.hypot(a[0] - b[0], a[1] - b[1]); if (pinch) want.away = clamp(want.away * pinch / l); pinch = l; held.far = 99; return; }
      const dx = e.clientX - held.x, dy = e.clientY - held.y;
      held.x = e.clientX; held.y = e.clientY; held.far += Math.abs(dx) + Math.abs(dy);
      if (held.pan) {
        const f = unit(sub(cam.to, eye)), s = unit(cross(f, [0, 0, 1])), v = cross(s, f), k = (2 * Math.tan(0.35) * cam.away) / canvas.clientHeight;
        want.to = want.to.map((a, i) => a - s[i] * dx * k + v[i] * dy * k);
      } else { want.around -= dx * 0.008; want.above = Math.min(1.54, Math.max(-1.54, want.above + dy * 0.007)); }
    },
    pointerup(e) { fingers.delete(e.pointerId); if (held.id === e.pointerId && held.far < 6 && e.button === 0) on.pick?.(under(e)); held.id = null; },
    pointercancel(e) { fingers.delete(e.pointerId); held.id = null; },
    pointerleave() { on.hover?.(null); },
    wheel(e) { e.preventDefault(); want.away = clamp(want.away * Math.exp(e.deltaY * 0.0012)); },
    contextmenu(e) { e.preventDefault(); },
  };
  const clamp = (v) => Math.min(900, Math.max(12, v));
  for (const [k, f] of Object.entries(ear)) canvas.addEventListener(k, f, { passive: false });
  const look = (v) => { const [a, b, c, t] = LOOK[v]; Object.assign(want, { around: a, above: b, away: c, to: [...t] }); };
  look(view); Object.assign(cam, want, { to: [...want.to] }); settle();
  frame = requestAnimationFrame(draw);

  return {
    parts: () => Object.keys(where),
    show(v, pulled) { const fresh = v !== view; view = v; apart = pulled; settle(); if (fresh) { look(v); Object.assign(cam, want, { to: [...want.to] }); } dirty = 3; },
    way(w) { way = w; light(); dirty = 3; },
    /** Choose a part; `go` also turns to it. */
    select(id, go) {
      sel = id && where[id] ? id : null; marks(); dirty = 3;
      if (!sel || !go) return;
      const w = where[sel], size = Math.hypot(...sub(w.max, w.min)), B = data.boards[w.group];
      want.to = middle(sel); want.away = clamp(Math.max(view === 'duck' ? 150 : 34, size * 5));
      if (view !== 'duck' && B) { const s = B.parts.find((x) => `${w.group}/${x.ref}` === sel)?.side < 0 ? -1 : 1; want.above = s * Math.max(0.7, Math.abs(want.above)); }
    },
    flip() { want.above = -want.above; },
    reset() { look(view); },
    /** Colours for parts of the duck, such as its servos by heat: { id: [r, g, b] }. */
    paint(c) {
      const g = groups.duck;
      const key = JSON.stringify(c);
      if (key === colours.key) return;
      colours = { key };
      gl.bindBuffer(gl.ARRAY_BUFFER, g.vb);
      const S = new Solid();
      for (const i of data.duck.items) { S.part(i.id); item(S, i); }
      for (const p of S.parts) if (c[p.id]) for (let i = p.from; i < p.from + p.n; i++) S.v.splice(i * 9 + 6, 3, ...c[p.id]);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(S.v), gl.STATIC_DRAW);
      dirty = 3;
    },
    /** Text over parts: a Map of part to element. */
    labels(m) { labels.clear(); for (const [k, v] of m) labels.set(k, v); dirty = 3; },
    close() { cancelAnimationFrame(frame); for (const [k, f] of Object.entries(ear)) canvas.removeEventListener(k, f); gl.getExtension('WEBGL_lose_context')?.loseContext(); },
  };
}
