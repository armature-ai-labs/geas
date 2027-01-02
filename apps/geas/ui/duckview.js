// SPDX-License-Identifier: Apache-2.0
// Draws the simulated duck (WebGL 2, no library): its own meshes on a floor with a 10 cm grid, its start and its
// path. Metres, z up. Drag to look around, scroll to come closer.
const VS = `#version 300 es
uniform mat4 vp, m; in vec3 p; out vec3 w;
void main() { vec4 q = m * vec4(p, 1.0); w = q.xyz; gl_Position = vp * q; }`;
const FS = `#version 300 es
precision highp float; uniform vec3 rgb, eye, duck; uniform int kind; in vec3 w; out vec4 o;
float line(vec2 p, float s, float wide) { vec2 g = abs(fract(p / s - 0.5) - 0.5) * s / (fwidth(p) * wide); return 1.0 - min(min(g.x, g.y), 1.0); }
void main() {
  if (kind == 0) {
    vec3 n = normalize(cross(dFdx(w), dFdy(w)));
    float l = 0.42 + 0.5 * max(dot(n, normalize(vec3(0.4, -0.5, 1.0))), 0.0) + 0.18 * max(dot(n, normalize(eye - w)), 0.0);
    o = vec4(pow(rgb * l, vec3(0.9)), 1.0);
  } else if (kind == 1) {
    float far = length(w.xy - duck.xy), fade = exp(-far * 1.1);
    vec3 c = vec3(0.085, 0.085, 0.08);
    c += vec3(0.10) * line(w.xy, 0.1, 1.0) * fade + vec3(0.14) * line(w.xy, 0.5, 1.4) * fade;
    float ring = length(w.xy);
    c = mix(c, vec3(0.88, 0.44, 0.23), smoothstep(0.004, 0.002, abs(ring - 0.09)));
    c = mix(c, vec3(0.88, 0.44, 0.23), step(abs(w.y), 0.004) * step(0.1, w.x) * step(w.x, 0.14));
    c *= 1.0 - 0.6 * exp(-far * far * 260.0);
    o = vec4(mix(vec3(0.047, 0.047, 0.043), c, clamp(fade * 2.2, 0.0, 1.0)), 1.0);
  } else o = vec4(rgb, 1.0);
}`;

export const mul = (a, b) => { // column-major 4 x 4
  const o = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
  return o;
};
const rigid = (p, q) => {
  const [w, x, y, z] = q;
  return new Float32Array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y), 0, 2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x), 0,
    2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y), 0, p[0], p[1], p[2], 1]);
};
export const sub = (a, b) => a.map((v, i) => v - b[i]);
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };
export function camera(eye, at, aspect, n = 0.02, r = 30) {
  const f = unit(sub(at, eye)), s = unit(cross(f, [0, 0, 1])), u = cross(s, f);
  const view = new Float32Array([s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s, eye), -dot(u, eye), dot(f, eye), 1]);
  const k = 1 / Math.tan(0.35);
  return mul(new Float32Array([k / aspect, 0, 0, 0, 0, k, 0, 0, 0, 0, (r + n) / (n - r), -1, 0, 0, (2 * r * n) / (n - r), 0]), view);
}

/** Returns { pose(event), close() }, or null where there is no WebGL 2. `from`: where to look from at first. */
export function duckView(canvas, look, from = {}) {
  const gl = canvas.getContext('webgl2', { antialias: true });
  if (!gl) return null;
  const prog = gl.createProgram();
  for (const [t, src] of [[gl.VERTEX_SHADER, VS], [gl.FRAGMENT_SHADER, FS]]) {
    const s = gl.createShader(t);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    gl.attachShader(prog, s);
  }
  gl.bindAttribLocation(prog, 0, 'p');
  gl.linkProgram(prog); gl.useProgram(prog);
  const u = Object.fromEntries(['vp', 'm', 'rgb', 'eye', 'duck', 'kind'].map((n) => [n, gl.getUniformLocation(prog, n)]));
  const shape = (v, f) => {
    const vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const vb = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, v, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
    if (f) { gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, f, gl.STATIC_DRAW); }
    return { vao, vb, n: f ? f.length : 0 };
  };
  const meshes = look.meshes.map((m) => shape(Float32Array.from(m.v, (x) => x / 1e4), Uint32Array.from(m.f)));
  const pieces = look.pieces.map((p) => ({ ...p, m: rigid(p.pos, p.quat) }));
  const R = 12, floor = shape(new Float32Array([-R, -R, 0, R, -R, 0, R, R, 0, -R, R, 0]), new Uint32Array([0, 1, 2, 0, 2, 3]));
  const path = shape(new Float32Array(3), null);
  const ONE = rigid([0, 0, 0], [1, 0, 0, 0]);
  let prev = null, next = null, came = 0, trail = [], at = null, frame = 0;
  let { around = -2.3, above = 0.42, away = 0.95 } = from;
  const height = from.at ?? 0.12;

  const draw = (t) => {
    frame = requestAnimationFrame(draw);
    const wide = Math.round(canvas.clientWidth * devicePixelRatio), high = Math.round(canvas.clientHeight * devicePixelRatio);
    if (!wide || !high || !next) return;
    if (canvas.width !== wide || canvas.height !== high) { canvas.width = wide; canvas.height = high; }
    // Events come 25 times a second; move smoothly from the last to the newest.
    const k = Math.min(1, (t - came) / 40), now = next.map((v, i) => prev[i] + (v - prev[i]) * k);
    const body = (b) => {
      const q = now.slice(b * 7 + 3, b * 7 + 7), l = Math.hypot(...q) || 1;
      return rigid(now.slice(b * 7, b * 7 + 3), q.map((v) => v / l));
    };
    const duck = now.slice(7, 10);
    at = at ? at.map((v, i) => v + ([duck[0], duck[1], height][i] - v) * 0.08) : [duck[0], duck[1], height];
    const eye = [at[0] + away * Math.cos(above) * Math.cos(around), at[1] + away * Math.cos(above) * Math.sin(around), at[2] + away * Math.sin(above)];
    gl.viewport(0, 0, wide, high);
    gl.clearColor(0.047, 0.047, 0.043, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST);
    gl.uniformMatrix4fv(u.vp, false, camera(eye, at, wide / high));
    gl.uniform3fv(u.eye, eye); gl.uniform3fv(u.duck, duck);
    gl.uniform1i(u.kind, 1); gl.uniformMatrix4fv(u.m, false, ONE);
    gl.bindVertexArray(floor.vao); gl.drawElements(gl.TRIANGLES, 6, gl.UNSIGNED_INT, 0);
    if (trail.length > 1) {
      gl.uniform1i(u.kind, 2); gl.uniform3f(u.rgb, 0.85, 0.6, 0.31);
      gl.bindVertexArray(path.vao); gl.bindBuffer(gl.ARRAY_BUFFER, path.vb);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(trail.flat()), gl.DYNAMIC_DRAW);
      gl.drawArrays(gl.LINE_STRIP, 0, trail.length);
    }
    gl.uniform1i(u.kind, 0);
    const bodies = {};
    for (const p of pieces) {
      gl.uniformMatrix4fv(u.m, false, mul(bodies[p.body] ||= body(p.body), p.m));
      gl.uniform3fv(u.rgb, p.rgb);
      gl.bindVertexArray(meshes[p.mesh].vao); gl.drawElements(gl.TRIANGLES, meshes[p.mesh].n, gl.UNSIGNED_INT, 0);
    }
  };
  frame = requestAnimationFrame(draw);

  const held = { id: null, x: 0, y: 0 };
  const down = (e) => { held.id = e.pointerId; held.x = e.clientX; held.y = e.clientY; canvas.setPointerCapture(e.pointerId); };
  const move = (e) => {
    if (e.pointerId !== held.id) return;
    around -= (e.clientX - held.x) * 0.008;
    above = Math.min(1.5, Math.max(0.03, above + (e.clientY - held.y) * 0.006));
    held.x = e.clientX; held.y = e.clientY;
  };
  const up = () => { held.id = null; };
  const wheel = (e) => { e.preventDefault(); away = Math.min(4, Math.max(0.35, away * Math.exp(e.deltaY * 0.001))); };
  canvas.addEventListener('pointerdown', down); canvas.addEventListener('pointermove', move);
  canvas.addEventListener('pointerup', up); canvas.addEventListener('pointercancel', up);
  canvas.addEventListener('wheel', wheel, { passive: false });
  return {
    pose(e) {
      if (!e?.poses?.length) return;
      const jump = next && Math.hypot(e.poses[7] - next[7], e.poses[8] - next[8]) > 0.15;
      prev = next && !jump ? next : e.poses; next = e.poses; came = performance.now();
      if (jump) trail = [];
      const p = [next[7], next[8], 0.002], l = trail[trail.length - 1];
      if (!l || Math.hypot(p[0] - l[0], p[1] - l[1]) > 0.01) { trail.push(p); if (trail.length > 3000) trail.shift(); }
    },
    close() {
      cancelAnimationFrame(frame);
      canvas.removeEventListener('wheel', wheel);
    },
  };
}
