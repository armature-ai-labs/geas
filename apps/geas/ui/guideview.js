// SPDX-License-Identifier: Apache-2.0
// Our own sketch of a microDuck for the building guide: plain boxes and discs, placed by eye. Not the CAD, and not
// drawn from it: the real 3D model belongs to its authors and is not part of Geas (see the guide's credit).
// Millimetres, x forward, y to the duck's left, z up. Each part also has the way it comes off.
import { duckView } from './duckview.js';

const PARTS = {};
const box = (id, at, size, out) => (PARTS[id] ||= []).push({ at, size, out });
const disc = (id, at, r, h, axis, out) => (PARTS[id] ||= []).push({ at, r, h, axis, out });
const both = (f) => { f(1, 20); f(-1, 10); };

both((s, id) => {
  box(`s${id + 4}`, [0, s * 34, 36], [30, 20, 22], [0, -s * 30, 0]);
  box('shins', [-2, s * 49, 60], [15, 5, 58], [0, s * 44, 0]);
  disc(`b${id + 3}`, [-4, s * 45.5, 84], 11, 3, 1, [0, s * 20, 0]);
  box(`s${id + 3}`, [-4, s * 34, 84], [30, 20, 22], [0, s * 34, 0]);
  box('thigh-plates', [-2, s * 22.5, 104], [32, 2, 64], [0, -s * 14, 0]);
  box(`s${id + 2}`, [2, s * 34, 122], [30, 20, 22], [0, s * 34, 0]);
  disc(`b${id + 2}`, [2, s * 45.5, 122], 11, 3, 1, [0, s * 20, 0]);
  box('hip-arms', [12, s * 49, 123], [36, 4, 20], [0, s * 44, 0]);
  box('hip-arms', [29, s * 35, 132], [4, 30, 26], [0, s * 44, 0]);
  box(`s${id + 1}`, [4, s * 18, 146], [32, 22, 20], [40, 0, 0]);
  box('roll-plates', [21.5, s * 18, 146], [3, 24, 30], [62, 0, 0]);
  disc(`b${id + 1}`, [25, s * 20, 146], 10, 4, 0, [30, 0, 0]);
  box('yaw-brackets', [-14.5, s * 18, 146], [4, 24, 24], [0, 0, -42]);
  box('yaw-brackets', [2, s * 18, 159], [36, 24, 3], [0, 0, -42]);
  disc(`b${id}`, [0, s * 18, 162], 10, 3, 2, [0, 0, -20]);
  box(`s${id}`, [0, s * 18, 182], [22, 20, 30], [0, 0, 46]);
  box('ankles', [0, s * 48, 34], [26, 3, 24], [0, 0, -26]);
  box('ankles', [0, s * 21, 34], [26, 3, 24], [0, 0, -26]);
  box('ankles', [0, s * 34.5, 19], [30, 30, 5], [0, 0, -26]);
  box('feet', [6, s * 35, 12], [54, 38, 9], [30, 0, 0]);
  box('soles', [6, s * 35, 3.5], [57, 41, 7], [66, 0, 0]);
  box('covers', [0, s * 55, 104], [46, 4, 62], [0, s * 46, 0]);
  box('neck-plates', [8, s * 19, 244], [14, 3, 36], [0, s * 26, 0]);
  box('shells', [0, s * 45, 190], [80, 4, 58], [0, s * 52, 0]);
  box('shells', [39, s * 22, 186], [4, 42, 50], [0, s * 52, 0]);
  box('head-bottom', [6, s * 45, 285], [112, 3, 15], [0, 0, -30]);
  box('jaw', [22, s * 49, 281], [54, 3, 13], [52, 0, 0]);
  box('head-top', [4, s * 47, 315], [118, 3, 34], [0, 0, 62]);
});
box('trunk-plate', [0, 0, 165.5], [38, 60, 4], [0, 0, -40]);
box('holder', [-24, 0, 194], [5, 54, 82], [-44, 0, 0]);
box('imu', [-20, 0, 206], [2, 24, 22], [-20, 0, 0]);
box('contact', [-31, 0, 160], [9, 34, 6], [-30, 0, -14]);
box('switchboard', [6, 0, 184], [24, 5, 20], [52, 0, 0]);
box('hub', [6, 0, 205], [34, 36, 3], [0, 0, 32]);
box('fuse', [-10, 20, 211], [12, 5, 8], [-10, 46, 10]);
box('slide', [12, -41, 196], [9, 4, 5], [0, -24, 0]);
box('rocker', [12, -41, 196], [15, 8, 11], [0, -40, 0]);
box('xt30', [-8, -18, 213], [17, 9, 8], [0, -40, 18]);
box('s30', [8, 0, 230], [22, 34, 20], [0, 0, 0]);
box('s31', [8, 0, 257], [22, 34, 20], [0, 0, 20]);
box('neck-bracket', [8, 0, 270], [18, 36, 4], [0, 0, -22]);
disc('neck-bracket', [8, 0, 274], 9, 5, 2, [0, 0, -22]);
box('s32', [8, 0, 291], [30, 22, 20], [0, 0, 34]);
box('turn', [-10, 0, 291], [4, 34, 22], [-18, 0, 20]);
box('s33', [-26, 0, 291], [26, 22, 22], [-50, 0, 20]);
box('s34', [4, 27, 289], [26, 20, 22], [0, 30, 30]);
box('head-bottom', [6, 0, 278], [112, 90, 2], [0, 0, -30]);
box('frame', [-2, 0, 304], [54, 74, 3], [0, 0, 50]);
box('jaw', [44, 0, 273], [56, 92, 4], [52, 0, 0]);
box('lip', [66, 0, 281], [8, 86, 4], [34, 0, 0]);
box('face', [56, 0, 304], [3, 86, 42], [26, 0, 0]);
disc('camera', [52, 0, 308], 8, 8, 0, [0, 0, 0]);
disc('eye', [60, 0, 308], 15, 5, 0, [56, 0, 0]);
box('tof', [53, 26, 308], [3, 14, 10], [0, 0, 0]);
box('radxa', [46, 0, 304], [3, 66, 30], [-12, 0, 0]);
box('hat', [38, 0, 304], [3, 66, 30], [-34, 0, 0]);
box('fan', [31, 0, 304], [6, 25, 25], [-58, 0, 0]);
box('speaker', [-24, 0, 311], [34, 25, 7], [0, 0, 34]);
box('head-top', [4, 0, 332], [118, 97, 3], [0, 0, 62]);
box('head-top', [-54, 0, 315], [3, 92, 34], [0, 0, 62]);

const mesh = (p) => {
  const v = [], f = [];
  if (p.size) {
    for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) v.push(x * p.size[0] * 5, y * p.size[1] * 5, z * p.size[2] * 5);
    f.push(0, 1, 3, 0, 3, 2, 4, 6, 7, 4, 7, 5, 0, 4, 5, 0, 5, 1, 2, 3, 7, 2, 7, 6, 0, 2, 6, 0, 6, 4, 1, 5, 7, 1, 7, 3);
  } else {
    const N = 28, put = (a, b, c) => { const q = [0, 0, 0]; q[p.axis] = a; q[(p.axis + 1) % 3] = b; q[(p.axis + 2) % 3] = c; v.push(...q); };
    for (let i = 0; i < N; i++) for (const s of [-1, 1]) put(s * p.h * 5, p.r * 10 * Math.cos((i * 2 * Math.PI) / N), p.r * 10 * Math.sin((i * 2 * Math.PI) / N));
    put(-p.h * 5, 0, 0); put(p.h * 5, 0, 0);
    for (let i = 0; i < N; i++) { const a = 2 * i, b = 2 * ((i + 1) % N); f.push(a, b, b + 1, a, b + 1, a + 1, a, 2 * N, b, a + 1, b + 1, 2 * N + 1); }
  }
  return { v, f };
};
const NEW = [0.88, 0.44, 0.23], HERE = [0.86, 0.69, 0.42], OLD = [0.46, 0.46, 0.43];

/** The parts on show at a step: those of earlier steps, and what is new in this one. */
export function onShow(steps, n) {
  const before = new Set(steps.filter((s) => s.n < n).flatMap((s) => s.show || []));
  const now = steps.find((s) => s.n === n)?.show || [];
  const all = now.includes('all');
  return { before, now: new Set(all ? [] : now), fresh: new Set(all ? [] : now.filter((id) => !before.has(id))) };
}

/** Returns { show(steps, n, apart), close() }, or null without WebGL 2. `apart` from 0 to 1. */
export function guideView(canvas) {
  const list = Object.entries(PARTS).flatMap(([id, ps]) => ps.map((p) => ({ ...p, id, rgb: [...OLD] })));
  const view = duckView(canvas, {
    meshes: list.map(mesh),
    pieces: list.map((p, i) => ({ mesh: i, body: i + 2, pos: [0, 0, 0], quat: [1, 0, 0, 0], rgb: p.rgb })),
  }, { at: 0.17, away: 0.56, around: 0.75, above: 0.3 });
  if (!view) return null;
  return {
    show(steps, n, apart) {
      const on = onShow(steps, n);
      const poses = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0];
      for (const p of list) {
        const seen = on.before.has(p.id) || on.now.has(p.id);
        const k = on.fresh.has(p.id) ? apart : 0;
        p.rgb.splice(0, 3, ...(on.fresh.has(p.id) ? NEW : on.now.has(p.id) ? HERE : OLD));
        // Out of sight, past the far end of the view, until its step comes.
        poses.push(...(seen ? p.at.map((x, i) => (x + p.out[i] * k) / 1000) : [0, 0, -500]), 1, 0, 0, 0);
      }
      view.pose({ poses });
    },
    close: view.close,
  };
}
