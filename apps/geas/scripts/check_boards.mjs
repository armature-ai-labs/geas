// Checks that the electronics page's data fits together: every part that a text, a cable, a wire colour or a list names
// exists, and the HAT's copper names real nets. Run: node apps/geas/scripts/check_boards.mjs
import { readFileSync } from 'node:fs';
const read = (n) => JSON.parse(readFileSync(new URL(`../ui/boards/${n}.json`, import.meta.url)));
const d = read('duck'), hat = read('hat'), bad = [];
d.boards.hat = hat;
const ids = new Set([...d.duck.items.map((i) => i.id), ...Object.entries(d.boards).flatMap(([b, x]) => x.parts.map((p) => `${b}/${p.ref}`))]);
const has = (id, by) => { if (!ids.has(id)) bad.push(`${by}: no part ${id}`); };
for (const [b, x] of Object.entries(d.about)) for (const r of Object.keys(x)) has(b === 'duck' ? r : `${b}/${r}`, 'about');
for (const [a, b, k] of d.duck.cables) { has(a, 'cable'); has(b, 'cable'); for (const w of d.duck.strands[k] || [`kind ${k}`]) if (!d.ways[w]) bad.push(`cable ${a} to ${b}: no wire ${w}`); }
for (const f of d.faults) for (const id of f.go) { has(id, f.t); const [b, r] = id.includes('/') ? id.split('/') : ['duck', id]; if (!d.about[b]?.[r]?.t) bad.push(`${f.t}: ${id} has no text`); }
for (const b of d.better) has(b.at, b.t);
for (const [k, w] of Object.entries(d.ways)) {
  for (const n of w.nets) if (!hat.nets.includes(n) && n !== 'DATA') bad.push(`${k}: no net ${n}`);
  for (const p of w.parts || []) if (p !== 'servos' && !p.endsWith('/*')) has(p, k);
}
for (const b of Object.keys(d.boards)) if (!d.duck.places[b]) bad.push(`${b}: no place in the duck`);
for (const t of hat.tracks) if (!hat.nets[t[6]]) { bad.push('a track without a net'); break; }
if (new Set(hat.parts.map((p) => p.ref)).size !== hat.parts.length) bad.push('two HAT parts with one name');
if (bad.length) { console.error(bad.join('\n')); process.exit(1); }
console.log(`${ids.size} parts on ${Object.keys(d.boards).length} boards and in the duck: all named right`);
