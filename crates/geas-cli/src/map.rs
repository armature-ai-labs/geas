// SPDX-License-Identifier: Apache-2.0
//! The map: which things are where. A model names the things in a picture and says where in the picture they are; that
//! is kept with the moment, and forgotten with it. Where they stand in the room is worked out from that, without a
//! model, each time it is asked: two directions towards one thing cross where it is.

use std::time::Instant;

use serde_json::{json, Value};

use crate::recall::{Store, R};

/// A new picture is read after this many metres, or this much of a turn (radians), or this many seconds on one spot.
/// If the place is not known, after a few seconds.
const STEP: f64 = 0.8;
const TURN: f64 = 0.5;
const STILL: f64 = 30.0;
const BLIND: f64 = 3.0;

/// One thing in one picture. The box is left, top, right, bottom, from 0 to 1000.
#[derive(Clone, Debug, PartialEq)]
pub struct Seen {
    pub name: String,
    pub colour: String,
    pub at: [f64; 4],
    pub n: u64,
}

pub const ASK: &str = "Which things are clearly visible in this picture, that a person may ask for later? The clearest first. Most pictures have 2 to 6; never more than 8, and stop as soon as you are not sure. If several of the same stand close together, give them one line, with a box around all of them, and how many you see. Leave out walls, floor, ceiling, lights, windows and shadows. Write one line for each and nothing else: what it is, its main colour, its box as [x1, y1, x2, y2] from 0 to 1000, and how many. Example:\nbicycle, green, [120, 340, 480, 910], 1";

/// The lines of the model that can be used.
pub fn lines(said: &str) -> Vec<Seen> {
    let mut all: Vec<Seen> = Vec::new();
    for l in said.lines() {
        let Some((what, rest)) = l.split_once('[') else { continue };
        let Some((at, n)) = rest.split_once(']') else { continue };
        let at: Vec<f64> = at.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let Ok(at) = <[f64; 4]>::try_from(at) else { continue };
        let mut what = what.trim().trim_matches(',').rsplitn(2, ',').map(|w| w.trim().to_lowercase());
        let (last, first) = (what.next().unwrap_or_default(), what.next());
        let (name, colour) = first.map_or((last.clone(), String::new()), |f| (f, last));
        if name.is_empty() || name.len() > 80 || !at.iter().all(|x| (0.0..=1000.0).contains(x)) || at[2] - at[0] < 5.0 || at[3] - at[1] < 5.0 {
            continue;
        }
        // The same thing twice.
        if all.iter().any(|s| s.name == name && shared(&s.at, &at) > 0.6) {
            continue;
        }
        all.push(Seen { name, colour, at, n: n.trim_matches([',', ' ', '.']).parse().unwrap_or(1).clamp(1, 99) });
    }
    all
}
fn shared(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let over = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let size = |r: &[f64; 4]| (r[2] - r[0]) * (r[3] - r[1]);
    over / (size(a) + size(b) - over)
}

/// The moments to read: one of each view, the sharpest. `all` with the oldest first.
pub fn views(all: &[Value]) -> Vec<Value> {
    let sharp = |m: &Value| m["facts"]["sharp"].as_f64().unwrap_or(0.0);
    let mut groups: Vec<Vec<&Value>> = Vec::new();
    for m in all.iter().filter(|m| m["picture_bytes"].as_u64() > Some(0)) {
        let new = groups.last().is_none_or(|g| {
            let f = g[0];
            let after = m["time"].as_f64().unwrap_or(0.0) - f["time"].as_f64().unwrap_or(0.0);
            let new = match (spot(f), spot(m)) {
                (Some((a, x)), Some((b, y))) => after > STILL || (a[0] - b[0]).hypot(a[1] - b[1]) > STEP || x.zip(y).is_some_and(|(x, y)| turned(x, y).abs() > TURN),
                _ => after > BLIND,
            };
            m["map"] != f["map"] || new
        });
        if new { groups.push(vec![m]) } else { groups.last_mut().unwrap().push(m) }
    }
    groups.into_iter().map(|g| g.into_iter().max_by(|a, b| sharp(a).total_cmp(&sharp(b))).unwrap().clone()).collect()
}
fn turned(a: f64, b: f64) -> f64 {
    (b - a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI
}
/// Where the camera was, and which way it looked, if that is known.
fn spot(m: &Value) -> Option<([f64; 2], Option<f64>)> {
    if let Some(c) = Camera::of(m) {
        let f = c.turn([0.0, 0.0, 1.0]);
        return Some(([c.at[0], c.at[1]], Some(f[1].atan2(f[0]))));
    }
    let p = m["place"].as_array()?;
    Some(([p[0].as_f64()?, p[1].as_f64()?], None))
}

/// A camera in the room: metres, z up. In the picture x goes right, y down and z ahead.
#[derive(Clone, Debug)]
pub struct Camera {
    at: [f64; 3],
    q: [f64; 4],
    f: [f64; 2],
    c: [f64; 2],
    size: [f64; 2],
    /// Of a wide lens, as OpenCV's fisheye model has them. None: straight lines stay straight.
    k: Option<[f64; 4]>,
}
impl Camera {
    pub fn of(m: &Value) -> Option<Camera> {
        fn some<const N: usize>(v: &Value) -> Option<[f64; N]> {
            v.as_array()?.iter().map(Value::as_f64).collect::<Option<Vec<_>>>()?.try_into().ok()
        }
        let c = &m["facts"]["camera"];
        let q: [f64; 4] = some(&c["turn"])?;
        let l = q.iter().map(|x| x * x).sum::<f64>().sqrt();
        (l > 0.5).then_some(())?;
        Some(Camera { at: some(&c["at"])?, q: q.map(|x| x / l), f: some(&c["f"])?, c: some(&c["c"])?, size: some(&c["size"])?, k: some(&c["k"]) })
    }
    /// From the camera's directions to the room's.
    fn turn(&self, v: [f64; 3]) -> [f64; 3] {
        let [x, y, z, w] = self.q;
        let t = [2.0 * (y * v[2] - z * v[1]), 2.0 * (z * v[0] - x * v[2]), 2.0 * (x * v[1] - y * v[0])];
        [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]]
    }
    /// The direction towards a point of the picture, 0 to 1000 each way.
    fn ray(&self, x: f64, y: f64) -> [f64; 3] {
        let (u, v) = ((x / 1000.0 * self.size[0] - self.c[0]) / self.f[0], (y / 1000.0 * self.size[1] - self.c[1]) / self.f[1]);
        let r = u.hypot(v);
        if r < 1e-9 {
            return self.turn([0.0, 0.0, 1.0]);
        }
        let a = match self.k {
            None => r.atan(),
            Some(k) => {
                let mut a = r.min(1.5);
                for _ in 0..20 {
                    let s = a * a;
                    a = r / (1.0 + s * (k[0] + s * (k[1] + s * (k[2] + s * k[3]))));
                    a = a.clamp(0.0, 1.55);
                }
                a
            }
        };
        self.turn([u / r * a.sin(), v / r * a.sin(), a.cos()])
    }
}

/// Reads the pictures that were not read yet. `read` gives what a model says about one.
pub fn build(store: &mut Store, by: &str, mut read: impl FnMut(&str) -> R<String>) -> R<()> {
    let all = moments(store)?;
    let views = views(&all);
    let todo: Vec<&Value> = views.iter().filter(|m| m["note"]["things"].is_null()).collect();
    println!("{} views in {} moments, {} to read", views.len(), all.len(), todo.len());
    let begun = Instant::now();
    for (i, m) in todo.iter().enumerate() {
        let p = store.ask(json!({ "do": "picture", "id": m["id"] }))?;
        let things: Vec<Value> = lines(&read(p["picture"].as_str().unwrap_or(""))?).iter().map(|s| json!({ "name": s.name, "colour": s.colour, "at": s.at, "n": s.n })).collect();
        store.ask(json!({ "do": "note", "id": m["id"], "note": { "things": things, "by": by } }))?;
        if (i + 1) % 10 == 0 || i + 1 == todo.len() {
            let s = begun.elapsed().as_secs_f64();
            println!("{} of {}, about {:.0} minutes left", i + 1, todo.len(), s / (i + 1) as f64 * (todo.len() - i - 1) as f64 / 60.0);
        }
    }
    Ok(())
}
/// All of them, the oldest first.
pub fn moments(store: &mut Store) -> R<Vec<Value>> {
    let mut all = match store.ask(json!({ "do": "recall", "limit": 10_000_000 }))?["found"].take() { Value::Array(a) => a, _ => Vec::new() };
    all.reverse();
    Ok(all)
}

/// A thing in the room. Where it is is a guess with a size: metres, and how far off it may be each way.
#[derive(Clone, Debug)]
pub struct Thing {
    pub name: String,
    pub colour: String,
    pub map: String,
    pub at: Option<Spot>,
    /// How many stand there.
    pub n: u64,
    /// The moments it was seen in, the oldest first: number, time and box.
    pub seen: Vec<(u64, f64, [f64; 4])>,
    pub names: Vec<String>,
    colours: Vec<String>,
    counts: Vec<u64>,
    /// How wide it looked each time, in metres.
    wide: Vec<f64>,
}
impl Thing {
    /// Seen more than once, or from so close that its place is known. The rest is often a mistake, or far away.
    pub fn sure(&self) -> bool {
        self.seen.len() > 1 || self.at.is_some_and(|a| a.off() < 1.1)
    }
    /// The moment that shows it largest.
    pub fn best(&self) -> u64 {
        let big = |a: &[f64; 4]| (a[2] - a[0]) * (a[3] - a[1]);
        self.seen.iter().max_by(|a, b| big(&a.2).total_cmp(&big(&b.2))).map_or(0, |s| s.0)
    }
}
/// The middle of a guess, and its spread (xx, xy, yy, in square metres).
#[derive(Clone, Copy, Debug)]
pub struct Spot {
    pub at: [f64; 2],
    pub s: [f64; 3],
}
impl Spot {
    /// How far off it may be, in metres, in the worst direction. Never less than half a metre: so much was measured
    /// with laser scans, also where many pictures agree.
    pub fn off(&self) -> f64 {
        let [a, b, c] = self.s;
        ((a + c) / 2.0 + ((a - c) * (a - c) / 4.0 + b * b).sqrt() + 0.25).sqrt()
    }
    /// How badly two guesses disagree: below `FITS`, they can be one thing.
    /// `wide`: how wide the thing is, because the middle of a sofa is somewhere else from each side. `gap`: the seconds between.
    fn apart(&self, o: &Spot, wide: f64, gap: f64) -> f64 {
        let more = DRIFT + (0.3 * wide.min(3.0)).powi(2) + lost(gap);
        let (d, s) = ([o.at[0] - self.at[0], o.at[1] - self.at[1]], [self.s[0] + o.s[0] + more, self.s[1] + o.s[1], self.s[2] + o.s[2] + more]);
        (d[0] * d[0] * s[2] - 2.0 * d[0] * d[1] * s[1] + d[1] * d[1] * s[0]) / (s[0] * s[2] - s[1] * s[1])
    }
    /// Both together: surer than each.
    fn with(&self, o: &Spot) -> Spot {
        let inv = |s: [f64; 3]| {
            let d = s[0] * s[2] - s[1] * s[1];
            [s[2] / d, -s[1] / d, s[0] / d]
        };
        let (a, b) = (inv(self.s), inv(o.s));
        let s = inv([a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        let v = |i: [f64; 3], p: [f64; 2]| [i[0] * p[0] + i[1] * p[1], i[1] * p[0] + i[2] * p[1]];
        let (x, y) = (v(a, self.at), v(b, o.at));
        let m = [x[0] + y[0], x[1] + y[1]];
        // Never surer than the robot is of its own place.
        Spot { at: v(s, m), s: [s[0] + DRIFT / 10.0, s[1], s[2] + DRIFT / 10.0] }
    }
}
/// Nine in ten pairs of guesses at one thing are closer than this. Wider mixes up things that look alike: 5 fitted the laser scans
/// of two walks better than 9.
const FITS: f64 = 5.0;
/// A robot is a little lost: this much (square metres) between two looks at one place.
const DRIFT: f64 = 0.15;
/// And more so the longer it walks, in metres a second. A robot dog that came back to two sofas after six minutes believed
/// that they stood 2.5 m from where it had left them.
const WANDER: f64 = 0.5 / 60.0;
fn lost(gap: f64) -> f64 {
    (WANDER * gap.max(0.0)).min(5.0).powi(2)
}

/// From one picture: the direction is good, the distance is a guess from where it meets the floor. Also how wide it is.
fn guess(c: &Camera, s: &Seen) -> (Spot, f64) {
    let [l, t, r, b] = s.at;
    let (x, y) = ((l + r) / 2.0, (t + b) / 2.0);
    let way = |v: [f64; 3]| v[1].atan2(v[0]);
    let mid = way(c.ray(x, y));
    let half = (turned(way(c.ray(r, y)), way(c.ray(l, y))).abs() / 2.0).min(1.2);
    let low = c.ray(x, b);
    let (far, off) = if b > 985.0 {
        // Cut off below: right in front of it.
        (0.8, 0.6)
    } else if low[2] < -0.03 {
        let d = (c.at[2] * low[0].hypot(low[1]) / -low[2]).clamp(0.3, 12.0);
        (d, 0.15 + 0.3 * d)
    } else {
        // On a table or a wall: the floor says nothing.
        (4.0, 3.0)
    };
    // To its middle, not its front.
    let far = far + (far * half.tan() / 2.0).min(1.0);
    let side = 0.1 + far * (0.05 + 0.3 * half);
    let (sin, cos) = mid.sin_cos();
    let (a, b) = (off * off, side * side);
    (Spot { at: [c.at[0] + far * cos, c.at[1] + far * sin], s: [a * cos * cos + b * sin * sin, (a - b) * sin * cos, a * sin * sin + b * cos * cos] }, 2.0 * far * half.tan())
}

/// The last word, as one of them: "gift boxes" is a box.
pub fn kind(name: &str) -> String {
    let w = name.split_whitespace().last().unwrap_or(name);
    match w {
        _ if w.len() < 4 || w.ends_with("ss") || w.ends_with("us") || w.ends_with("is") => w,
        _ if w.ends_with("lves") => return format!("{}f", &w[..w.len() - 3]),
        _ if w.ends_with("ies") => return format!("{}y", &w[..w.len() - 3]),
        _ if ["xes", "ches", "shes", "sses"].iter().any(|e| w.ends_with(e)) => &w[..w.len() - 2],
        _ => w.strip_suffix('s').unwrap_or(w),
    }
    .to_string()
}
fn middle(all: &[f64]) -> f64 {
    let mut all = all.to_vec();
    all.sort_by(f64::total_cmp);
    all.get(all.len() / 2).copied().unwrap_or(0.0)
}
/// The seconds between the closest two looks at two things.
fn gap(a: &Thing, b: &Thing) -> f64 {
    a.seen.iter().flat_map(|x| b.seen.iter().map(move |y| (x.1 - y.1).abs())).fold(f64::INFINITY, f64::min)
}
fn most<T: Ord + Clone>(all: &[T]) -> Option<T> {
    let mut n = std::collections::BTreeMap::new();
    all.iter().for_each(|x| *n.entry(x).or_insert(0) += 1);
    n.into_iter().max_by_key(|(_, n)| *n).map(|(x, _)| x.clone())
}

/// All things in these moments (the oldest first). Each time anew, so a forgotten moment takes its things with it.
pub fn things(all: &[Value]) -> Vec<Thing> {
    let mut found: Vec<Thing> = Vec::new();
    for m in all {
        let Some(list) = m["note"]["things"].as_array() else { continue };
        let (id, time, map, cam) = (m["id"].as_u64().unwrap_or(0), m["time"].as_f64().unwrap_or(0.0), m["map"].as_str().unwrap_or(""), Camera::of(m));
        let list: Vec<(Seen, Option<(Spot, f64)>)> = list
            .iter()
            .filter_map(|s| {
                let at: Vec<f64> = s["at"].as_array()?.iter().filter_map(Value::as_f64).collect();
                let s = Seen { name: s["name"].as_str()?.into(), colour: s["colour"].as_str().unwrap_or("").into(), at: at.try_into().ok()?, n: s["n"].as_u64().unwrap_or(1) };
                let g = cam.as_ref().map(|c| guess(c, &s));
                Some((s, g))
            })
            .collect();
        // Each with at most one thing it was before, the best fit first.
        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (i, (s, g)) in list.iter().enumerate() {
            for (k, t) in found.iter().enumerate().filter(|(_, t)| t.map == map && t.names.iter().any(|n| kind(n) == kind(&s.name))) {
                let d = match (g, &t.at) {
                    (Some((g, w)), Some(at)) => g.apart(at, w.max(middle(&t.wide)), time - t.seen.last().unwrap().1),
                    // Without a place, only what was seen just before is the same.
                    _ => if time - t.seen.last().unwrap().1 <= 2.0 * BLIND { 1.0 } else { f64::INFINITY },
                };
                if d < FITS {
                    pairs.push((d, i, k));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut is: Vec<Option<usize>> = vec![None; list.len()];
        for (_, i, k) in pairs {
            if is[i].is_none() && !is.contains(&Some(k)) {
                is[i] = Some(k);
            }
        }
        for ((s, g), is) in list.into_iter().zip(is) {
            let t = match is {
                Some(k) => {
                    let t = &mut found[k];
                    // What it knew before is worth less after a long walk.
                    let more = lost(time - t.seen.last().unwrap().1);
                    let old = t.at.map(|a| Spot { s: [a.s[0] + more, a.s[1], a.s[2] + more], ..a });
                    t.at = match (old, g) {
                        (Some(a), Some((b, _))) => Some(a.with(&b)),
                        (a, b) => a.or(b.map(|b| b.0)),
                    };
                    t
                }
                None => {
                    found.push(Thing { name: String::new(), colour: String::new(), map: map.into(), at: g.map(|g| g.0), n: 1, seen: Vec::new(), names: Vec::new(), colours: Vec::new(), counts: Vec::new(), wide: Vec::new() });
                    found.last_mut().unwrap()
                }
            };
            t.seen.push((id, time, s.at));
            t.names.push(s.name);
            t.colours.push(s.colour);
            t.counts.push(s.n);
            t.wide.extend(g.map(|g| g.1));
        }
    }
    // What turned out to be one thing once both places were known well: never two in one picture.
    let mut i = 0;
    while i < found.len() {
        let same = (i + 1..found.len()).find(|k| {
            let (a, b) = (&found[i], &found[*k]);
            a.map == b.map && matches!((&a.at, &b.at), (Some(x), Some(y)) if x.apart(y, middle(&a.wide).max(middle(&b.wide)), gap(a, b)) < 4.0) && a.names.iter().any(|n| b.names.iter().any(|m| kind(n) == kind(m))) && !a.seen.iter().any(|s| b.seen.iter().any(|t| s.0 == t.0))
        });
        match same {
            Some(k) => {
                let b = found.remove(k);
                let a = &mut found[i];
                a.at = a.at.zip(b.at).map(|(x, y)| x.with(&y));
                a.seen.extend(b.seen);
                a.names.extend(b.names);
                a.colours.extend(b.colours);
                a.counts.extend(b.counts);
                a.wide.extend(b.wide);
                a.seen.sort_by(|a, b| a.1.total_cmp(&b.1));
            }
            None => i += 1,
        }
    }
    for t in &mut found {
        t.seen.sort_by(|a, b| a.1.total_cmp(&b.1));
        (t.name, t.colour, t.n) = (most(&t.names).unwrap_or_default(), most(&t.colours).unwrap_or_default(), most(&t.counts).unwrap_or(1));
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera 0.3 m above the floor at x, y, looking along `way` (radians, from x towards y).
    fn camera(x: f64, y: f64, way: f64, k: Option<[f64; 4]>) -> Value {
        // Looking along x: right is -y, down is -z.
        let (s, c) = (way / 2.0).sin_cos();
        let (a, b) = ([0.0, 0.0, s, c], [-0.5, 0.5, -0.5, 0.5]);
        let q = [a[3] * b[0] - a[2] * b[1], a[3] * b[1] + a[2] * b[0], a[3] * b[2] + a[2] * b[3], a[3] * b[3] - a[2] * b[2]];
        json!({ "at": [x, y, 0.3], "turn": q, "f": [800.0, 800.0], "c": [640.0, 360.0], "size": [1280.0, 720.0], "k": k })
    }
    /// Where a point of the room is in the picture, 0 to 1000. None if it is behind or outside.
    fn see(m: &Value, p: [f64; 3]) -> Option<[f64; 2]> {
        let c = Camera::of(m).unwrap();
        let (mut best, mut at) = (f64::INFINITY, [0.0, 0.0]);
        let d = [p[0] - c.at[0], p[1] - c.at[1], p[2] - c.at[2]];
        let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        for i in 0..=250 {
            for j in 0..=250 {
                let (x, y) = (f64::from(i) * 4.0, f64::from(j) * 4.0);
                let r = c.ray(x, y);
                let e = (0..3).map(|k| (r[k] - d[k] / l).powi(2)).sum::<f64>();
                if e < best {
                    (best, at) = (e, [x, y]);
                }
            }
        }
        (best < 1e-4).then_some(at)
    }
    fn moment(id: u64, cam: Value, things: &[(&str, [f64; 2])]) -> Value {
        let mut m = json!({ "id": id, "time": id as f64, "map": "room", "picture_bytes": 1, "facts": { "camera": cam, "sharp": 1.0 } });
        let l: Vec<Value> = things
            .iter()
            .filter_map(|(n, p)| {
                let (a, b) = (see(&m, [p[0], p[1], 0.0])?, see(&m, [p[0], p[1], 0.5])?);
                Some(json!({ "name": n, "colour": "red", "at": [(a[0] - 20.0).max(0.0), b[1].min(a[1] - 10.0).max(0.0), (a[0] + 20.0).min(1000.0), a[1]], "n": 1 }))
            })
            .collect();
        m["note"] = json!({ "things": l });
        m
    }

    #[test]
    fn a_ray_goes_where_the_camera_looks() {
        let m = json!({ "facts": { "camera": camera(0.0, 0.0, 0.0, None) } });
        let r = Camera::of(&m).unwrap().ray(500.0, 500.0);
        assert!((r[0] - 1.0).abs() < 1e-9 && r[1].abs() < 1e-9, "{r:?}");
        // To the right is towards -y, and below is down.
        let r = Camera::of(&m).unwrap().ray(1000.0, 1000.0);
        assert!((r[1] / r[0] + 0.8).abs() < 1e-9 && (r[2] / r[0] + 0.45).abs() < 1e-9, "{r:?}");
        // A wide lens bends: the edge is further out than a straight one would have it. 0.8 = a (1 - 0.07 a²).
        let m = json!({ "facts": { "camera": camera(0.0, 0.0, 0.0, Some([-0.07, 0.0, 0.0, 0.0])) } });
        let r = Camera::of(&m).unwrap().ray(1000.0, 500.0);
        let a = -r[1].atan2(r[0]);
        assert!((a * (1.0 - 0.07 * a * a) - 0.8).abs() < 1e-9, "{a}");
    }

    #[test]
    fn two_chairs_are_two_and_one_from_two_sides_is_one() {
        let chairs = [("chair", [4.0, 1.0]), ("chair", [4.0, -1.5]), ("green plant", [6.0, 0.0])];
        let mut all: Vec<Value> = (0..6).map(|i| moment(i, camera(f64::from(i as u32) * 0.5, 0.0, 0.0, None), &chairs)).collect();
        // And from the side.
        all.push(moment(10, camera(4.0, -4.5, 1.5708, None), &chairs));
        all.push(moment(11, camera(2.0, 4.0, -0.8, None), &chairs));
        let t = things(&all);
        let of = |k: &str| t.iter().filter(|t| kind(&t.name) == k).collect::<Vec<_>>();
        assert_eq!((of("chair").len(), of("plant").len()), (2, 1), "{t:#?}");
        for (k, p) in [("chair", [4.0, 1.0]), ("chair", [4.0, -1.5]), ("plant", [6.0, 0.0])] {
            assert!(of(k).iter().any(|t| (t.at.unwrap().at[0] - p[0]).hypot(t.at.unwrap().at[1] - p[1]) < 0.4), "{k} {p:?} {t:#?}");
        }
    }

    #[test]
    fn a_lost_robot_finds_its_sofas_again() {
        let at = |d: f64| [("sofa", [4.0 + d, 1.5]), ("sofa", [4.0 + d, -1.5])];
        let mut all: Vec<Value> = (0..5).map(|i| moment(i, camera(f64::from(i as u32) * 0.4, 0.0, 0.0, None), &at(0.0))).collect();
        // Five minutes later, and it believes that everything is 2 m further on.
        all.extend((300..305).map(|i| moment(i, camera(2.0 + f64::from((i - 300) as u32) * 0.4, 0.0, 0.0, None), &at(2.0))));
        assert_eq!(things(&all).len(), 2);
        // Two more, further on and seen right away, are two more.
        all.truncate(5);
        all.extend((5..10).map(|i| moment(i, camera(6.0 + f64::from((i - 5) as u32) * 0.4, 0.0, 0.0, None), &at(6.0))));
        assert_eq!(things(&all).len(), 4);
    }

    #[test]
    fn reads_the_lines_of_the_model() {
        let l = lines("sofa, dark gray, [167, 258, 630, 797], 1\ncans, yellow, [302, 415, 782, 758], 7\ncans, yellow, [300, 415, 780, 758], 7\nI see no more.\nbox, [1, 2, 3], 1\nmug, [10, 10, 2000, 20]\nlamp, [10, 10, 200, 90]");
        assert_eq!(l.len(), 3, "{l:?}");
        assert_eq!((l[0].name.as_str(), l[0].colour.as_str(), l[1].n, l[2].name.as_str()), ("sofa", "dark gray", 7, "lamp"));
        assert_eq!(["gift boxes", "couches", "batteries", "glass", "bus", "Lay's chips", "chair", "black shelves"].map(kind), ["box", "couch", "battery", "glass", "bus", "chip", "chair", "shelf"]);
    }

    #[test]
    fn one_view_of_each_place_the_sharpest() {
        let m = |t: f64, x: f64, way: f64, sharp: f64| json!({ "id": t as u64, "time": t, "map": "r", "picture_bytes": 1, "facts": { "sharp": sharp, "camera": camera(x, 0.0, way, None) } });
        let v = views(&[m(0.0, 0.0, 0.0, 1.0), m(1.0, 0.2, 0.0, 9.0), m(2.0, 0.4, 0.1, 5.0), m(3.0, 1.0, 0.1, 2.0), m(4.0, 1.0, 1.0, 2.0), m(40.0, 1.0, 1.0, 2.0)]);
        assert_eq!(v.iter().map(|m| m["id"].as_u64().unwrap()).collect::<Vec<_>>(), [1, 3, 4, 40]);
    }
}
