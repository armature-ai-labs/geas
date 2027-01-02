// SPDX-License-Identifier: Apache-2.0
//! Every test runs on both kinds of files.

#![allow(clippy::manual_is_multiple_of, clippy::single_element_loop)]

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use geas_memory::{Kind, Look, Memory, Moment};

const DAY: f64 = 1_798_761_600.0; // 1 January 2027
const M: &str = "test-8";

struct Folder(PathBuf);
impl Folder {
    fn new(name: &str) -> Folder {
        let d = std::env::temp_dir().join(format!("geas-memory-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        Folder(d)
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn both(name: &str, f: impl Fn(&Path, Kind)) {
    for k in [
        Kind::Plain,
        #[cfg(feature = "lance")]
        Kind::Lance,
    ] {
        let d = Folder::new(&format!("{name}-{k:?}"));
        f(&d.0, k);
    }
}
fn picture(i: usize) -> Vec<u8> {
    let mut p = vec![0xff, 0xd8];
    (0..40).for_each(|_| p.extend(format!("PICTURE-{i:05}-").bytes()));
    p.extend((0..3000).map(|k| (k * (i + 7) % 251) as u8));
    p
}
fn vector(i: usize) -> Vec<f32> {
    (0..8).map(|k| ((i * 31 + k * k * 17) % 97) as f32 - 48.0).collect()
}
/// Every third has no picture, every fifth no vector.
fn add(m: &mut Memory, i: usize) -> u64 {
    let w = Moment {
        time: DAY + i as f64,
        place: (i % 2 == 0).then_some([i as f64, 1.0, 0.0]),
        map: "room".into(),
        kind: "view".into(),
        text: format!("SECRET-{i:05} a red block"),
        checked: i % 4 == 0,
        facts: serde_json::json!({ "n": i }),
        ..Moment::default()
    };
    m.add(w, (i % 5 != 0).then(|| (M, vector(i))), (i % 3 != 0).then(|| picture(i))).unwrap()
}
fn same(m: &Memory, id: u64, i: usize) {
    let w = m.whole(id).unwrap();
    assert_eq!((w.moment.id, w.moment.time, w.moment.text.as_str(), &w.moment.facts["n"]), (id, DAY + i as f64, format!("SECRET-{i:05} a red block").as_str(), &serde_json::json!(i)));
    assert_eq!(w.moment.place, (i % 2 == 0).then_some([i as f64, 1.0, 0.0]));
    assert_eq!((w.moment.map.as_str(), w.moment.kind.as_str(), w.moment.checked), ("room", "view", i % 4 == 0));
    assert_eq!(w.vector, (i % 5 != 0).then(|| vector(i)));
    assert_eq!(w.picture, (i % 3 != 0).then(|| picture(i)));
    assert_eq!(w.moment.picture_bytes as usize, w.picture.map_or(0, |p| p.len()));
}
fn files(d: &Path) -> Vec<PathBuf> {
    fs::read_dir(d).unwrap().flatten().flat_map(|f| if f.path().is_dir() { files(&f.path()) } else { vec![f.path()] }).collect()
}
/// How many of the memory's files have these bytes in them.
fn holding(d: &Path, what: &str) -> usize {
    files(d).iter().filter(|f| fs::read(f).unwrap().windows(what.len()).any(|w| w == what.as_bytes())).count()
}

#[test]
fn what_goes_in_comes_out() {
    both("round", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        let ids: Vec<u64> = (0..200).map(|i| add(&mut m, i)).collect();
        assert!(ids.windows(2).all(|w| w[0] < w[1]));
        let s = m.stats();
        assert_eq!((s.moments, s.groups, s.in_journal), (200, 3, 8));
        ids.iter().enumerate().for_each(|(i, id)| same(&m, *id, i));
        drop(m);
        let m = Memory::open(d, k).unwrap();
        assert_eq!(m.stats().moments, 200);
        ids.iter().enumerate().for_each(|(i, id)| same(&m, *id, i));
        assert!(m.picture(7).is_err());
    });
}

#[test]
fn folders_with_odd_names() {
    both("odd", |d, k| {
        fs::create_dir_all(d.join("a")).unwrap();
        for name in ["a/../b", "with space", "100% #1", "ಕನ್ನಡ", "half.half"] {
            let f = d.join(name);
            let mut m = Memory::open(&f, k).unwrap();
            let ids: Vec<u64> = (0..65).map(|i| add(&mut m, i)).collect();
            m.forget(&ids[3..5]).unwrap();
            drop(m);
            let m = Memory::open(&f, k).unwrap();
            assert_eq!((m.stats().moments, m.stats().damaged.len()), (63, 0), "{name}");
            same(&m, ids[1], 1);
            assert_eq!(files(&f).iter().filter(|f| f.to_string_lossy().contains(".lance") && f.extension().is_none_or(|e| e != "lance")).count(), 0);
        }
    });
}

#[test]
fn finds_by_vector_words_place_and_time() {
    both("find", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        let ids: Vec<u64> = (0..100).map(|i| add(&mut m, i)).collect();
        m.add(Moment { time: DAY + 50.5, text: "the ಹಸಿರು किताब, on a GREEN shelf".into(), map: "hall".into(), place: Some([1.0, 1.0, 0.0]), ..Moment::default() }, None, None).unwrap();
        // The same answer as working it out one by one.
        let q = vector(1234);
        let unit = |v: &[f32]| {
            let l = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter().map(|x| x / l).collect::<Vec<_>>()
        };
        let mut all: Vec<(f32, usize)> = (0..100).filter(|i| i % 5 != 0).map(|i| (unit(&vector(i)).iter().zip(unit(&q)).map(|(a, b)| a * b).sum(), i)).collect();
        all.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.cmp(&a.1)));
        let h = m.recall(&Look { vector: Some(q), ..Look::default() }).unwrap();
        assert_eq!(h.len(), 5);
        for (h, a) in h.iter().zip(&all) {
            assert!((h.score - a.0).abs() < 1e-5, "{} {}", h.score, a.0);
        }
        let words = |w: &str| m.recall(&Look { words: Some(w.into()), ..Look::default() }).unwrap();
        assert!(words("green")[0].moment.text.contains("GREEN"));
        assert!(words("ಹಸಿರು")[0].moment.text.contains("GREEN"));
        assert!(words("किताब?")[0].moment.text.contains("GREEN"));
        assert!(words("the red shelf")[0].moment.text.contains("GREEN"), "two rare words beat one common one");
        assert_eq!(words("elephant"), vec![]);
        let h = m.recall(&Look { near: Some([10.0, 1.0, 0.0]), within: Some(2.0), map: Some("room".into()), ..Look::default() }).unwrap();
        assert_eq!(h.iter().map(|h| h.moment.id).collect::<Vec<_>>(), [ids[12], ids[10], ids[8]]);
        let h = m.recall(&Look { since: Some(DAY + 20.0), until: Some(DAY + 22.0), ..Look::default() }).unwrap();
        assert_eq!(h.iter().map(|h| h.moment.id).collect::<Vec<_>>(), [ids[22], ids[21], ids[20]]);
        assert!(m.recall(&Look { near: Some([0.0; 3]), ..Look::default() }).is_err());
        assert!(m.recall(&Look { vector: Some(vec![1.0; 9]), ..Look::default() }).is_err());
    });
}

#[test]
fn forgotten_is_gone_from_the_files() {
    both("forget", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        let mut ids: Vec<u64> = (0..150).map(|i| add(&mut m, i)).collect();
        // One in a group, one in the journal.
        for i in [70, 149] {
            let t = format!("SECRET-{i:05}");
            let p = format!("PICTURE-{i:05}-");
            assert!(holding(d, &t) > 0 && holding(d, &p) > 0);
            assert_eq!(m.forget(&[ids[i]]).unwrap(), 1);
            assert_eq!((holding(d, &t), holding(d, &p)), (0, 0), "{k:?} {i}");
            assert!(m.picture(ids[i]).is_err());
        }
        assert_eq!(m.forget(&[ids[70], 5]).unwrap(), 0);
        // Forgetting the newest does not give its number to the next.
        let next = add(&mut m, 150);
        assert!(next > ids[149]);
        ids.push(next);
        for again in [false, true] {
            if again {
                drop(m);
                m = Memory::open(d, k).unwrap();
            }
            assert_eq!(m.stats().moments, 149);
            ids.iter().enumerate().filter(|(i, _)| ![70, 149].contains(i)).for_each(|(i, id)| same(&m, *id, i));
            let h = m.recall(&Look { limit: Some(999), ..Look::default() }).unwrap();
            assert_eq!(h.len(), 149);
        }
        // A whole group, then everything before a time, then everything.
        assert_eq!(m.forget(&ids[..64]).unwrap(), 64);
        assert_eq!(m.forget_before(DAY + 100.0).unwrap(), 35);
        assert_eq!(holding(d, "SECRET-00099"), 0);
        same(&m, ids[100], 100);
        assert_eq!(m.forget_everything().unwrap(), 50);
        assert_eq!((holding(d, "SECRET"), holding(d, "PICTURE"), m.stats().moments), (0, 0, 0));
        // And now another model may make the vectors.
        m.add(Moment::default(), Some(("other", vec![1.0; 3])), None).unwrap();
    });
}

#[test]
fn notes_come_back_and_are_forgotten_with_their_moment() {
    both("notes", |d, k| {
        let note = |i: usize| serde_json::json!({ "things": [format!("NOTED-{i:05}")] });
        let of = |m: &Memory, id: u64| m.recall(&Look { limit: Some(1000), ..Look::default() }).unwrap().into_iter().find(|h| h.moment.id == id).unwrap().note;
        let mut m = Memory::open(d, k).unwrap();
        let ids: Vec<u64> = (0..70).map(|i| add(&mut m, i)).collect();
        for i in [1, 2, 69] {
            m.note(ids[i], note(i)).unwrap();
        }
        m.note(ids[2], note(22)).unwrap();
        assert!(m.note(7, note(7)).is_err() && m.note(ids[3], "x".repeat(70_000).into()).is_err());
        assert_eq!((of(&m, ids[2]), of(&m, ids[3])), (Some(note(22)), None));
        drop(m);
        // It stopped in the middle of a note.
        let at = d.join("notes.jsonl");
        fs::write(&at, [fs::read(&at).unwrap(), format!("[{},{{\"thi", ids[5]).into_bytes()].concat()).unwrap();
        let mut m = Memory::open(d, k).unwrap();
        m.note(ids[6], note(6)).unwrap();
        m.forget(&[ids[1], ids[69]]).unwrap();
        drop(m);
        assert_eq!((holding(d, "NOTED-00001"), holding(d, "NOTED-00069"), holding(d, "NOTED-00006")), (0, 0, 1));
        let mut m = Memory::open(d, k).unwrap();
        assert_eq!((of(&m, ids[2]), of(&m, ids[6]), of(&m, ids[5])), (Some(note(22)), Some(note(6)), None));
        m.forget_everything().unwrap();
        assert_eq!(holding(d, "NOTED"), 0);
    });
}

#[test]
fn a_new_day_is_a_new_group_and_old_days_go() {
    both("days", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        for n in 0..3 {
            m.add(Moment { time: DAY + n as f64 * 86_400.0, text: format!("day {n}"), ..Moment::default() }, None, None).unwrap();
        }
        m.tidy().unwrap();
        let days = |d: &Path| {
            let mut v: Vec<String> = fs::read_dir(d.join("moments")).unwrap().flatten().map(|f| f.file_name().to_string_lossy().into()).collect();
            v.sort();
            v
        };
        assert_eq!(days(d), ["2027-01-01", "2027-01-02", "2027-01-03"]);
        assert_eq!(m.forget_before(DAY + 86_400.0).unwrap(), 1);
        assert_eq!(days(d), ["2027-01-02", "2027-01-03"]);
    });
}

#[test]
fn a_half_written_end_is_dropped_and_damage_is_told() {
    both("damage", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        let ids: Vec<u64> = (0..71).map(|i| add(&mut m, i)).collect();
        drop(m);
        let j = d.join("newest.journal");
        let whole = fs::read(&j).unwrap();
        // Stopped at any place in the last moment: the others are there.
        for cut in [1, 9, 500, 3000] {
            fs::write(&j, &whole[..whole.len() - cut]).unwrap();
            let m = Memory::open(d, k).unwrap();
            assert_eq!((m.stats().moments, m.stats().damaged.len()), (70, 0), "{cut}");
        }
        // A wrong byte in the middle costs one moment.
        let mut b = whole.clone();
        b[whole.len() / 2] ^= 1;
        fs::write(&j, &b).unwrap();
        let m = Memory::open(d, k).unwrap();
        assert_eq!((m.stats().moments, m.stats().damaged.len()), (70, 1));
        drop(m);
        fs::write(&j, &whole).unwrap();
        // A damaged group does not take the rest with it, and is not deleted.
        let g = files(&d.join("moments")).into_iter().find(|f| f.extension().is_some_and(|e| e == "lance" || e == "jsonl")).unwrap();
        let good = fs::read(&g).unwrap();
        fs::write(&g, &good[..good.len() / 2]).unwrap();
        let mut m = Memory::open(d, k).unwrap();
        assert_eq!((m.stats().moments, m.stats().damaged.len()), (7, 1));
        same(&m, ids[70], 70);
        assert!(g.exists());
        m.forget_before(DAY + 86_400.0).unwrap();
        assert!(!g.exists() && m.stats().damaged.is_empty());
    });
}

#[test]
fn stopped_between_group_and_journal() {
    both("between", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        let ids: Vec<u64> = (0..40).map(|i| add(&mut m, i)).collect();
        let j = fs::read(d.join("newest.journal")).unwrap();
        m.tidy().unwrap();
        drop(m);
        fs::write(d.join("newest.journal"), j).unwrap();
        let m = Memory::open(d, k).unwrap();
        assert_eq!((m.stats().moments, m.stats().in_journal, m.stats().groups), (40, 0, 1));
        ids.iter().enumerate().for_each(|(i, id)| same(&m, *id, i));
    });
}

#[test]
fn refuses_what_it_cannot_keep() {
    both("refuse", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        assert!(Memory::open(d, k).is_err_and(|e| e.0.contains("another program")));
        let a = |m: &mut Memory, w: Moment, v: Option<(&str, Vec<f32>)>, p: Option<Vec<u8>>| m.add(w, v, p).is_err();
        assert!(a(&mut m, Moment::default(), Some((M, vec![0.0; 8])), None));
        assert!(a(&mut m, Moment::default(), Some((M, vec![f32::NAN; 8])), None));
        assert!(a(&mut m, Moment { time: -1.0, ..Moment::default() }, None, None));
        assert!(a(&mut m, Moment { place: Some([f64::INFINITY, 0.0, 0.0]), ..Moment::default() }, None, None));
        assert!(a(&mut m, Moment { text: "x".repeat(70_000), ..Moment::default() }, None, None));
        assert!(a(&mut m, Moment::default(), None, Some(vec![])));
        m.add(Moment { text: "no vector yet".into(), ..Moment::default() }, None, None).unwrap();
        m.add(Moment::default(), Some((M, vec![1.0; 8])), None).unwrap();
        assert!(a(&mut m, Moment::default(), Some((M, vec![1.0; 9])), None));
        assert!(a(&mut m, Moment::default(), Some(("another", vec![1.0; 8])), None));
        assert_eq!(m.stats().moments, 2);
        drop(m);
        let mine = Folder::new("mine");
        fs::create_dir_all(&mine.0).unwrap();
        fs::write(mine.0.join("thesis.txt"), "mine").unwrap();
        assert!(Memory::open(&mine.0, k).is_err());
        fs::write(d.join("memory.json"), r#"{"version":2,"files":"clay"}"#).unwrap();
        assert!(Memory::open(d, k).is_err_and(|e| e.0.contains("newer")));
    });
}

/// Stops the program without warning, again and again, while it stores. What it said it stored must be there.
#[test]
fn killed_while_storing() {
    both("kill", |d, k| {
        let mut told = Vec::new();
        for round in 0..6 {
            let mut p = Command::new(env!("CARGO_BIN_EXE_geas-memory")).arg(d).args((k == Kind::Plain).then_some("--plain")).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
            let (mut to, from) = (p.stdin.take().unwrap(), BufReader::new(p.stdout.take().unwrap()));
            let w = std::thread::spawn(move || {
                for i in 0..400 {
                    let n = round * 1000 + i;
                    let t = serde_json::json!({ "do": "add", "time": DAY + n as f64, "text": format!("n{n}"), "picture": "/9j/".repeat(3000) });
                    if writeln!(to, "{t}").is_err() {
                        return;
                    }
                }
            });
            for (i, l) in from.lines().map_while(|l| l.ok()).enumerate() {
                let v: serde_json::Value = serde_json::from_str(&l).unwrap();
                assert_eq!(v["ok"], true, "{v}");
                told.push((v["id"].as_u64().unwrap(), round * 1000 + i));
                if i == 50 + round * 13 {
                    p.kill().unwrap();
                }
            }
            p.wait().unwrap();
            w.join().unwrap();
            let m = Memory::open(d, k).unwrap();
            assert!(m.stats().damaged.is_empty());
            for (id, n) in &told {
                let x = m.whole(*id).unwrap();
                assert_eq!((x.moment.text, x.picture.map(|p| p.len())), (format!("n{n}"), Some(9000)));
            }
        }
    });
}

#[test]
fn the_program_answers_every_line() {
    both("lines", |d, k| {
        let pic = d.with_extension("jpg");
        let ask = [
            r#"{"do":"add","text":"a cup","vector":[1,0],"vector_model":"m","picture":"/9j/AAA=","place":[1,2,0]}"#.to_string(),
            r#"{"do":"recall","vector":[1,0.1]}"#.into(),
            r#"{"do":"recal"}"#.into(),
            r#"{"do":"recall","wrods":"cup"}"#.into(),
            "".into(),
            r#"{"do":"forget"}"#.into(),
            r#"{"do":"stats"}"#.into(),
            r#"{"do":"tidy"}"#.into(),
            r#"{"do":"forget","everything":true}"#.into(),
            "not json".into(),
        ];
        let mut p = Command::new(env!("CARGO_BIN_EXE_geas-memory")).arg(d).args((k == Kind::Plain).then_some("--plain")).stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
        p.stdin.take().unwrap().write_all(ask.join("\n").as_bytes()).unwrap();
        let out = p.wait_with_output().unwrap();
        let v: Vec<serde_json::Value> = String::from_utf8(out.stdout).unwrap().lines().map(|l| serde_json::from_str(l).unwrap()).collect();
        assert_eq!(v.iter().map(|v| v["ok"].as_bool().unwrap()).collect::<Vec<_>>(), [true, true, false, false, false, true, true, true, false]);
        assert_eq!((&v[1]["found"][0]["text"], &v[1]["found"][0]["picture_bytes"]), (&"a cup".into(), &5.into()));
        assert_eq!(v[7]["forgotten"], 1);
        assert!(!pic.exists());
    });
}

/// Files written by every earlier version must open. When the format changes, add a folder; never remove one.
#[test]
fn opens_old_files() {
    for (name, k) in [
        ("v1-plain", Kind::Plain),
        #[cfg(feature = "lance")]
        ("v1-lance", Kind::Lance),
    ] {
        let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/old").join(name);
        let d = Folder::new(name);
        if std::env::var_os("MAKE_OLD_FILES").is_some() {
            let mut m = Memory::open(&from, k).unwrap();
            (0..66).for_each(|i| _ = add(&mut m, i));
            continue;
        }
        for f in files(&from) {
            let to = d.0.join(f.strip_prefix(&from).unwrap());
            fs::create_dir_all(to.parent().unwrap()).unwrap();
            fs::copy(f, to).unwrap();
        }
        let m = Memory::open(&d.0, k).unwrap();
        assert!(m.stats().damaged.is_empty());
        let h = m.recall(&Look { limit: Some(99), ..Look::default() }).unwrap();
        assert_eq!(h.len(), 66);
        h.iter().rev().enumerate().for_each(|(i, h)| same(&m, h.moment.id, i));
    }
}

#[test]
fn a_note_is_forgotten_at_the_second_try() {
    both("retry", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        let ids: Vec<u64> = (0..3).map(|i| add(&mut m, i)).collect();
        m.note(ids[1], "NOTED".into()).unwrap();
        // The notes cannot be written just now.
        let block = d.join("notes.jsonl.half");
        fs::create_dir_all(block.join("x")).unwrap();
        assert!(m.forget(&[ids[1]]).is_err());
        fs::remove_dir_all(&block).unwrap();
        assert_eq!((m.forget(&[ids[1]]).unwrap(), holding(d, "NOTED")), (1, 0));
    });
}

#[test]
fn notes_go_with_a_damaged_file() {
    both("damaged-notes", |d, k| {
        let mut m = Memory::open(d, k).unwrap();
        let id = add(&mut m, 1);
        m.note(id, "NOTED".into()).unwrap();
        m.tidy().unwrap();
        drop(m);
        let day = fs::read_dir(d.join("moments")).unwrap().next().unwrap().unwrap().path();
        let group = fs::read_dir(day).unwrap().next().unwrap().unwrap().path();
        let inside = if group.is_dir() { fs::read_dir(&group).unwrap().map(|f| f.unwrap().path()).collect() } else { vec![group] };
        inside.iter().for_each(|f| fs::write(f, "broken").unwrap());
        let mut m = Memory::open(d, k).unwrap();
        // Kept as long as the file may still be mended.
        assert_eq!((m.stats().damaged.len(), holding(d, "NOTED")), (1, 1));
        m.forget_before(DAY + 2.0 * 86_400.0).unwrap();
        assert_eq!((m.stats().damaged.len(), holding(d, "NOTED")), (0, 0));
    });
}
