# geas-memory

A robot's memory of what it saw, where and when. It keeps pictures, places, text and search data in files on your own
computer, and when you forget something it is gone from those files.

It is part of [Geas](../README.md) but uses nothing from it, and it knows nothing about any particular robot. You can use
it on its own.

**Early.** It is the storage part only, with no screen and no model; `geas memory` adds those that look
([docs/memory.md](../docs/memory.md)). It is not used by the Geas app yet and is not in a release. Tested on macOS and Linux.

## What is in it

One folder is one memory. It is made of **moments**: a time, and whatever is known of a place, a line of text, a picture,
a vector to search by, and facts of your own.

```
my-memory/
  memory.json              which files it uses, and which model made its vectors
  newest.journal           the newest moments, up to 64
  moments/2027-01-01/      then a file for every 64, by day (UTC)
    000000.lance
```

- **A crash loses nothing.** A moment is on the disk before you are told that it was stored.
- **Forgetting is real.** The file is written again without the moment: picture, text, vector, time and place. Copies made
  by others, such as a backup or a snapshot, are out of its reach.
- **Your data is readable without us.** The `.lance` files are ordinary [Lance](https://github.com/lance-format/lance)
  files. With `--plain` they are text and picture files instead.
- **One program at a time**, and only for the person who made it: the folder is private.

**It never says whether something was really there.** A search by vector always finds *something*. Look at the picture
before you say that the robot saw it. `checked` tells whether a text was confirmed or only written by a model.

## From any language

```bash
cd memory && cargo build --release      # 2 to 5 minutes the first time
./target/release/geas-memory my-memory
```

It reads one request in JSON from each line of its input and answers each with one line. It opens no port and ends when
its input closes.

```json
{"do":"add","text":"a red block on the table","place":[0.20,0.10,0],"map":"table","kind":"view","picture_file":"now.jpg","vector":[0.1,0.9],"vector_model":"siglip2-base"}
{"do":"recall","vector":[0.1,0.8],"near":[0.2,0.1,0],"within":0.3,"map":"table","limit":3}
{"do":"recall","words":"red block","since":1798761600}
{"do":"picture","id":1798805757742194,"to":"then.jpg"}
{"do":"note","id":1798805757742194,"note":{"things":["a red block"]}}
{"do":"forget","ids":[1798805757742194]}
{"do":"stats"}
```

| Request | What it does |
|---|---|
| `add` | Stores a moment. Everything is optional; no `time` means now. A picture can also come as base64, in `picture` |
| `recall` | The closest first, by `vector`, by `words` or both; the newest first without either. `near` with `within` (metres), `map`, `since`, `until`, `kind` and `limit` narrow it down |
| `picture` | The picture of a moment, to a file, or as base64 without `to` |
| `note` | Keeps something about a moment that was found out later, such as what is in its picture (`id`, and any JSON as `note`), in place of the note before. It comes back with the moment, and is forgotten with it |
| `forget` | `ids`, `before` (a time), or `"everything":true` |
| `tidy` | Empties the journal into a file. Do this before you copy the folder |
| `stats` | How much there is, and what could not be read |

An answer has `"ok":true`, or `"ok":false` and `why`. Times are seconds since 1970. All vectors of one memory must come
from the same model.

## From Rust

```rust
use geas_memory::{Kind, Look, Memory, Moment};

let mut m = Memory::open("my-memory", Kind::Lance)?;
let id = m.add(Moment { text: "a red block".into(), ..Moment::default() }, None, Some(jpeg))?;
let found = m.recall(&Look { words: Some("red".into()), ..Look::default() })?;
m.forget(&[id])?;
```

Without Lance it is a small library with a handful of dependencies: `default-features = false`, and `Kind::Plain`.

## From Python, for training

```python
# pip install pylance pyarrow
from lance.file import LanceFileReader
moments = LanceFileReader("my-memory/moments/2027-01-01/000000.lance").read_all().to_table()
```

Columns: `id`, `time`, `x`, `y`, `z`, `map`, `kind`, `text`, `checked`, `facts`, `picture_bytes`, `picture`, `vector`.
Read a copy, after `tidy`, not the folder that a robot is writing to.

## Limits

- It keeps everything but the pictures in the computer's memory: about 2.5 KB a moment with vectors of 512 numbers. Made for
  up to some hundred thousand moments, not for millions.
- Words are matched whole and exactly, in any script. "Blocks" does not find "block".
- A damaged file is left where it is and named in `stats`; the rest of the memory still opens.

## How fast

20,820 pictures (an office walk recorded by [DimOS](https://github.com/dimensionalOS/dimos), 4,164 pictures, five times
over), each with a made-up vector of 512 numbers, on a MacBook with an M2 Max, 1 January 2027. The first number is the
usual one, the second the slowest in a hundred.

| | Lance files | Plain files | DimOS's store (SQLite) |
|---|---|---|---|
| Store one, and wait until the disk has it | 5.0 / 34 ms | 5.0 / 371 ms | Does not wait |
| Store one without waiting (`open_with`) | 0.03 / 24 ms | 0.04 / 361 ms | 2.5 / 7.4 ms, of which 1.9 makes the JPEG |
| Find the 5 closest | 2.2 ms | 2.2 ms | 20 ms |
| Read 3 pictures | 0.8 ms | 0.1 ms | 0.1 ms |
| Forget one | 35 ms | 20 ms | Not offered |
| Open | 0.13 s | 0.12 s | 0.004 s |
| On disk (pictures alone: 700 MB) | 691 MB, 328 files | 760 MB, 21,108 files | 765 MB |

The slowest ones are when 64 moments become a file. DimOS was at commit 2b2da20 with its own settings; it stores a
picture it has to compress first, and keeps its vectors on the disk, which is why it opens at once and searches slower.
Measure your own with `cargo run --release --example measure`.

## Tests

`cargo test` runs every test on both kinds of files. They stop the program while it stores, cut and damage its files, look
through the folder for forgotten pictures, and open files of every earlier version (`tests/old`; add to it when the format
changes, never remove from it).
