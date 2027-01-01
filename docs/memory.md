# What a robot saw: `geas memory`

Ask when and where something was seen, and get an answer that was looked at, not guessed. Everything runs on your computer.

**Early.** It answers questions about recordings that you bring in. No robot fills a memory by itself yet, and the Geas app
has no screen for it.

## How it answers

1. Your words and every stored picture are turned into numbers that can be compared ([SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224)).
   That finds the likeliest pictures. It always finds some, also of things that were never there.
2. So each of them is opened, and a language model that can see (Qwen3.5) is asked whether the thing is in it.
3. If it is in none of them, the answer is that it does not remember seeing one. If the model is less than 90% sure, the
   answer says "I may have seen".

`--first` and `--last` then go on to the pictures around it, until the thing is out of view.

## Setting it up

Until this is in a release, build both programs from the source:

```bash
cargo build --release
(cd memory && cargo build --release)
```

Two models go into the workspace's `models/` folder, each in a folder of its own:

| What for | Files | Size |
|---|---|---|
| Looking | A Qwen3.5 `.gguf` model and its picture part, `mmproj-....gguf` | 1.6 GB for 0.8B, 6.6 GB for 9B |
| Finding | `model.safetensors` and `tokenizer.model` of `google/siglip2-base-patch16-224` | 1.5 GB |

`--model`, `--eyes` and `--find` name them anywhere else.

## Using it

```bash
geas memory import my-recording --in my-memory
geas memory recall "a teddy bear" --in my-memory
geas memory recall "a red toolbox" --in my-memory --last
```

```
I saw a teddy bear on 1 Jan 2027, 20:51:40, 204 s into the recording. I was at -1.9, 7.2 m on the map "bigoffice". (moment 1798816..., 93% sure, 1 picture opened)
I don't remember seeing an elephant. I opened the 6 likeliest of 411 moments.
```

A recording is a folder with `index.json`, a list of `{"t": seconds, "picture": "file.jpg", "x": metres, "y": metres}`. `x`
and `y` may be missing. `--json` gives answers for programs; without words it reads one thing to look for from each line.
To look into a memory, take something out or forget it, use the `geas-memory` program ([memory/README.md](../memory/README.md)).

## How good it is

Measured on 1 January 2027 on an M2 Max. The walk is a robot dog's, through an office and a shop, 411 pictures, much of it
dark or blurred.

| Who looks | 0.8B | 9B |
|---|---|---|
| 20 things that are in it: right | 15 | 15 |
| of those, without "may" | 13 | 11 |
| wrong place, in all / without "may" | 3 / 2 | 2 / **0** |
| 10 things that are not in it: says it saw them, in all / without "may" | 4 / 2 | 1 / **0** |
| 9 harder questions on three recordings: right | 7 | 8 |
| One picture | 0.16 s | 1.2 s |
| A thing it is very sure of | 0.2 s | 1.3 s |
| A thing that is not there | 1 s | 7.5 s |

So with the 9B, "I saw" could be trusted in this test, and "I may have seen" is for a person to check: `--json` names the
moment, and `geas-memory` gives its picture. A search alone, without looking, says that it saw all 10 of the things that
were never there.

These are small tests and not blind: the builder wrote the first 30 questions, had read the 9 (by OpenAI's Codex), and put
what to look for into words by hand. Where "may" begins (90% sure) was chosen before this run, but after seeing how sure
it had been of two wrong answers. A hidden set waits for the final test.

Bringing in a picture takes 0.035 s.

Checked against others: SigLIP2's numbers for 30 pictures point the same way as in PyTorch (cosine at least 0.9999);
Qwen3.5 0.8B is as sure as in PyTorch to within 0.006 (6 looks), and the 9B as sure as in llama.cpp to within 0.0024 (45
looks), at the same speed.

## Good to know

- The place is where the **robot** was, not where the thing was.
- "I don't remember seeing" is not "it was not there". It opens 6 pictures (`--looks`), not all of them.
- It can still be wrong both ways, more often with the small model. It says how sure it is.
- Pictures never leave the computer. An address of a picture in a message is refused, not fetched.
- Looking at a picture does not disturb a conversation that the same model is having.
- Only Qwen3.5 and the base size of SigLIP2 were tested.
