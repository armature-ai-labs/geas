# What a robot saw: `geas memory`

Ask when and where something was seen, and get an answer that was looked at, not guessed. Everything runs on your computer.

**Early.** It answers questions about recordings that you bring in. No robot fills a memory by itself yet, and the Geas app
has no screen for it.

## How it answers

1. Your words and every stored picture are turned into numbers that can be compared ([SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224)).
   That finds the likeliest pictures. It always finds some, also of things that were never there. Of pictures taken within
   a second of each other, it takes the sharpest.
2. So each of them is opened, and a language model that can see (Qwen3.5) is asked whether the thing is in it.
3. If it is in none of them, the answer is that it does not remember seeing one. If the model is less than 90% sure, the
   answer says "I may have seen".

With `geas memory ask`, the language model first turns a whole question into such a search. Time and place in the answer
always come from the recording, never from the model. A colour or another detail is read off the picture that was found. A
number has to come out the same in two pictures, because the models guess: of one cabinet with ten drawers, the 9B counted
10, 8, 12, 7 and 5.

`--first` and `--last` then go on to the pictures around it, until the thing is out of view.

## The map

A search finds one picture at a time. To say how many sofas there are in a building, or where one stands, Geas needs to know
which things are the same. `geas memory map` prepares that:

1. From each place and direction it takes one picture, the sharpest, and the language model lists the things in it, each with
   a box around it. This is kept with the moment, and forgotten with it.
2. Where a thing stands is then worked out without a model. The camera's place and lens turn a box into a direction, and the
   directions from several pictures cross where the thing is. Things of one kind that fit one place are one thing.

The list (`geas memory things`) is a hint, not an answer: it has mistakes in it, most of all from dark pictures. For a
question, each thing on it is looked at before it counts.

It needs to know where the camera was, and it needs the 9B: the 0.8B cannot do this.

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
geas memory ask "What colour was the sofa?" --in my-memory
geas memory map --in my-memory
geas memory ask "How many robots did you see?" --in my-memory
```

```
I saw a teddy bear on 1 Jan 2027, 20:51:40, 204 s into the recording. I was at -1.9, 7.2 m on the map "bigoffice". (moment 1798816..., 93% sure, 1 picture opened)
I don't remember seeing an elephant. I opened the 6 likeliest of 411 moments.
The sofa is brown. I saw the sofa on 1 Jan 2027, 21:38:10, 76 s into the recording. ...
I know of 4, in 4 places: 2.8, 7.8 m; -2.8, 8.9 m; -4.0, 3.0 m; -3.1, 4.1 m.
```

A recording is a folder with `index.json`, a list of `{"t": seconds, "picture": "file.jpg", "x": metres, "y": metres}`. `x`
and `y` may be missing. For the map, each entry also needs `"camera": {"at": [x, y, z], "turn": [x, y, z, w]}`: where the
camera was, in metres with z up, and how it was turned, as a quaternion from the camera (x right, y down, z ahead) to the
room. And beside it a file `camera.json` with the lens: `{"f": [x, y], "c": [x, y], "size": [1280, 720], "k": [...]}`, in
pixels; `k` are the four numbers of OpenCV's fisheye model, for a wide lens only.
 `--json` gives answers for programs; without words it reads one thing to look for, or one question, from each line.
To look into a memory, take something out or forget it, use the `geas-memory` program ([memory/README.md](../memory/README.md)).

## How good it is

Measured on 1 January 2027 on an M2 Max. The walk is a robot dog's, through an office and a shop, 411 pictures, much of it
dark or blurred.

| Who looks | 0.8B | 9B |
|---|---|---|
| 20 things that are in it: right | 16 | 16 |
| of those, without "may" | 13 | 10 |
| wrong place, in all / without "may" | 1 / 1 | 1 / **0** |
| 10 things that are not in it: says it saw them, in all / without "may" | 4 / 1 | 1 / **0** |
| 9 harder questions on three recordings, put into words to look for by hand: right | 8 | 8 |
| One picture | 0.16 s | 1.2 s |
| A thing it is very sure of | 0.2 s | 1.3 s |
| A thing that is not there | 1 s | 7.5 s |

Whole questions, as they were written (`geas memory ask`), on the three recordings:

| | 0.8B | 9B |
|---|---|---|
| Where (3) | 2 | 3 |
| When (3) | 3 | 2 |
| What it looked like (4) | 2 | 3 |
| How many (2) | 0 | 1, and "I am not sure how many" |
| Was it there at all, when it was not (3) | 2 | 2, and "I may have seen" a piano |
| **Right, of 15** | **9** | **11** |
| Usual time | 1.6 s | 10 s |

Use the 9B for whole questions. The small model often misunderstands what is asked.

With the map (9B, 2 January 2027; the three walks are 1, 5 and 9 minutes long):

| | Without the map | With the map |
|---|---|---|
| "How many … did you see?", 13 things, counted by eye: right | 7 | **10** |
| The same 15 questions: right | 11 | 9 |
| 20 things that are in it: right / 10 that are not: says it saw them | 16 / 1 | 17 / 1 |
| How far a thing is from where the map has it, if seen more than once | | 0.6, 0.7 and 0.9 m in the middle case |
| To read a walk once | | 8 seconds a view: 6, 20 and 45 minutes |

Without the map it says "1 robot" for all three walks; there are 4 in the first, and the map has those 4. What is wrong with
the map: 11 sofas for about 6 or 7, 4 fridges for 2 or 3, and 2 robots for 3 to 5 in the dark walk.

Of the two questions lost, one is not lost: it saw a guitar 20 seconds before the time in the answers, and it is there in the
picture. The other is a row of seven lids, counted as 8 in two pictures: two that agree can both be wrong.

The distances were measured with the robot's laser scans, which the map does not use. They grow with the walk, because the
robot itself gets lost: after six minutes this one believed that two sofas stood 2.5 m from where it had left them. The map
allows for half a metre a minute. A robot that corrects its own place will do better.

So with the 9B, "I saw" could be trusted in this test, and "I may have seen" is for a person to check: `--json` names the
moment, and `geas-memory` gives its picture. A search alone, without looking, says that it saw all 10 of the things that
were never there.

These are small tests and not blind: the builder wrote the first 30 questions, and had read the 15 (by OpenAI's Codex; the
9 are among them) and changed what the models are told after seeing their first answers to them. The things to count were chosen and counted by the builder, from
small pictures, before the map's answers were seen (for the first walk, after), and two faults were mended after the first
run (8 of 13). Where "may" begins (90% sure) was chosen before this run, but after seeing how sure
it had been of two wrong answers. A hidden set waits for the final test.

Bringing in a picture takes 0.04 s. A memory made before sharpness was measured works, but has to be made again to use it.

Checked against others: SigLIP2's numbers for 30 pictures point the same way as in PyTorch (cosine at least 0.9999);
Qwen3.5 0.8B is as sure as in PyTorch to within 0.006 (6 looks), and the 9B as sure as in llama.cpp to within 0.0024 (45
looks), at the same speed.

## Good to know

- "I was at" is where the **robot** was. "It was at about" is where the thing was, and only comes from the map.
- A count is of what the robot saw and the map tells apart. Things in long rows, such as bottles on a shelf, it gets wrong.
- `geas memory map` can be stopped; it goes on where it was.
- "I don't remember seeing" is not "it was not there". It opens 6 pictures (`--looks`), not all of them.
- Ask about one thing at a time. Questions in other languages can work (Hindi was tried once); the answers are in English.
- Ask for the colour of a thing that was not there, and if it believes it may have seen one, it names a colour too. It then
  says "If that is it".
- It can still be wrong both ways, more often with the small model. It says how sure it is.
- Pictures never leave the computer. An address of a picture in a message is refused, not fetched.
- Looking at a picture does not disturb a conversation that the same model is having.
- Only Qwen3.5 and the base size of SigLIP2 were tested.
