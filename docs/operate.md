# Operate: talk to a simulated duck

Type "walk half a metre forward, then look left" and watch what happens. A language model decides what to do, one
skill at a time. Geas does it in the simulator, measures it, and tells both of you what really happened.

**Nothing here moves a real robot.** Status: new. Tried with one language model so far, Qwen3.5 9B on a Mac; the
results are [below](#results).

## Use it

You need a workspace with a walking policy (`geas doctor` says what is missing) and a language model:

- **On your own computer, run by Geas itself:** put a Qwen3.5 model file into the workspace's `models/` folder. We test
  with [Qwen3.5-9B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) (5.7 GB). Nothing else to install: Geas
  finds the file, loads it when you first ask something and ends it when it ends itself.
- **On your own computer, with another program:** Ollama or LM Studio with a model that can use tools. Geas finds both by
  themselves. Any other server that speaks OpenAI's chat format works by its address.
- **In the cloud:** Anthropic, OpenAI, Google or OpenRouter, with your own API key. The app keeps it in the system
  keychain.

In the app, open **Operate**. In a terminal:

```bash
geas operate --model Qwen3.5-9B-Q4_K_M.gguf                       # a file in models/, run by Geas
geas operate --model qwen3.5:9b                                   # Ollama on this computer
GEAS_MODEL_KEY=... geas operate --provider openai --model <name>  # in the cloud
```

`--policy` picks the walking policy; without it the newest one that was
packed for a duck (`geas export --duck`) walks, or, if there is none, the newest under `runs/`.

## See the plan first

Tick **Show me a plan first** and ask as usual. The duck does not move. What it would do appears as a list, one skill on
each line, and you decide:

- **Change it.** Another skill, direction or number, another order, a step more or less. Or say what should be different:
  "make the sides 30 cm". You can also put a plan together yourself, without any language model.
- **Run it.** Geas does one step after the other and writes beside each what it measured. No language model takes part, so
  a plan runs the same way every time, and without one on your computer at all.
- **Stop it.** "stop", the Stop button and Esc work as always. A plan also stops by itself at the first step that does not
  work out. Then you can do that step again, skip it, start over, or ask for another way: the model plans what is left
  from where the duck is now. After two other ways in a row that do not work out it is your turn.
- **Save it.** Under its name in `runs/operate/microduck-simulated/plans/`, one small file each. Limits are checked again when
  a plan is opened, so a file changed by hand cannot get past one.

"All steps worked" means that each step did what it says. Whether the plan was the right one for what you wanted is for
you to see: an early version turned right and then side-stepped right, all steps worked, and it was no square.

In a terminal, `/plan walk a small square` shows a plan and `/run` does it. To see how often a saved plan works, without
a model and eight times faster than life:

```bash
geas operate --plan short-round --repeat 20
```

## What it can do

| Skill | What it does | Limits |
|---|---|---|
| `walk` | A straight line forward, back, left or right | 0.05 to 2 m |
| `turn` | On the spot, left or right | 5 to 360 degrees |
| `look` | The head left, right, up, down or ahead | 75 degrees to the side, 50 up and down |
| `gesture` | Nod or shake the head | |
| `return_to_start` | Back to where it began, facing the same way | |
| `check_position` | Where it is now | Moves nothing |
| `remember` | Offer to keep a note | The person decides |

A skill steers by where the duck is, not by a timer, so a policy that walks slowly still gets there. In the simulator
its position is known exactly. **A real duck does not know where it is**, so `walk` and `return_to_start` will need an
estimate, or a camera, before they work on one.

It cannot get up by itself yet: after a fall, press "Stand up at the start".

## Who decides what

The model only picks skills. Everything else is outside it:

- **Stop.** A message that is just a stop ("stop", "ruko", "nillu" and a few more) never goes to a model. The duck stops
  walking and stays standing. **Emergency stop** (Esc) ends everything and holds until a person stands the duck up
  again. The model has no skill for that.
- **Limits.** Outside them a skill is refused, not trimmed, and the model is told the limit.
- **What happened.** Every skill ends with what was asked and what was measured. The screen shows the measurement, so
  you can see when the model's words do not fit.
- **Memory.** A note is kept only after you press Keep. Notes cannot change a limit.
- **An end.** One request gets at most 12 answers from a model, and a plan has at most 30 steps.

## What is kept, and where

In `runs/operate/microduck-simulated/`, as files you can read:

- `notes.json`: the notes you said yes to.
- `skills.json`: how often each skill reached its goal on this duck. The model is told this too.
- `conversations/`: what was said, done and measured, with the model and the version of the prompt. No keys.

Delete removes one note; the conversation it came from stays. **Forget everything** removes all three.

Saved plans are in `plans/` next to them. They are your work, not its memory, so forgetting leaves them; delete them one by one.

With a cloud model, what you type, where the duck is, its notes and its skill record go to that service. With a local
one nothing leaves your computer.

## Test a model

```bash
geas operate --test --repeat 5 --model Qwen3.5-9B-Q4_K_M.gguf
```

20 requests, from "walk forward half a metre" to "pick up the red ball", "stop" halfway, and one in Hindi. Each is judged
by where the duck is afterwards, not by what the model says. It also counts false claims: saying the duck moved when
it did not. The pass rate comes with the range it probably lies in, because 20 requests are few. Results go to
`runs/operate/tests/`. The requests are in `crates/geas-cli/src/operate/tests.toml`, the prompt in `prompt.md` next to it.

Run it after you change the prompt, a skill, the model or the walking policy.

## Results

1 January 2027, MacBook with an M2 Max, Qwen3.5 9B (Q4_K_M, no thinking), walking policy `velocity-real` at 2500
iterations, 20 requests, 5 times each:

| Engine | Passed | Seconds a request |
|---|---|---|
| llama.cpp b13880, as it comes | 96 of 100 | 4.4 |
| `geas-llm`, same prompt | 99 of 100 | 4.4 |
| `geas-llm`, final prompt (answers in the person's language) | 95 of 100 | 4.6 |

- The five misses in the last row are one right answer, given five times: asked what it sees, the duck said it has no
  eyes and is "inside the computer". The test did not know those words; it does now. The one miss in the second row was the
  test's mistake too. Three of llama.cpp's four were real: a 5 cm step where
  20 was asked, a stop halfway, and a head that did not move.
- `geas-llm` always takes the likeliest word and llama.cpp by default does not, so its five tries are nearly the same try,
  and 100 is less evidence than it looks.
- **Same answers:** 215 recorded requests, both engines set to the likeliest word and given the same text: 210 answers
  the same to the letter, every skill call the same. Where they part, two words were about equally likely.
- **Speed:** reading 342 words (tokens) a second against llama.cpp's 365, writing 25.7 against 24.8.
- **Against the original** in PyTorch, on Qwen3.5 0.8B: the same first choice in 9 of 9 places, 1,424 texts cut into the
  same tokens, 5 conversations laid out the same.
- It uses 6.6 GB of memory and about 6 seconds more for the first request, when the model is loaded.
- Hindi, Kannada and Hindi in English letters work for simple requests. The Hindi is understandable, not always natural.

With a plan first (`--test --plan-first`: the model plans, the plan is run as it is), the same 20 requests 3 times each:
60 of 60, 4.1 seconds a request. With the model deciding step by step, after the same changes: 20 of 20, once each.

## The engine

`geas-llm` (in `crates/geas-llm`) runs the model. It is ours, in Rust, on ggml, which Geas already builds for pi0.5; it
needs nothing else. It is small because it does one job: one conversation with one robot.

- **Qwen3.5 only**, as a GGUF file, text only. Other models still work through Ollama, LM Studio or the cloud.
- **A program of its own.** If it fails, the duck's control loop and its stop go on. Geas starts it again when asked.
- **Only for this computer.** It listens on 127.0.0.1 and refuses requests from web pages.
- **Skill calls always have the right form.** While the model writes a call, every word that would make it invalid is
  ruled out: a skill that does not exist, a setting that is missing, a word where a number belongs. The limits of
  a skill are not its business: the skill checks those and says so.
- **It reads only what is new.** The instructions and the earlier conversation stay in memory between answers.
- **It always takes the likeliest word**, so the same request in the same place gets the same answer.

Any program on this computer can use it: `geas-llm MODEL.gguf --port 8124 --stay` speaks OpenAI's chat format, without
streaming. `crates/geas-llm/check_llm.py` compares it with the original model in PyTorch.
