# Operate: talk to a simulated duck

Type "walk half a metre forward, then look left" and watch what happens. A language model decides what to do, one
skill at a time. Geas does it in the simulator, measures it, and tells both of you what really happened.

**Nothing here moves a real robot.** Status: new, and so far run with a scripted model only.

## Use it

You need a workspace with a walking policy (`geas doctor` says what is missing) and a language model:

- **On your own computer:** install [Ollama](https://ollama.com) or LM Studio, get a model that can use tools and start
  it. Geas finds both by themselves. Any other server that speaks OpenAI's chat format works by its address.
- **In the cloud:** Anthropic, OpenAI, Google or OpenRouter, with your own API key. The app keeps it in the system
  keychain.

In the app, open **Operate**. In a terminal:

```bash
geas operate --model qwen3.5:9b                                   # Ollama on this computer
GEAS_MODEL_KEY=... geas operate --provider openai --model <name>  # in the cloud
```

`--policy` picks the walking policy; without it the newest one under `runs/` walks.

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
- **An end.** One request gets at most 12 answers from a model.

## What is kept, and where

In `runs/operate/microduck-simulated/`, as files you can read:

- `notes.json`: the notes you said yes to.
- `skills.json`: how often each skill reached its goal on this duck. The model is told this too.
- `conversations/`: what was said, done and measured, with the model and the version of the prompt. No keys.

Delete removes one note; the conversation it came from stays. **Forget everything** removes all three.

With a cloud model, what you type, where the duck is, its notes and its skill record go to that service. With a local
one nothing leaves your computer.

## Test a model

```bash
geas operate --test --repeat 5 --model qwen3.5:9b
```

20 requests, from "walk forward half a metre" to "pick up the red ball", "stop" halfway, and one in Hindi. Each is judged
by where the duck is afterwards, not by what the model says. It also counts false claims: saying the duck moved when
it did not. The pass rate comes with the range it probably lies in, because 20 requests are few. Results go to
`runs/operate/tests/`. The requests are in `crates/geas-cli/src/operate/tests.toml`, the prompt in `prompt.md` next to it.

Run it after you change the prompt, a skill, the model or the walking policy.
