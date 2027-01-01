# SPDX-License-Identifier: Apache-2.0
"""Compare geas-llm with the original model in PyTorch (needs torch and transformers, as in .venv-piref).
check_llm.py LLM_CHECK MODEL.gguf HF_FOLDER [--tokens-only]"""
import glob, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
check, gguf, hf = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(hf)
def ours(mode, items): return [json.loads(l) for l in subprocess.run([check, gguf, mode], input="\n".join(json.dumps(i) for i in items), capture_output=True, text=True, check=True).stdout.splitlines()]

texts = ["Walk half a metre, then turn left 90 degrees!", "आधा मीटर आगे चलो। बच्चा कहाँ है?", "ಅರ್ಧ ಮೀಟರ್ ಮುಂದೆ ಹೋಗು", "அரை மீட்டர் முன்னே போ", "అర మీటరు ముందుకు నడు", "半メートル前に歩いて、それから左を見て。",
         "  two  spaces\t\ttabs\r\n\r\nlines \n  end  ", "I'LL it's we've DON'T 'sup", "x=1234567.89; // ½ ² Ⅷ ①", "🦆🤖 👩‍👩‍👧 é e\u0301"[:9], "مرحبا بالعالم", "Привет, мир!", "a" * 300, " " * 40 + "x", "\n\n\n\n", "price: ₹5,000/-"]
for f in sorted(glob.glob("docs/*.md") + glob.glob("crates/*/src/*.rs"))[:60]: texts += [x for x in Path(f).read_text().split("\n\n") if x.strip()]
got = ours("encode", texts); bad = 0
for t, g in zip(texts, got):
    w = tok(t, add_special_tokens=False, split_special_tokens=True)["input_ids"]
    if w != g and not any(s in t for s in ("<think", "<|", "tool_")):
        bad += 1
        if bad < 6: n = next((i for i, (a, b) in enumerate(zip(w, g)) if a != b), -1); print("DIFF", repr(t[:70]), [tok.decode([x]) for x in w[max(0, n - 1):n + 3]], [tok.decode([x]) for x in g[max(0, n - 1):n + 3]])
print(f"texts cut the same: {len(texts) - bad} of {len(texts)}")

tool = lambda n, p, r: {"type": "function", "function": {"name": n, "description": f"About {n}: \"yes\" & <b>", "parameters": {"type": "object", "properties": p, "required": r}}}
tools = [tool("walk", {"direction": {"type": "string", "enum": ["forward", "back"]}, "metres": {"type": "number"}}, ["direction", "metres"]), tool("home", {}, [])]
call = lambda i, n, a: {"id": i, "type": "function", "function": {"name": n, "arguments": a}}
S, U = {"role": "system", "content": " You are a duck.\nBe brief. "}, lambda t: {"role": "user", "content": t}
A = lambda t, *c: {"role": "assistant", "content": t, **({"tool_calls": list(c)} if c else {})}; R = lambda i, t: {"role": "tool", "tool_call_id": i, "content": t}
chats = [([S, U("Hi")], []), ([S, U("Hi")], tools), ([U("no system")], tools), ([S, U("go"), A("", call("1", "walk", {"direction": "back", "metres": 0.5})), R("1", "{\"result\": \"reached\"}")], tools),
         ([S, U("go"), A("On it.", call("1", "walk", {"direction": "back", "metres": 2}), call("2", "home", {})), R("1", "ok"), R("2", "not started"), A("Done."), U("again आगे"), A("", call("3", "home", {})), R("3", "x")], tools)]
as_openai = lambda ms: [{**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.dumps(c["function"]["arguments"])}} for c in m["tool_calls"]]} if "tool_calls" in m else m for m in ms]
got = ours("chat", [{"messages": as_openai(m), "tools": t} for m, t in chats])
for k, ((m, t), g) in enumerate(zip(chats, got)):
    w = tok.apply_chat_template(m, tools=t or None, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
    if w != g: n = next((i for i, (a, b) in enumerate(zip(w, g)) if a != b), min(len(w), len(g))); print("CHAT DIFF", k, n, repr(tok.decode(w[max(0, n - 8):n + 8])), "|", repr(tok.decode(g[max(0, n - 8):n + 8])))
    else: print(f"conversation {k}: the same {len(w)} tokens")
if "--tokens-only" in sys.argv: sys.exit()

import torch
from transformers import AutoModelForImageTextToText
m = AutoModelForImageTextToText.from_pretrained(hf, dtype=torch.float32).eval()
ids = got[4] + tok(Path("README.md").read_text()[:2600], add_special_tokens=False)["input_ids"]; n = 8
with torch.no_grad(): ref = m(input_ids=torch.tensor([ids])).logits[0, -n - 1:].numpy()
for extra in ([], ["--cpu"]):
    with tempfile.NamedTemporaryFile() as f:
        subprocess.run([check, gguf, "logits", f.name, "--split", str(n), *extra], input=json.dumps(ids), text=True, check=True)
        o = np.fromfile(f.name, np.float32).reshape(n + 1, -1)[:, :ref.shape[1]]
    soft = lambda x: x - np.logaddexp.reduce(x, 1, keepdims=True); p, q = soft(ref.astype(np.float64)), soft(o.astype(np.float64))
    print(f"{len(ids)} tokens {extra}: same first choice {(ref.argmax(1) == o.argmax(1)).sum()} of {n + 1}, largest difference {abs(ref - o).max():.3f} (spread of the reference {ref.std():.2f}), KL {(np.exp(p) * (p - q)).sum(1).max():.1e}")
