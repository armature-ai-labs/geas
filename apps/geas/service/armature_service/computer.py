"""How well a duck's own computer keeps up: step rate, late steps, heat and slow-downs over a few minutes.

Reads the state the duck's Studio already sends to any open page (its /ws stream). It sends page heartbeats and
nothing else: no command, no sign-in, no change on the duck. What the duck does not report is listed, not guessed.
"""
import asyncio
import json
import math
import time

import aiohttp

from . import ducks

MIN_S = 30                  # Less than this says nothing
FULL_S = 300                # A pass needs this long: heat builds up over minutes
MAX_MINUTES = 30
STALE_MS = 8000             # The duck's Studio asks its control program for these numbers every 2 s
QUIET_S = 10.0              # No fresh reading for this long: a gap
GIVE_UP_S = 45.0            # and for this long: stop the check
HOT_C = 80.0                # Where the duck's own Studio starts to warn
POLICY_RUNS = ("policy", "walking")   # The duck's words for a policy in control, standing or stepping
NOT_REPORTED = ["how long reading sensors, thinking and moving the servos each take", "memory used"]


def num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def sample(state, t):
    """One reading from a Studio state message, or None when it carries no fresh loop numbers."""
    if not isinstance(state, dict) or state.get("t") != "state":
        return None
    age = num(state.get("health_age_ms"))
    loop = state.get("loop") if isinstance(state.get("loop"), dict) else {}
    hz, target, missed = num(loop.get("hz")), num(loop.get("target")), num(loop.get("missed"))
    if age is None or age > STALE_MS or hz is None or not target or target <= 0 or missed is None or missed < 0:
        return None
    cpu = state.get("cpu") if isinstance(state.get("cpu"), dict) else {}
    posture = state.get("posture")
    return {"t": round(t, 2), "hz": hz, "target": target, "missed": int(missed), "c": num(cpu.get("c")),
            "slowed": cpu.get("throttled") if isinstance(cpu.get("throttled"), bool) else None,
            "posture": posture[:40] if isinstance(posture, str) else None}


def summarise(samples):
    """What a list of readings shows. Late steps are counted between readings, so a restart is not a jump."""
    if len(samples) < 2:
        return None
    late = restarts = 0
    covered = expected = policy = gaps = 0.0
    minutes = {}
    for a, b in zip(samples, samples[1:]):
        dt = b["t"] - a["t"]
        if dt <= 0:
            continue
        if b["missed"] < a["missed"]:
            restarts += 1                       # Its counter went back: the control program started again
            continue
        if dt > QUIET_S:
            gaps += dt                          # The count is cumulative, but nobody watched: leave it out
            continue
        covered += dt
        expected += dt * b["target"]
        late += b["missed"] - a["missed"]
        minutes[int(b["t"] // 60)] = minutes.get(int(b["t"] // 60), 0) + b["missed"] - a["missed"]
        if a["posture"] in POLICY_RUNS and b["posture"] in POLICY_RUNS:
            policy += dt
    rates = sorted(s["hz"] for s in samples)
    temps = [s["c"] for s in samples if s["c"] is not None]
    slowed = [s["slowed"] for s in samples if s["slowed"] is not None]
    return {
        "seconds": round(covered, 1), "gaps_s": round(gaps, 1), "restarts": restarts, "readings": len(samples),
        "target_hz": samples[-1]["target"], "hz": round(sum(rates) / len(rates), 2), "lowest_hz": round(rates[0], 2),
        "steps": round(expected), "late": late,
        "late_by_minute": [minutes.get(m, 0) for m in range(int(samples[-1]["t"] // 60) + 1)],
        "start_c": temps[0] if temps else None, "end_c": temps[-1] if temps else None, "max_c": max(temps) if temps else None,
        "slowed_share": round(sum(slowed) / len(slowed), 3) if slowed else None,
        "policy_s": round(policy, 1),
    }


def verdict(s):
    """keeps_up / so_far / no_policy / watch / too_slow / unknown, with the reasons in plain words."""
    if not s or s["seconds"] < MIN_S:
        return {"level": "unknown", "title": "Not enough readings yet",
                "why": [f"Geas needs at least {MIN_S} seconds of readings from the duck."]}
    late = s["late"] / s["steps"] if s["steps"] else 0.0
    slow = s["hz"] < 0.95 * s["target_hz"]
    dips = s["lowest_hz"] < 0.95 * s["target_hz"]
    bad, watch = [], []
    if slow:
        bad.append(f"It makes {s['hz']:.1f} steps a second instead of {s['target_hz']:g}.")
    elif dips:
        watch.append(f"The rate dipped to {s['lowest_hz']:.1f} steps a second.")
    if late > 0.01:
        bad.append(f"{100 * late:.1f}% of its steps took longer than their time slot.")
    elif late > 0.001:
        watch.append(f"{s['late']} of {s['steps']:,} steps took longer than their time slot.")
    if s["slowed_share"]:
        bad.append(f"The chip slowed itself down because of heat for {100 * s['slowed_share']:.0f}% of the check.")
    elif s["max_c"] is not None and s["max_c"] >= HOT_C:
        watch.append(f"The chip reached {s['max_c']:.0f} °C. It slows itself down when it gets too hot.")
    if s["restarts"]:
        watch.append("The duck's control program restarted during the check.")
    if s["gaps_s"] > 0.1 * (s["seconds"] + s["gaps_s"]):
        watch.append(f"No readings for {s['gaps_s']:.0f} s of the check. Is the Wi-Fi weak?")
    if bad:
        return {"level": "too_slow", "title": "The duck's computer does not keep up", "why": bad + watch}
    if watch:
        return {"level": "watch", "title": "It keeps up, with something to watch", "why": watch}
    if s["policy_s"] < MIN_S:
        return {"level": "no_policy", "title": "Keeps up, but no policy was running",
                "why": [f"A policy ran for {s['policy_s']:.0f} s of this check. Check again with one running to be sure."]}
    if s["seconds"] < FULL_S:
        return {"level": "so_far", "title": "Keeps up so far",
                "why": ["This was a short look, and heat builds up over minutes. Run the 10-minute check to be sure."]}
    return {"level": "keeps_up", "title": "Fast enough. Nothing to fit.",
            "why": ["A smaller or faster model would not help this duck."]}


def report(samples, at, minutes):
    s = summarise(samples)
    return {"at": at, "minutes": minutes, "summary": s, "verdict": verdict(s), "not_reported": NOT_REPORTED,
            "samples": [[x["t"], x["hz"], x["missed"], x["c"]] for x in samples]}


async def read(host, on_sample, seconds, clock=time.monotonic):
    """Follow a duck's state for `seconds`. Returns None when done, or why it stopped early."""
    base = f"http://{host}:{ducks.PORT}"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, connect=5, sock_connect=5)) as s:
        async with s.get(f"{base}/api/session", timeout=aiohttp.ClientTimeout(total=5)) as r:
            if r.status == 401:
                return "This duck's Studio has a password. Geas can only read ducks without one for now."
            if r.status != 200:
                return f"The duck's Studio answered with an error ({r.status})."
        async with s.ws_connect(f"{base}/ws", origin=base, max_msg_size=1 << 22) as ws:
            start = clock()
            last = None

            async def heartbeats():
                while True:
                    await ws.send_json({"t": "hb", "route": "/geas", "visible": True, "pad_visible": False})
                    await asyncio.sleep(2)

            beat = asyncio.create_task(heartbeats())
            try:
                while True:
                    now = clock()
                    if now - start >= seconds:
                        return None
                    if now - (last or start) > GIVE_UP_S:
                        return "The duck stopped reporting its step rate. Is its control program running?"
                    try:
                        msg = await ws.receive(timeout=max(0.05, min(5.0, seconds - (now - start))))
                    except (asyncio.TimeoutError, TimeoutError):
                        continue
                    if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED,
                                    aiohttp.WSMsgType.ERROR):
                        return "The duck closed the connection."
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    try:
                        state = json.loads(msg.data)
                    except ValueError:
                        continue
                    now = clock()
                    x = sample(state, now - start)
                    # The state comes 10 times a second, the numbers in it change every 2 s: keep one a second.
                    if x and (last is None or now - last >= 1.0):
                        last = now
                        on_sample(x)
            finally:
                beat.cancel()


class Checks:
    """One check at a time per duck; the last finished one is kept on this computer."""

    def __init__(self, folder, log):
        self.folder, self.log = folder, log
        self.running = {}

    def _path(self, duck_id):
        return self.folder / f"{duck_id}.json"

    def last(self, duck_id):
        try:
            return json.loads(self._path(duck_id).read_text())
        except (OSError, ValueError):
            return None

    def view(self, duck_id):
        r = self.running.get(duck_id)
        live = None
        if r:
            live = {"elapsed": round(time.monotonic() - r["t0"], 1), "minutes": r["minutes"],
                    **report(r["samples"], r["at"], r["minutes"])}
        return {"running": live, "last": self.last(duck_id)}

    def start(self, duck, minutes):
        if duck["id"] in self.running:
            raise ValueError("A check is already running")
        m = num(minutes)
        if m is None or not 0.5 <= m <= MAX_MINUTES:
            raise ValueError(f"Choose between half a minute and {MAX_MINUTES} minutes")
        run = {"samples": [], "t0": time.monotonic(), "at": time.time(), "minutes": m}
        self.running[duck["id"]] = run
        run["task"] = asyncio.create_task(self._run(dict(duck), run))

    async def _run(self, duck, run):
        why = None
        try:
            why = await read(duck["host"], run["samples"].append, run["minutes"] * 60)
        except asyncio.CancelledError:
            why = "Stopped before the end."
        except (aiohttp.ClientError, asyncio.TimeoutError, TimeoutError, OSError):
            why = f"Can't reach {duck['host']}." if not run["samples"] else "Lost the connection to the duck."
        finally:
            self.running.pop(duck["id"], None)
        r = {**report(run["samples"], run["at"], run["minutes"]), "stopped": why}
        if r["summary"] or not self.last(duck["id"]):       # A check that read nothing never replaces one that did
            self._save(duck["id"], r)
        else:
            self._save(duck["id"], {**self.last(duck["id"]), "failed_since": why})
        self.log.add(f"Computer check of {duck['nickname']}: {r['verdict']['title']}" + (f" ({why})" if why else ""),
                     level="info" if r["verdict"]["level"] in ("keeps_up", "so_far", "no_policy") else "warn", device=duck["nickname"], source="check")

    def _save(self, duck_id, r):
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self._path(duck_id).with_suffix(".tmp")
        tmp.write_text(json.dumps(r))
        tmp.replace(self._path(duck_id))

    async def stop(self, duck_id):
        r = self.running.get(duck_id)
        if r:
            r["task"].cancel()
            await asyncio.gather(r["task"], return_exceptions=True)
        return bool(r)

    async def close(self):
        for duck_id in list(self.running):
            await self.stop(duck_id)

    def forget(self, duck_id):
        self._path(duck_id).unlink(missing_ok=True)
