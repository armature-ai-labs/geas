# SPDX-License-Identifier: Apache-2.0
"""The guard: watches a duck 50 times a second, on the duck itself, and stops it when something goes wrong.

Geas sends this file to the duck over ssh and runs it there, so that it still works when the Wi-Fi does not. Geas talks
to it in lines of JSON: orders on stdin, what it sees on stdout. Nothing is installed on the duck.

It never makes the duck stand or walk. It can only send: motors off, and balancing off + ease to straight legs. It acts
only after Geas armed it. Standard library only, Python 3.11 or newer.

The limits come from simulated ducks with the zero-pose walk v2, pushed at random (docs/drive-a-duck.md):
- On its own feet the walk keeps the duck up. Without the walk, straight legs tip over in about a second. So nothing that
  can wait ends the balancing by itself: the guard asks for hands first.
- Past 20° of lean 1 duck in 20 comes back, past 30° none does. Motors that push on then only strain.
- Held in the air, the walk kicks its legs to and fro by 33 to 43°. On the floor that stayed under 22°.
"""
import json, math, os, select, signal, socket, subprocess, sys, threading, time

SOCK = os.environ.get("DUCK_SOCK", "/run/robotd.sock")  # "tcp:host:port" for tests
NOTE = os.environ.get("DUCK_GUARD_NOTE", os.path.expanduser("~/.geas-guard.json"))
LOGS = os.environ.get("DUCK_LOG", os.path.expanduser("~/duck-logs"))
LEGS = [s + k for s in ("left_", "right_") for k in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]
DRIVING = ("walk", "stand")  # robotd's words for a walk in control

# ---- limits. Angles in degrees, heat in °C, battery in volts.
START_TILT = 25.0
CUT_TILT = 30.0  # with the walk in control
TIPPED, TIPPED_FOR = 60.0, 0.5  # standing with straight legs, or sitting: lying down, not just picked up
# Leg joints, away from the standing pose: on average and the worst one.
STRAIGHT, FOLDED = (10.0, 20.0), 75.0
# The control program calls the duck sitting when this average is over 17° (0.30 rad) as it starts.
SEES_STANDING = (15.0, 50.0)
SHAKE = 25.0  # a hip there and back within half a second
#       say so, ask for hands and then motors off, motors off now
HOT = {"mouth": (None, 60.0, 70.0)}  # its beak presses against its stop all the time, so it runs warmer than the others
HOT_REST = (45.0, 55.0, 65.0)
COOLER = 3.0  # start again only this much below the limit
HANDS = 15.0  # from asking for hands to motors off
STRAIN, STRAIN_FOR = 90.0, 3.0  # a servo that pushes this hard for this long is jammed
# Volts, because nothing on the duck measures charge: its percentages are guesses from these same volts, and differ.
CHARGE = {"stand": 7.2, "other": 7.4}
LOW = 7.7  # fine to start, but say so
FLAT, FLAT_FOR = 6.9, 5.0  # with the motors pulling
LOST = 0.05  # share of servo readings that may fail before a start
QUIET, STALE = 0.5, 0.5  # no report; or the same report again and again, which the duck does when its servo cable drops out
WAIT = {"stand": 4.0, "balance": 8.0, "sit": 8.0, "rise": 8.0}  # from armed to the duck doing it
HOME_BY = 8.0


def rpc(method, params=None, long=1.0):
    with link(long) as s:
        s.sendall((json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}) + "\n").encode())
        for line in s.makefile():
            d = json.loads(line)
            if d.get("id") == 1:
                if "error" in d:
                    raise RuntimeError("%s: %s" % (method, d["error"]))
                return d.get("result") or {}
    raise RuntimeError(method + ": no answer")


def link(long):
    if SOCK.startswith("tcp:"):
        host, port = SOCK[4:].rsplit(":", 1)
        return socket.create_connection((host, int(port)), long)
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(long)
    try:
        s.connect(SOCK)
    except OSError:
        s.close()
        raise
    return s


def say(**v):
    """Telling Geas must never hold up or stop the guard."""
    try:
        line = (json.dumps(v) + "\n").encode()
        if select.select([], [1], [], 0)[1]:
            os.write(1, line)
    except (OSError, ValueError):
        pass


def event(text, bad=False):
    say(t="event", text=text, bad=bad)


def tilt_of(g):
    n = math.sqrt(sum(x * x for x in g)) or 1.0
    return math.degrees(math.acos(max(-1.0, min(1.0, -g[2] / n))))


def nice(joint):
    return joint.replace("_", " ")


def there_and_back(v):
    best = 0.0
    for s in (1, -1):
        w = [s * x for x in v]
        for i, x in enumerate(w):
            best = max(best, min(x - min(w[:i + 1]), x - min(w[i:])))
    return best


class Shake:
    """Hips that go to and fro. One quick move is a step or a push; two in a row are shaking."""

    def __init__(self):
        self.bad, self.hist = 0, []

    def step(self, t, hips):
        self.hist = [h for h in self.hist if t - h[0] <= 0.5] + [(t, hips)]
        swing = max(there_and_back([h[1][i] for h in self.hist]) for i in (0, 1))
        self.bad = self.bad + 1 if swing > SHAKE else 0
        return "it shook, with its hips going %.0f° to and fro" % swing if self.bad >= 2 else None


class Slow(threading.Thread):
    """What changes slowly: heat, battery, lost readings, which walk is in use. Read twice a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.at, self.v, self.sat_since = 0.0, {}, None
        self.reads, self.warm, self.home = [], {}, {}
        self.pushing, self.flat = {}, None

    def run(self):
        while True:
            try:
                self.look()
            except Exception as e:
                self.v = dict(self.v, error=str(e)[:200])
            time.sleep(0.5)

    def look(self):
        b, h = rpc("robot.busStatus"), rpc("robot.health")
        try:
            p = rpc("robot.policies")
        except Exception:
            p = {}
        now = time.monotonic()
        n = b.get("native") or {}
        rows = n.get("joints") or []
        rows = rows if isinstance(rows, list) else list(rows.values())
        tel = n.get("telemetry") or {}
        com = b.get("device_communication") or {}
        total = tel.get("total_reads", com.get("total_reads", 0))
        failed = tel.get("failed_reads", com.get("incomplete_timeout_reads", 0))
        by = {str(k): (v.get("timeout") or 0) + (v.get("missing") or 0) for k, v in (com.get("by_id") or {}).items()}
        if self.reads and total < self.reads[-1][1]:  # the control program started again
            self.reads = []
        self.reads = [r for r in self.reads if now - r[0] <= 5.0] + [(now, total, failed)]
        t0, r0, f0 = self.reads[0]
        names = {str(j.get("id")): j.get("name") for j in rows}
        worst = max((k for k in by if k in names), key=lambda k: by[k], default=None)
        warm = {j["name"]: j["temperature_c"] for j in rows if isinstance(j.get("temperature_c"), (int, float)) and j.get("feedback_fresh") is not False}
        # Two readings in a row, so that one wrong number does not end a walk.
        twice = {k: min(c, self.warm.get(k, c)) for k, c in warm.items()}
        self.warm = warm
        push = {j["name"] for j in rows if abs(j.get("load_raw") or 0) / 10 >= STRAIN and j.get("name") != "mouth"}
        self.pushing = {k: self.pushing.get(k, now) for k in push}
        volts = (h.get("battery") or {}).get("volts")
        self.flat = (self.flat or now) if volts and volts < FLAT else None
        walk = (b.get("loaded_models") or {}).get("walk") or {}
        bat = h.get("battery") or {}
        self.v = {
            "torque": n.get("torque_state_confirmed"), "policy_on": b.get("policy_enabled") is True, "homed": b.get("homed") is True,
            "phase": b.get("phase"), "volts": bat.get("volts"), "warm": twice, "hot_seen": warm, "names": [j.get("name") for j in rows],
            "span": now - t0, "share": (failed - f0) / (total - r0) if total - r0 >= 50 else None,
            "lost_most": {"name": names[worst], "lost": by[worst], "of": total} if worst and by[worst] else None,
            "walk": {"task": walk.get("task"), "sha": (walk.get("sha256") or "")[:12], "straight": self.zero(walk),
                     "settings": [b.get(k) for k in ("action_scale", "head_lowpass", "legs_lowpass")]},
            # Motor current as the servo reports it, in its usual steps of 6.5 mA, and how hard it drives in percent. Not
            # checked against a meter. What a servo takes from the battery is about one times the other.
            "power": {j["name"]: [j.get("volts"), abs(j.get("current_raw") or 0) * 6.5, abs(j.get("load_raw") or 0) / 10, warm.get(j["name"])] for j in rows},
            "sitting": p.get("sitting") is True or self.woke_up_sitting(),
        }
        self.at = now

    def zero(self, walk):
        """Whether this walk stands with straight legs. Also reads its standing pose."""
        path = walk.get("path")
        if path and self.home.get("path") != path:
            pose = {}
            try:
                with open(os.path.join(os.path.dirname(path), "deployment-contract.json"), encoding="utf-8") as f:
                    pose = {j["name"]: math.degrees(j["home_rad"]) for j in json.load(f)["model"]["joints"]}
            except (OSError, ValueError, KeyError, TypeError):
                pass
            self.home = {"path": path, "pose": pose}
        return "zeropose" in (walk.get("task") or "").lower().replace("-", "")

    def woke_up_sitting(self):
        """The control program decides once, when it starts, whether the duck is sitting. Only its log says so."""
        if "DUCK_SOCK" in os.environ:
            return os.path.exists(NOTE + ".sitting")
        pid = subprocess.run(["systemctl", "show", "robotd", "-p", "MainPID", "--value"], capture_output=True, text=True, timeout=3).stdout.strip()
        if self.sat_since is None or self.sat_since[0] != pid:
            log = subprocess.run(["journalctl", "_PID=" + pid, "--no-pager", "-o", "cat"], capture_output=True, text=True, timeout=5)
            # It is written in the first seconds, so look again until the program has been up for a while.
            found = "seated boot detected" in log.stdout
            if not found and not (self.v.get("phase") == "control" and log.stdout):
                return False
            self.sat_since = (pid, found)
        return self.sat_since[1]


class Guard:
    def __init__(self):
        self.slow = Slow()
        self.buf = b""
        self.orders = b""
        self.geas = True
        self.phase = "off"  # off, on, armed, rising, standing, balance, sit, easing
        self.kind, self.armed_at, self.since, self.why = None, 0.0, 0.0, None
        self.was = "off"  # the phase before it was armed
        self.shake, self.start, self.ends_at, self.ending, self.warned = Shake(), {}, None, None, None
        self.names, self.q, self.g, self.policy, self.tilt = [], [], [], None, None
        self.fresh = self.seen = 0.0
        self.last, self.tipped, self.lying, self.blind, self.log, self.sum = None, 0, None, False, [], {}
        self.sock = None
        self.told = 0.0

    # ---- what it sees

    def legs(self):
        """How far each leg joint is from the standing pose of the walk in use."""
        home = self.slow.home.get("pose") or {}
        return {k: math.degrees(x) - home.get(k, 0.0) for k, x in zip(self.names, self.q) if k in LEGS}

    def position(self):
        d = self.legs()
        if len(d) != 10:
            return None, None, None
        mean, worst = sum(map(abs, d.values())) / 10, max(d, key=lambda k: abs(d[k]))
        where = "folded" if abs(d[worst]) > FOLDED else "straight" if mean <= STRAIGHT[0] and abs(d[worst]) <= STRAIGHT[1] else "bent"
        return where, mean, (worst, d[worst])

    def heat(self, level, under=0.0):
        """The servo furthest over its limit, if one is."""
        limit = lambda k: HOT.get(k, HOT_REST)[level] or 1000.0
        over = [(c - limit(k) + under, k, c, limit(k)) for k, c in (self.slow.v.get("warm") or {}).items()]
        top = max(over, default=None)
        return top[1:] if top and top[0] >= 0 else None

    def reading(self):
        now = time.monotonic()
        return now - self.slow.at < 2.5 and now - self.seen < 1.0 and not self.blind

    def no(self, kind):
        """Why this move may not start now. None: it may."""
        v = self.slow.v
        if not self.reading():
            return "The guard gets no fresh readings from the duck."
        if kind not in WAIT:
            return "The guard does not know this move."
        if v["phase"] not in (None, "control"):
            return "The duck's control program is still starting."
        on = v["torque"] is True
        if kind == "stand" and v["torque"] is not False:
            return "Its motors are already on." if on else "The duck does not say whether its motors are off."
        if kind != "stand" and not on:
            return "Stand it up first."
        if kind == "balance" and not v["homed"]:
            return "It is not in its standing pose yet."
        if kind != "rise" and v["policy_on"]:
            return "The walk is already in control." if on else "Its walk is still switched on although its motors are off. Press E-STOP once."
        if kind == "stand":
            if v["sitting"]:
                return "The duck was switched on with folded legs, so it thinks it is sitting. Straighten its legs, then restart its control program."
            where, _, worst = self.position()
            if where is None:
                return "The guard can't read all ten leg joints."
            if where == "folded":
                return "Its legs are folded (%s is %.0f° away). Straighten them by hand first." % (nice(worst[0]), abs(worst[1]))
        if kind in ("sit", "rise") and v["walk"]["straight"]:
            return "Sitting was made for ducks that stand with bent legs. This walk stands with straight legs, so sitting is not safe with it."
        if kind != "rise" and self.tilt > START_TILT:
            return "It leans %.0f°. Hold it upright." % self.tilt
        hot = self.heat(1, COOLER)
        if hot:
            return "Its %s servo is at %.0f °C. Let it cool below %.0f °C." % (nice(hot[0]), hot[1], hot[2] - COOLER)
        need = CHARGE.get(kind, CHARGE["other"])
        if not v["volts"]:
            return "The duck does not report its battery."
        if v["volts"] < need:
            return "The battery is at %.1f V. %s needs %.1f V or more, so charge it first." % (v["volts"], "Standing up" if kind == "stand" else "Balancing and walking", need)
        if v["share"] is None or v["span"] < 2.5:
            return "Still checking the servo cables. This takes 3 seconds."
        if v["share"] > LOST:
            return "%.0f%% of the servo readings get lost, so a cable is probably loose. %s" % (
                v["share"] * 100, "Look at the %s first." % nice(v["lost_most"]["name"]) if v["lost_most"] else "")
        return None

    # ---- what it can do

    def ease(self, why, bad=True):
        """Balancing off, then ease to straight legs over 2 s and hold them. Motors stay on. Both go out together, so that
        the legs do not jump there first. For a duck in somebody's hands or its stand: on its own feet it would tip."""
        self.why = why
        self.mark("stop: " + why)
        try:
            with link(0.5) as s:
                s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"robot.enable","params":{"on":false,"toggle":false}}\n'
                          b'{"jsonrpc":"2.0","id":2,"method":"robot.init","params":{}}\n')
                got = {}
                for line in s.makefile():
                    d = json.loads(line)
                    got[d.get("id")] = d
                    if 1 in got and 2 in got:
                        break
            if any("error" in got[i] or (got[i].get("result") or {}).get("accepted") is False for i in (1, 2)):
                raise RuntimeError("the duck refused")
        except Exception as e:
            return self.cut("easing failed (%s)" % e)
        event("The walk is off: %s. Its legs are straight and its motors on, so keep holding it." % why, bad)
        self.finish()
        self.to("easing")

    def cut(self, why, bad=True):
        """Motors off, and keep asking until the duck confirms it."""
        self.why = why
        event("Motors off: %s." % why, bad)
        t0, ok = time.monotonic(), False
        while not ok and time.monotonic() - t0 < 30:
            try:
                rpc("robot.relax", long=0.5)
                time.sleep(0.05)
                ok = (rpc("robot.busStatus", long=0.5).get("native") or {}).get("torque_state_confirmed") is False
            except Exception:
                time.sleep(0.05)
            if not ok and time.monotonic() - t0 > 2 and time.monotonic() - self.told > 2:
                self.told = time.monotonic()
                event("NOT CONFIRMED. Hold the duck by its body and unplug the battery.", True)
        if ok:
            event("All its motors let go.", False)
        self.over()
        return ok

    def to(self, phase):
        self.phase, self.since = phase, time.monotonic()
        if phase in ("off", "on"):
            self.kind, self.ends_at, self.ending = None, None, None
        elif phase in ("easing", "standing"):
            self.kind = "stand"

    def over(self):
        """The motors are off: the move is over, whoever ended it."""
        self.finish()
        self.to("off")
        self.note(False)

    def note(self, armed):
        """So that the next guard knows that it takes over a standing duck, and this one knows that it may go."""
        try:
            with open(NOTE + ".new", "w") as f:
                json.dump({"pid": os.getpid(), "armed": armed}, f)
            os.replace(NOTE + ".new", NOTE)
        except OSError:
            pass

    def mark(self, what):
        self.log.append([round(time.monotonic(), 3), what])

    def finish(self):
        """Keep the recording of a move on the duck, and tell Geas the numbers."""
        rows = [r for r in self.log if len(r) > 2]
        if not rows:
            self.log = []
            return
        i, j = (self.names.index(k) for k in ("left_hip_yaw", "right_hip_yaw"))
        v = self.slow.v
        if self.kind not in ("balance", "sit"):
            self.log = []
            return
        self.sum = {"kind": self.kind, "seconds": round(rows[-1][0] - rows[0][0], 1), "why": self.why, "tilt": round(max(tilt_of(r[2:5]) for r in rows), 1),
                    "left_hip": round(max((math.degrees(r[5 + i]) for r in rows), key=abs)), "right_hip": round(max((math.degrees(r[5 + j]) for r in rows), key=abs)),
                    "volts": v.get("volts"), "warm": max((v.get("warm") or {0: 0}).values())}
        say(t="move", **self.sum)
        rec = {"stop": self.why, "names": self.names, "columns": "t, phase, gravity xyz, joints, targets", "summary": self.sum, "rows": self.log}
        self.log = []

        def save():
            try:
                os.makedirs(LOGS, exist_ok=True)
                with open(os.path.join(LOGS, "geas-%d.json" % time.time()), "w") as f:
                    json.dump(rec, f)
                for old in sorted(x for x in os.listdir(LOGS) if x.startswith("geas-"))[:-50]:
                    os.unlink(os.path.join(LOGS, old))
            except OSError:
                pass
        threading.Thread(target=save, daemon=True).start()

    # ---- orders from Geas

    def order(self, o):
        do = o.get("do")
        if do == "arm":
            kind, why = o.get("kind"), None
            if self.phase in ("armed", "rising", "balance") or (self.phase == "sit" and kind != "rise"):
                why = "The duck is still busy with the last move."
            elif self.phase == "easing" and time.monotonic() - self.since < 2.5:
                why = "It is still easing to its standing pose."
            why = why or self.no(kind)
            if why:
                return say(t="answer", id=o.get("id"), ok=False, why=why)
            self.kind, self.why = kind, None
            self.armed_at, self.start, self.log = time.monotonic(), self.legs(), []
            self.was = self.phase
            self.to("armed")
            self.note(True)
            return say(t="answer", id=o.get("id"), ok=True)
        if do == "ease":
            if self.phase in ("balance", "sit"):
                self.ease(str(o.get("why") or "you asked for it")[:200], bad=False)
            elif self.phase == "armed" and self.kind != "stand":
                self.to(self.was)
            return say(t="answer", id=o.get("id"), ok=True)
        if do == "off":
            return say(t="answer", id=o.get("id"), ok=self.cut(str(o.get("why") or "you asked for it")[:200], bad=False))

    def listen(self):
        try:
            got = os.read(0, 65536)
        except OSError:
            got = b""
        if not got:
            self.geas = False
            return
        *lines, self.orders = (self.orders + got).split(b"\n")
        for line in lines:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if isinstance(o, dict):
                self.order(o)

    # ---- the loop

    def follow(self):
        try:
            self.sock = link(0.5)
            self.sock.sendall(b'{"jsonrpc":"2.0","id":1,"method":"robot.subscribe","params":{}}\n')
            self.buf, self.last = b"", None
            return True
        except OSError:
            self.drop()
            return False

    def drop(self):
        if self.sock:
            self.sock.close()
        self.sock = None

    def states(self):
        try:
            got = self.sock.recv(262144)
        except (OSError, socket.timeout):
            got = b""
        if not got:
            self.drop()
            return []
        *lines, self.buf = (self.buf + got).split(b"\n")
        out = []
        for line in lines:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("method") == "robot.state":
                out.append(d["params"])
        return out

    def begin(self, kind):
        """The walk has the legs now."""
        self.kind, self.shake = kind, Shake()
        self.to(kind)

    def judge(self, p):
        """One report from the duck. Returns why the motors have to go off, if they have to."""
        now = time.monotonic()
        J, G, grav = p["joints"], p.get("targets") or p["joints"], p["safety"]["gravity"]
        self.q, self.g, self.policy, self.tilt = J, G, p.get("policy"), tilt_of(grav)
        if (grav, J) != self.last:
            self.fresh, self.last = now, (grav, J)
        self.blind = now - self.fresh > STALE
        ph = self.phase
        if ph in ("off", "on"):
            return None
        driving = self.policy in DRIVING
        if ph == "armed":
            if self.kind in ("stand", "rise"):
                return None
            if driving:
                self.begin(self.kind)
                ph = self.phase
        elif ph == "standing" and driving and now - self.since > 0.5:
            event("A walk was started outside Geas. The guard watches it too.", False)
            self.begin("balance")
            ph = self.phase
        limp = p["safety"].get("limp") is True
        if self.slow.v.get("torque") is False and ph in ("balance", "easing", "standing", "sit") and now - self.since > 1.0:
            # Somebody pressed E-STOP. Easing now would switch the motors on again.
            event("Its motors are off.", False)
            self.over()
            return None
        self.log.append([round(now, 3), ph] + [round(x, 4) for x in list(grav) + list(J) + list(G)])
        if len(self.log) > 4000:
            del self.log[:1000]
        if not self.tilt <= 180:  # a broken reading
            self.tilt = 180.0
        self.lying = (self.lying or now) if self.tilt > TIPPED else None
        if self.lying and now - self.lying > TIPPED_FOR:
            return "it lies down"
        if self.blind:
            return "its readings froze for %.1f s" % (now - self.fresh)
        if ph == "balance":
            if limp or not driving:
                # Stopped on the duck, by its gamepad or an E-STOP: nothing to add, and easing could undo an E-STOP.
                if limp or now - self.since > 0.3:
                    event("The walk was stopped on the duck.", False)
                    self.why = "it was stopped on the duck"
                    self.finish()
                    self.to("standing")
                return None
            self.tipped = self.tipped + 1 if self.tilt > CUT_TILT else 0
            if self.tipped >= 2:
                return "it fell (%.0f° of lean)" % self.tilt
            a, b = self.names.index("left_hip_yaw"), self.names.index("right_hip_yaw")
            why = self.shake.step(now, (math.degrees(J[a]), math.degrees(J[b])))
            if why:
                self.ease(why + ". Held in the air, the walk does that: put its feet on the ground")
        elif ph == "sit" and driving and not limp and now - self.since > 5.0:
            self.ease("it did not sit down")
        elif ph == "easing" and driving and now - self.since > 0.5:
            return "the walk did not let go of the legs"
        elif ph == "rising":
            wrong = [k for k, x in self.legs().items() if abs(x) > abs(self.start.get(k, 0)) + 20]
            if wrong:
                return "%s moved the wrong way" % nice(wrong[0])
        return None

    def hands(self, why):
        """Ask for hands; the motors go off a little later. Returns why, when the time is over."""
        now = time.monotonic()
        if why is None:
            if self.ends_at:
                event("All right again. The motors stay on.", False)
            self.ends_at = self.ending = None
        elif self.ends_at is None:
            self.ends_at, self.ending = now + HANDS, why
            event("Take hold of the duck: %s. Its motors go off in %.0f seconds." % (why, HANDS), True)
        elif now >= self.ends_at:
            return why
        return None

    def steady(self):
        """What is checked about ten times a second, also without a report. Returns why the motors have to go off."""
        now, v, ph = time.monotonic(), self.slow.v, self.phase
        on = v.get("torque") is True
        fresh = self.slow.at > self.since  # read after this phase began
        if ph == "off" and on and fresh:
            self.to("on")
        elif ph == "on" and not on and fresh:
            self.to("off")
        elif ph == "armed":
            if self.kind == "stand" and on and fresh:
                self.to("rising")
            elif self.kind == "rise" and self.policy in DRIVING:
                self.begin("balance")
            elif now - self.armed_at > WAIT[self.kind]:
                event("The duck did not start the move.", True)
                self.to(self.was)
        elif ph in ("rising", "standing", "easing", "balance", "sit") and not on and fresh and now - self.since > 1.0:
            event("Its motors are off.", False)
            self.over()
        if self.phase in ("off", "on", "armed"):
            return None
        if now - self.seen > QUIET:
            return "no report from the duck for %.1f s" % (now - self.seen)
        hot = self.heat(2)
        if hot:
            return "its %s servo is at %.0f °C" % (nice(hot[0]), hot[1])
        hot, jam = self.heat(1), next((k for k, t in self.slow.pushing.items() if now - t > STRAIN_FOR), None)
        why = None
        if hot:
            why = "its %s servo is at %.0f °C (limit %.0f °C)" % (nice(hot[0]), hot[1], hot[2])
        elif jam:
            why = "its %s servo pushes with all its force and gets nowhere" % nice(jam)
        elif self.slow.flat and now - self.slow.flat > FLAT_FOR:
            why = "the battery is down to %.1f V" % (v.get("volts") or 0)
        # Cooling takes minutes: once asked, it ends. A jam or a dip can pass.
        why = self.hands(why or (self.ending if self.ending and "°C" in self.ending else None))
        if why:
            return why
        warm = self.heat(0)
        if warm and not hot and self.warned != warm[0]:
            self.warned = warm[0]
            event("Its %s servo is at %.0f °C. It may go on: %.0f °C is the limit." % (nice(warm[0]), warm[1], HOT.get(warm[0], HOT_REST)[1]), False)
        elif not warm:
            self.warned = None
        if self.phase == "rising":
            if v.get("homed") and fresh and now - self.since > 0.5:
                self.to("standing")
                event("It stands, legs straight. Keep holding it until it balances.", False)
            elif now - self.since > HOME_BY:
                return "it did not reach its standing pose in %.0f s" % HOME_BY
        elif self.phase == "easing" and now - self.since > 2.5:
            self.to("standing")
        return None

    def tell(self):
        v, now = self.slow.v, time.monotonic()
        where, mean, worst = self.position()
        heat = sorted(((c, k, HOT.get(k, HOT_REST)[1]) for k, c in (v.get("hot_seen") or {}).items()), key=lambda x: x[2] - x[0])[:1]
        say(t="state", phase=self.phase, kind=self.kind, reading=self.reading(), where=where, fits=mean is not None and mean <= SEES_STANDING[0] and abs(worst[1]) <= SEES_STANDING[1], mean=mean and round(mean, 1),
            legs={k: round(x) for k, x in self.legs().items()}, worst=worst and [nice(worst[0]), round(worst[1])], tilt=self.tilt and round(self.tilt, 1),
            torque=v.get("torque"), sitting=v.get("sitting"), power=v.get("power"), volts=v.get("volts"), walk=v.get("walk"), lost=v.get("share"), lost_most=v.get("lost_most"),
            warmest=heat and {"name": nice(heat[0][1]), "c": heat[0][0], "limit": heat[0][2]} or None,
            off_in=round(max(0.0, self.ends_at - now), 1) if self.ends_at else None, ending=self.ending,
            low=bool(v.get("volts") and v["volts"] < LOW), no={k: self.no(k) for k in ("stand", "balance", "sit")}, error=v.get("error"))

    def run(self):
        took = {}
        try:
            with open(NOTE) as f:
                took = json.load(f)
        except (OSError, ValueError):
            pass
        self.note(False)
        self.slow.start()
        told = check = 0.0
        retry = 0.0
        while True:
            now = time.monotonic()
            if self.sock is None and now >= retry:
                retry = now + 0.5
                self.follow()
            wait = [x for x in (self.sock, 0 if self.geas else None) if x is not None]
            ready = select.select(wait, [], [], 0.05)[0]
            why = None
            if self.sock in ready and self.sock is not None:
                for p in self.states():
                    self.seen = time.monotonic()
                    if not self.names:
                        self.names = list(self.slow.v.get("names") or [])
                        if len(self.names) != len(p["joints"]):
                            self.names = []
                            break
                        # A duck that an earlier guard left standing.
                        if took.get("armed") and self.slow.v.get("torque") is True:
                            self.kind = "stand"
                            self.to("standing")
                            self.note(True)
                    why = self.judge(p)
                    if why:
                        break
            if 0 in ready and why is None:
                self.listen()
            now = time.monotonic()
            if why is None and now - check >= 0.1:
                check = now
                why = self.steady()
            if why:
                self.cut(why)
            if self.geas:
                if now - told >= 0.2:
                    told = now
                    self.tell()
            elif self.phase in ("off", "on") or (self.phase in ("standing", "balance") and self.replaced()):
                return

    def replaced(self):
        try:
            with open(NOTE) as f:
                return json.load(f).get("pid") != os.getpid()
        except (OSError, ValueError):
            return False


if __name__ == "__main__":
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM, signal.SIGPIPE):
        signal.signal(sig, signal.SIG_IGN)
    Guard().run()
