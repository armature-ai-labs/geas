# SPDX-License-Identifier: Apache-2.0
"""Runs the guard as Geas does, against a stand-in for the duck's control program.   python3 tests/duck_guard_test.py"""
import json, os, subprocess, sys, tempfile, threading, time, socketserver, unittest

GUARD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "duck_guard.py")
NAMES = [s + k for s in ("left_",) for k in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")] + ["neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth"] + [
    "right_" + k for k in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle")]


class Duck:
    """Says what it is told to say and writes down what it is asked to do."""

    def __init__(self, folder):
        self.torque, self.policy_on, self.homed, self.lean, self.hip = False, False, False, 0.0, 0.0
        self.legs, self.warm, self.volts, self.lose, self.frozen, self.mute = 5.0, {}, 8.1, 0, False, False
        self.asked, self.reads, self.failed, self.n, self.refuse = [], 1000, 0, 0, None
        self.model = os.path.join(folder, "model")
        os.makedirs(self.model)
        with open(self.model + "/deployment-contract.json", "w") as f:
            json.dump({"model": {"joints": [{"name": n, "home_rad": 0.0} for n in NAMES if n != "mouth"]}}, f)
        self.task, self.sha = "Mjlab-Velocity-Flat-MicroDuck-HD1910-ZeroPose", "18cf4a46ca97"
        duck = self

        class One(socketserver.StreamRequestHandler):
            def handle(self):
                for line in self.rfile:
                    q = json.loads(line)
                    if q["method"] == "robot.subscribe":
                        while True:
                            time.sleep(0.02)
                            if not duck.mute:
                                try:
                                    self.wfile.write((json.dumps({"method": "robot.state", "params": duck.state()}) + "\n").encode())
                                except OSError:
                                    return
                    r = duck.answer(q["method"], q.get("params") or {})
                    try:
                        self.wfile.write((json.dumps({"id": q["id"], **r}) + "\n").encode())
                    except OSError:
                        return

        socketserver.ThreadingTCPServer.daemon_threads = True
        self.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), One)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addr = "tcp:127.0.0.1:%d" % self.server.server_address[1]

    def state(self):
        import math
        if not self.frozen:
            self.n += 1
        e = 1e-4 * (self.n % 7)
        q = [math.radians(self.legs) if n.endswith(("hip_pitch", "knee", "ankle")) else e for n in NAMES]
        q[0] = math.radians(self.hip) + e
        a = math.radians(self.lean)
        return {"joints": q, "targets": q, "policy": "walk" if self.policy_on else "held", "safety": {"gravity": [math.sin(a), e, -math.cos(a)], "limp": not self.torque}}

    def answer(self, m, p):
        if m in ("robot.enable", "robot.init", "robot.relax"):
            self.asked.append((m, p))
            if m == self.refuse:
                return {"result": {"accepted": False}}
            if m == "robot.relax":
                self.torque = self.policy_on = self.homed = False
            elif m == "robot.init":
                self.torque = self.homed = True
            elif p.get("on"):
                self.policy_on = True
            else:
                self.policy_on = False
            return {"result": {"accepted": True}}
        if m == "robot.busStatus":
            self.reads += 50
            self.failed += self.lose
            return {"result": {"phase": "control", "policy_enabled": self.policy_on, "homed": self.homed, "action_scale": 1.0,
                               "loaded_models": {"walk": {"path": self.model + "/policy.onnx", "sha256": self.sha + "0" * 52, "task": self.task}},
                               "device_communication": {"total_reads": self.reads, "incomplete_timeout_reads": self.failed, "by_id": {"14": {"timeout": self.failed, "missing": 0}}},
                               "native": {"torque_state_confirmed": self.torque, "joints": [{"id": i, "name": n, "temperature_c": self.warm.get(n, 30)} for i, n in enumerate(NAMES)]}}}
        if m == "robot.health":
            return {"result": {"battery": {"percent": 90, "volts": self.volts}}}
        return {"result": {"sitting": False}}

    def did(self, m):
        return [x for x in self.asked if x[0] == m]


class Guarded(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.duck = Duck(self.tmp.name)
        self.note = self.tmp.name + "/note"
        self.begin()

    def begin(self):
        env = dict(os.environ, DUCK_SOCK=self.duck.addr, DUCK_GUARD_NOTE=self.note, DUCK_LOG=self.tmp.name + "/logs")
        self.p = subprocess.Popen([sys.executable, "-I", "-u", GUARD], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
        self.state, self.said, self.answers, self.quiet = {}, [], {}, False
        p = self.p

        def read():
            for line in p.stdout:
                d = json.loads(line)
                if d["t"] == "state":
                    self.state = d
                elif d["t"] == "answer":
                    self.answers[d["id"]] = d
                else:
                    self.said.append(d)

        def beat():
            while p.poll() is None and not p.stdin.closed:
                if not self.quiet:
                    self.send(do="hb")
                time.sleep(0.3)
        for f in (read, beat):
            threading.Thread(target=f, daemon=True).start()

    def tearDown(self):
        self.p.kill()
        self.p.wait()
        self.p.stdout.close()
        self.duck.server.shutdown()
        self.duck.server.server_close()

    def send(self, **o):
        try:
            self.p.stdin.write((json.dumps(o) + "\n").encode())
            self.p.stdin.flush()
        except (OSError, ValueError):
            pass

    def until(self, f, long=6.0, what=""):
        end = time.time() + long
        while time.time() < end:
            if f():
                return
            time.sleep(0.02)
        self.fail("%s never happened. %s %s %s" % (what, self.state, self.said, self.duck.asked))

    def ask(self, **o):
        o["id"] = time.time()
        self.send(**o)
        self.until(lambda: o["id"] in self.answers, 3, "an answer")
        return self.answers[o["id"]]

    def stand(self):
        self.until(lambda: self.state.get("no", {}).get("stand", 1) is None, 8, "ready to stand")
        self.assertTrue(self.ask(do="arm", kind="stand")["ok"])
        self.duck.answer("robot.init", {})
        self.until(lambda: self.state["phase"] == "standing", what="standing")
        self.duck.asked.clear()

    def move(self, kind="balance", limit=2.0):
        self.until(lambda: self.state["no"][kind] is None, 8, "ready to " + kind)
        r = self.ask(do="arm", kind=kind, limit=limit)
        self.assertTrue(r["ok"], r)
        self.duck.answer("robot.enable", {"on": True})
        self.until(lambda: self.state["phase"] == kind, what=kind)
        self.duck.asked.clear()

    def eased(self, why):
        self.until(lambda: self.duck.did("robot.init"), what="a gentle stop")
        self.assertEqual([x[0] for x in self.duck.asked], ["robot.enable", "robot.init"])
        self.assertTrue(self.duck.torque)
        self.until(lambda: any(why in x.get("text", "") for x in self.said), what=why)

    def dropped(self, why):
        self.until(lambda: self.duck.did("robot.relax"), what="motors off")
        self.assertFalse(self.duck.torque)
        self.until(lambda: any(why in x.get("text", "") for x in self.said), what=why)
        self.until(lambda: self.state["phase"] == "off", what="off")

    def test_time_is_up(self):
        self.stand()
        self.move(limit=1.0)
        t = time.time()
        self.eased("Done")
        self.assertLess(abs(time.time() - t - 1.0), 0.5)
        self.assertEqual(next(x for x in self.said if x["t"] == "move")["kind"], "balance")
        self.until(lambda: os.path.isdir(self.tmp.name + "/logs") and os.listdir(self.tmp.name + "/logs"), what="a recording")
        self.until(lambda: self.state["phase"] == "standing", what="standing again")
        self.assertFalse(self.duck.did("robot.relax"))

    def test_lean(self):
        self.stand()
        self.move()
        self.duck.lean = 25
        self.eased("leaned 25°")

    def test_hip(self):
        self.stand()
        self.move()
        self.duck.hip = 30
        self.eased("hip")

    def test_falls(self):
        self.stand()
        self.move()
        self.duck.lean = 50
        self.dropped("leaned 50°")

    def test_frozen_readings(self):
        self.stand()
        self.move()
        self.duck.frozen = True
        self.dropped("froze")

    def test_no_reports(self):
        self.stand()
        self.move()
        self.duck.mute = True
        self.dropped("no report")

    def test_gentle_stop_refused(self):
        self.stand()
        self.move()
        self.duck.refuse, self.duck.lean = "robot.init", 25
        self.dropped("gentle stop failed")

    def test_geas_gone(self):
        self.stand()
        self.move(limit=15)
        self.quiet = True
        self.p.stdin.close()
        self.eased_without_geas()

    def eased_without_geas(self):
        self.until(lambda: self.duck.did("robot.init"), what="a gentle stop")
        self.assertTrue(self.duck.torque)
        self.assertIsNone(self.p.poll(), "it keeps watching while the motors are on")
        # Too warm with nobody there: motors off after the warning time.
        self.duck.warm["left_knee"] = 60
        self.until(lambda: self.duck.did("robot.relax"), what="motors off")
        self.p.wait(5)

    def test_geas_silent(self):
        self.stand()
        self.move(limit=15)
        self.quiet = True
        self.eased("stopped answering")

    def test_warm_leg_ends_a_move_then_the_motors(self):
        self.stand()
        self.move(limit=15)
        self.duck.warm["right_knee"] = 46
        self.eased("right knee servo is at 46 °C")
        self.until(lambda: self.state.get("off_in"), what="a countdown")
        self.assertFalse(self.duck.did("robot.relax"))
        self.until(lambda: self.duck.did("robot.relax"), 13, "motors off")
        self.until(lambda: self.state["phase"] == "off")
        self.until(lambda: "cool" in (self.state["no"]["stand"] or ""), what="too warm to start")
        self.duck.warm["right_knee"] = 41
        self.until(lambda: self.state["no"]["stand"] is None, what="cool again")

    def test_one_wrong_temperature_and_a_warm_beak_are_fine(self):
        self.stand()
        self.move(limit=3)
        self.duck.warm["mouth"] = 55
        was = self.duck.reads
        self.duck.warm["left_knee"] = 90
        self.until(lambda: self.duck.reads > was)
        self.duck.warm["left_knee"] = 30
        time.sleep(1.2)
        self.assertEqual(self.duck.asked, [])

    def test_hot(self):
        self.stand()
        self.duck.warm["left_knee"] = 56
        self.dropped("left knee servo is at 56 °C")

    def test_estop_is_never_undone(self):
        self.stand()
        self.move(limit=15)
        self.duck.answer("robot.relax", {})
        self.duck.lean = 30
        self.until(lambda: self.state["phase"] == "off", what="off")
        time.sleep(0.5)
        self.assertEqual([x[0] for x in self.duck.asked], ["robot.relax"])

    def test_motors_off(self):
        self.stand()
        self.assertTrue(self.ask(do="off")["ok"])
        self.assertFalse(self.duck.torque)

    def test_may_not_start(self):
        self.until(lambda: self.state.get("no", {}).get("stand", 1) is None, 8, "ready")
        for change, back, word in (({"volts": 7.2}, {"volts": 8.1}, "battery"), ({"lean": 70}, {"lean": 0}, "upright"), ({"legs": 90}, {"legs": 5}, "folded"),
                                   ({"lose": 5}, {"lose": 0}, "right ankle")):
            self.duck.__dict__.update(change)
            self.until(lambda: word in (self.state["no"]["stand"] or ""), what=word)
            self.assertFalse(self.ask(do="arm", kind="stand")["ok"])
            self.duck.__dict__.update(back)
            self.until(lambda: self.state["no"]["stand"] is None, 9, "ready again after " + word)
        open(self.note + ".sitting", "w").close()
        self.until(lambda: "sitting" in (self.state["no"]["stand"] or ""), what="sitting")
        self.assertEqual(self.duck.asked, [])
        self.assertIn("straight legs", self.state["no"]["sit"] if self.duck.torque else "straight legs")

    def test_bent_legs_may_stand_up(self):
        self.duck.legs = 40
        self.until(lambda: self.state.get("where") == "bent" and self.state["no"]["stand"] is None, 8, "bent")
        self.assertFalse(self.state["fits"])
        self.duck.legs = 23  # 14° on average
        self.until(lambda: self.state["fits"] and self.state["where"] == "bent", what="straight enough to be seen standing")

    def test_half_a_battery_stands_but_does_not_walk(self):
        self.duck.volts = 7.5
        self.stand()
        self.assertIn("7.7 V", self.ask(do="arm", kind="walk", limit=3)["why"])

    def test_a_flat_battery_ends_a_move(self):
        self.stand()
        self.move(limit=15)
        self.duck.volts = 6.9
        self.eased("down to 6.9 V")

    def test_walk_from_elsewhere_is_watched_too(self):
        self.stand()
        time.sleep(0.6)
        self.duck.answer("robot.enable", {"on": True})
        self.until(lambda: self.state["phase"] == "walk", what="watched")
        self.duck.asked.clear()
        self.duck.lean = 20
        self.eased("leaned 20°")

    def test_connecting_does_not_take_over(self):
        self.duck.torque = self.duck.homed = True
        self.until(lambda: self.state.get("phase") == "on", 4, "on")
        self.duck.lean = 50
        time.sleep(1)
        self.assertEqual(self.duck.asked, [])

    def test_next_guard_takes_over(self):
        self.stand()
        first = self.p
        self.quiet = True
        first.stdin.close()
        time.sleep(0.5)
        self.begin()
        self.until(lambda: self.state.get("phase") == "standing", what="the new guard")
        first.wait(5)
        self.duck.lean = 50
        self.dropped("leaned 50°")
        first.stdout.close()


if __name__ == "__main__":
    unittest.main()
