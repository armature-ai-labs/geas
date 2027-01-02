#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read, and with --set change, the temperature at which each of a duck's 15 servos switches itself off (register 13).
The factory sets 80 °C. It stays saved in the servo. Runs on the duck, motors off:

  ssh radxa@duck-xxxx.local python3 - < scripts/duck_servo_heat.py            # only reads
  ssh radxa@duck-xxxx.local python3 - --set 70 < scripts/duck_servo_heat.py

It asks the duck's own helper (the one behind "Take over bus" in its Studio) to stop the control program, and always hands the servos
back. It writes nothing unless all 15 servos answer with their torque off, tries one servo first, and checks that no
other saved setting changed. The values from before go to ~/duck-logs."""
import json, os, socket, subprocess, sys, termios, time

NAMES = {20: "left hip yaw", 21: "left hip roll", 22: "left hip pitch", 23: "left knee", 24: "left ankle", 30: "neck pitch", 31: "head pitch",
         32: "head yaw", 33: "head roll", 34: "mouth", 10: "right hip yaw", 11: "right hip roll", 12: "right hip pitch", 13: "right knee", 14: "right ankle"}
PORT, HELPER = os.environ.get("DUCK_PORT", "/dev/ttyS2"), "/usr/local/sbin/microduck-helper"
LIMIT, CUTS, TORQUE, LOCK, HEAT = 13, 19, 40, 55, 63
SAVED = (5, 35)  # registers 5 to 39: everything a servo keeps without power


class Bus:
    def __init__(self, port):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY)
        a = termios.tcgetattr(self.fd)
        a[0] = a[1] = a[3] = 0
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        a[4] = a[5] = termios.B1000000
        a[6][termios.VMIN], a[6][termios.VTIME] = 0, 1
        termios.tcsetattr(self.fd, termios.TCSANOW, a)

    def ask(self, sid, what, data):
        body = bytes([sid, len(data) + 2, what]) + bytes(data)
        termios.tcflush(self.fd, termios.TCIFLUSH)
        os.write(self.fd, b"\xff\xff" + body + bytes([~sum(body) & 255]))
        got, end = b"", time.monotonic() + 0.1
        while time.monotonic() < end:
            got += os.read(self.fd, 64)
            i = got.find(b"\xff\xff")
            if i >= 0 and len(got) >= i + 4 and len(got) >= i + 4 + got[i + 3]:
                p = got[i + 2:i + 4 + got[i + 3]]
                if p[0] == sid and ~sum(p[:-1]) & 255 == p[-1]:
                    return p[3:-1]
                break
        raise OSError("servo %d (%s) gave no good answer" % (sid, NAMES[sid]))

    def read(self, sid, at, n=1):
        for again in (1, 1, 0):
            try:
                v = self.ask(sid, 2, [at, n])
                if len(v) == n:
                    return v
            except OSError:
                if not again:
                    raise
        raise OSError("servo %d gave a short answer" % sid)

    def write(self, sid, at, v):
        """The answer can get lost; what counts is what the servo says when it is read afterwards."""
        try:
            self.ask(sid, 3, [at, v])
        except OSError:
            pass
        time.sleep(0.02)


def helper(verb, **args):
    if PORT.startswith("/dev/pts"):  # a test
        return
    r = subprocess.run(["sudo", "-n", HELPER, verb], input=json.dumps(dict(args, by="Geas, servo heat limit")), capture_output=True, text=True, timeout=90)
    done = [d for d in (json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")) if d.get("step") == "done"]
    d = (done[-1].get("detail") or {}) if done else {}
    if d.get("exit") != 0:
        raise RuntimeError("%s: %s" % (verb, done[-1].get("msg") or d if done else (r.stderr or r.stdout or "no answer")[-300:]))


def motors_off():
    if PORT.startswith("/dev/pts"):
        return True
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(3)
        s.connect("/run/robotd.sock")
        s.sendall(b'{"jsonrpc":"2.0","id":1,"method":"robot.busStatus","params":{}}\n')
        d = json.loads(s.makefile().readline())
    return ((d.get("result") or {}).get("native") or {}).get("torque_state_confirmed") is False


def change(bus, sid, want):
    before = bus.read(sid, *SAVED)
    bus.write(sid, LOCK, 0)
    try:
        bus.write(sid, LIMIT, want)
    finally:
        for _ in range(3):
            bus.write(sid, LOCK, 1)
            if bus.read(sid, LOCK)[0] == 1:
                break
        else:
            raise RuntimeError("servo %d did not lock its settings again" % sid)
    after, right = bus.read(sid, *SAVED), bytearray(before)
    right[LIMIT - SAVED[0]] = want
    if after != bytes(right):
        raise RuntimeError("servo %d: other values than expected after the change, %s and then %s" % (sid, list(before), list(after)))


def main():
    want = int(sys.argv[sys.argv.index("--set") + 1]) if "--set" in sys.argv else None
    if want is not None and not 60 <= want <= 80:
        sys.exit("Between 60 and 80 °C, please.")
    if not motors_off():
        sys.exit("Its motors are on. Hold the duck, switch them off, and run this again. Nothing was changed.")
    helper("bus-take", allow_seated=True)
    try:
        bus, rows = Bus(PORT), {}
        for sid in NAMES:
            r = bus.read(sid, *SAVED)
            rows[sid] = {"name": NAMES[sid], "limit": r[LIMIT - SAVED[0]], "cuts": r[CUTS - SAVED[0]], "torque": bus.read(sid, TORQUE)[0], "now": bus.read(sid, HEAT)[0], "saved": list(r)}
            print("%2d %-15s limit %d °C, now %d °C, switches off on: %s" % (sid, NAMES[sid], rows[sid]["limit"], rows[sid]["now"],
                  ", ".join(n for b, n in ((1, "voltage"), (2, "angle sensor"), (4, "heat"), (8, "current"), (32, "overload")) if rows[sid]["cuts"] & b) or "nothing"))
        folder = os.path.expanduser("~/duck-logs")
        os.makedirs(folder, exist_ok=True)
        kept = os.path.join(folder, "servo-settings-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
        with open(kept, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
        print("Kept in", kept)
        if want is not None:
            on = [r["name"] for r in rows.values() if r["torque"]]
            if on:
                raise RuntimeError("torque is on in: %s. Nothing was changed." % ", ".join(on))
            for sid in sorted(NAMES, key=lambda s: s != 34):  # the beak first: nothing stands on it
                if rows[sid]["limit"] != want:
                    change(bus, sid, want)
                    print("%2d %-15s %d -> %d °C, saved and read back" % (sid, NAMES[sid], rows[sid]["limit"], want))
            print("All 15 servos: %s °C" % sorted({bus.read(s, LIMIT)[0] for s in NAMES}))
        os.close(bus.fd)
    finally:
        helper("bus-give-back", soft=True)
        print("The control program has its servos back.")


if __name__ == "__main__":
    main()
