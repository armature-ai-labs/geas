"""Stop all hardware: one latch for every connected device.

Each device also has its own Stop on its card and page; this is the stop for everything at once (Esc, the small
Stop all control shown when two or more devices are connected, and the app menu). Every device driver registers a
stop function. Stopping all calls all of them at once, each in its own thread, so a slow or dead bus never holds up
the others. With nothing connected there is nothing to stop, so nothing latches. For arms the stop releases torque (an arm then falls under its own
weight; the Piper too). The latch stays set until someone resets it, and while it is set no driver may move.
"""
import asyncio
import time


class EStop:
    def __init__(self, log):
        self.log = log
        self.stoppers = {}            # device id -> (name, callable returning a short result string)
        self.latched = False
        self.at = None
        self.source = None
        self.results = []

    def register(self, device_id, name, fn):
        self.stoppers[device_id] = (name, fn)

    def unregister(self, device_id):
        self.stoppers.pop(device_id, None)

    def state(self):
        return {"latched": self.latched, "at": self.at, "source": self.source, "results": self.results,
                "devices": len(self.stoppers)}

    async def trigger(self, source="button", extra=None):
        if not self.stoppers and not extra:
            self.log.add(f"Stop all from {source}: nothing to stop, no hardware is connected", level="info",
                         device="all", source="estop")
            return {**self.state(), "nothing": True}
        self.latched, self.at, self.source = True, time.time(), source

        async def one(dev_id, name, fn):
            try:
                res = await asyncio.wait_for(asyncio.to_thread(fn), timeout=3.0)
                return {"device": dev_id, "name": name, "ok": True, "result": str(res or "stopped")}
            except Exception as e:  # noqa: BLE001  every failure is reported, none stops the others
                return {"device": dev_id, "name": name, "ok": False, "result": f"{type(e).__name__}: {e}"[:300]}

        jobs = [one(d, n, f) for d, (n, f) in self.stoppers.items()]
        results = list(await asyncio.gather(*jobs)) if jobs else []
        for r in extra or []:
            results.append(r)
        self.results = results
        failed = [r for r in results if not r["ok"]]
        summary = f"Stop all from {source}: " + ", ".join(f"{r['name']} {r['result']}" for r in results)
        self.log.add(summary, level="error" if failed else "warn", device="all", source="estop")
        return self.state()

    def reset(self, who="button"):
        if self.latched:
            self.log.add(f"Stop all reset by {who}", level="info", device="all", source="estop")
        self.latched, self.results = False, []
        return self.state()

    def require_clear(self):
        if self.latched:
            raise PermissionError("Stop all is on: reset it before moving anything")
