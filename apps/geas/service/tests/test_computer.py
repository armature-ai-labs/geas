"""The check of a duck's own computer: counting, verdicts, and a whole check against a stand-in duck."""
import asyncio
import json
import tempfile
import unittest
from unittest import mock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from armature_service import computer, ducks
from armature_service import server as srv
from armature_service.paths import default_ui_dir


def rows(n=181, step=2.0, hz=50.0, late=0, c=50.0, slowed=False, posture="walking"):
    return [{"t": i * step, "hz": hz, "target": 50.0, "missed": 7 + i * late, "c": c, "slowed": slowed, "posture": posture}
            for i in range(n)]


def level(samples):
    return computer.verdict(computer.summarise(samples))["level"]


class Counting(unittest.TestCase):
    def test_late_steps_are_counted_from_the_start_of_the_check(self):
        s = computer.summarise(rows(late=3))
        self.assertEqual((s["late"], s["steps"], s["seconds"]), (540, 18000, 360.0))
        self.assertEqual(sum(s["late_by_minute"]), 540)

    def test_a_restart_is_not_a_negative_count(self):
        a, b = rows(20, late=5), rows(20)
        for i, x in enumerate(b):
            x["t"], x["missed"] = 40 + 2 * i, 0
        s = computer.summarise(a + b)
        self.assertEqual((s["late"], s["restarts"]), (95, 1))

    def test_time_nobody_watched_is_left_out(self):
        a, b = rows(20), rows(20)
        for i, x in enumerate(b):
            x["t"] = 100 + 2 * i
        s = computer.summarise(a + b)
        self.assertEqual((s["seconds"], s["gaps_s"]), (76.0, 62.0))

    def test_old_or_missing_numbers_are_no_reading(self):
        good = {"t": "state", "health_age_ms": 900, "posture": "holding", "loop": {"hz": 50, "target": 50, "missed": 2},
                "cpu": {"c": None, "throttled": None}}
        self.assertEqual(computer.sample(good, 1)["missed"], 2)
        for change in ({"health_age_ms": 60_000}, {"health_age_ms": None}, {"loop": {}}, {"t": "pad"},
                       {"loop": {"hz": None, "target": 50, "missed": 2}}, {"loop": {"hz": True, "target": 50, "missed": 2}}):
            self.assertIsNone(computer.sample({**good, **change}, 1), change)
        self.assertIsNone(computer.sample([], 1))


class Verdicts(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(level(rows()), "keeps_up")
        self.assertEqual(level(rows(posture="policy")), "keeps_up")       # standing, but its policy runs
        self.assertEqual(level(rows(posture="holding")), "no_policy")
        self.assertEqual(level(rows(5)), "unknown")
        self.assertEqual(level(rows(31)), "so_far")                       # a minute says little about heat
        self.assertEqual(level([]), "unknown")
        self.assertEqual(level(rows(hz=43.9)), "too_slow")
        self.assertEqual(level(rows(late=2)), "too_slow")                 # 2% late
        self.assertEqual(level(rows(slowed=True)), "too_slow")
        self.assertEqual(level(rows(c=83.0)), "watch")
        self.assertEqual(level(rows(c=None, slowed=None)), "keeps_up")

    def test_one_dip_is_worth_a_look(self):
        r = rows()
        r[10]["hz"] = 41.0
        self.assertEqual(level(r), "watch")


class WholeCheck(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.received, self.password = [], False

        async def session(request):
            return web.json_response({"ok": not self.password}, status=401 if self.password else 200)

        async def stream(request):
            self.origin = (request.headers.get("Origin"), request.headers.get("Host"))
            ws = web.WebSocketResponse()
            await ws.prepare(request)

            async def listen():
                async for m in ws:
                    self.received.append(json.loads(m.data))

            task = asyncio.create_task(listen())
            for i in range(200):
                await ws.send_json({"t": "state", "health_age_ms": 100, "posture": "walking",
                                    "loop": {"hz": 50.0, "target": 50.0, "missed": 4}, "cpu": {"c": 48.5, "throttled": False}})
                await asyncio.sleep(0.02)
                if ws.closed:
                    break
            task.cancel()
            return ws

        duck = web.Application()
        duck.router.add_get("/api/session", session)
        duck.router.add_get("/ws", stream)
        self.duck = TestServer(duck, host="127.0.0.1")
        await self.duck.start_server()
        self.tmp = tempfile.TemporaryDirectory()
        self.app = srv.make_app(self.tmp.name, default_ui_dir(), token="secret")
        self.app["ducks"].items = [{"id": "d1", "host": "127.0.0.1", "nickname": "Daisy"}]
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        p = mock.patch.object(ducks, "PORT", self.duck.port)
        p.start()
        self.addCleanup(p.stop)

    async def asyncTearDown(self):
        await self.client.close()
        await self.duck.close()
        self.tmp.cleanup()

    async def view(self):
        return await (await self.client.get("/api/ducks/d1/computer")).json()

    async def test_reads_sends_only_heartbeats_and_keeps_the_result(self):
        r = await self.client.post("/api/ducks/d1/computer/check", json={"minutes": 1})
        self.assertEqual(r.status, 200)
        r = await self.client.post("/api/ducks/d1/computer/check", json={"minutes": 1})
        self.assertEqual(r.status, 409)
        await asyncio.sleep(2.5)
        v = await self.view()
        self.assertGreaterEqual(len(v["running"]["samples"]), 2)
        self.assertTrue((await (await self.client.post("/api/ducks/d1/computer/stop", json={})).json())["ok"])
        v = await self.view()
        self.assertIsNone(v["running"])
        self.assertEqual(v["last"]["summary"]["max_c"], 48.5)
        self.assertEqual(v["last"]["verdict"]["level"], "unknown")       # 2 s say nothing
        self.assertEqual({m["t"] for m in self.received}, {"hb"})
        self.assertEqual(self.origin[0], f"http://{self.origin[1]}")

    async def test_password_and_no_answer_are_said_plainly_and_keep_the_last_result(self):
        folder = self.app["checks"].folder
        folder.mkdir()
        (folder / "d1.json").write_text(json.dumps({"summary": {"hz": 50}, "at": 1}))
        self.password = True
        await self.client.post("/api/ducks/d1/computer/check", json={"minutes": 1})
        await asyncio.sleep(0.3)
        last = (await self.view())["last"]
        self.assertEqual(last["summary"], {"hz": 50})
        self.assertIn("password", last["failed_since"])

    async def test_who_may_start_one_and_for_how_long(self):
        for minutes in (0, 31, "x", None, True):
            r = await self.client.post("/api/ducks/d1/computer/check", json={"minutes": minutes})
            self.assertEqual(r.status, 409, minutes)
        r = await self.client.post("/api/ducks/d1/computer/check", json={"minutes": 1}, headers={"Origin": "http://evil.example"})
        self.assertEqual(r.status, 403)
        r = await self.client.get("/api/ducks/nope/computer")
        self.assertEqual(r.status, 404)


if __name__ == "__main__":
    unittest.main()
