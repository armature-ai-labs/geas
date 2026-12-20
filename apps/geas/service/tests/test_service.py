"""Service tests: who may send commands, stop-all latching, ducks, logs, versions and updates. Run: python -m unittest discover -s tests"""
import asyncio
import json
import tempfile
import time
import unittest
from unittest import mock

from aiohttp.test_utils import TestClient, TestServer

from armature_service import VERSION
from armature_service import server as srv
from armature_service import version as versions
from armature_service.paths import default_ui_dir

RELEASES = [
    {"tag_name": "v99.0.0-beta.1", "prerelease": True, "draft": False, "html_url": "https://x/beta", "body": "beta"},
    {"tag_name": "v99.0.0", "prerelease": False, "draft": False, "html_url": "https://x/99",
     "body": "### Added\n- Big\n\n---\n\n**Download** the file for your computer below"},
    {"tag_name": "v100.0.0", "prerelease": False, "draft": True},
    {"tag_name": "v0.0.1", "prerelease": False, "draft": False},
]


async def fake_releases():
    return RELEASES


class ServiceTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.checker = versions.UpdateChecker(fetch=fake_releases)
        self.app = srv.make_app(self.tmp.name, default_ui_dir(), token="secret", updates=self.checker)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()
        self.base_origin = f"http://{self.client.host}:{self.client.port}"

    async def asyncTearDown(self):
        await self.client.close()
        self.tmp.cleanup()

    async def test_about_shows_version_build_and_whats_new(self):
        a = await (await self.client.get("/api/about")).json()
        self.assertEqual(a["version"], VERSION)
        self.assertEqual(a["channel"], "development")   # running from a checkout
        self.assertIn("### Added", a["whats_new"])       # this version's CHANGELOG section
        self.assertTrue(a["settings"]["check_updates"])

    async def test_update_check_finds_the_newest_release(self):
        r = await self.client.post("/api/updates/check")
        u = (await r.json())["update"]
        self.assertTrue(u["available"])
        self.assertEqual(u["latest"]["version"], "99.0.0")   # the release beats its own beta; drafts are skipped
        self.assertEqual(u["latest"]["notes"], "### Added\n- Big")  # download instructions cut off
        self.assertIsNone(u["error"])
        cached = await (await self.client.get("/api/updates")).json()
        self.assertEqual(cached["update"]["latest"]["tag"], "v99.0.0")
        logs = (await (await self.client.get("/api/logs")).json())["items"]
        self.assertTrue(any("99.0.0 is available" in i["message"] for i in logs))

    async def test_update_check_offline_says_so(self):
        async def offline():
            raise OSError("no network")
        self.checker.fetch = offline
        u = (await (await self.client.post("/api/updates/check")).json())["update"]
        self.assertFalse(u["available"])
        self.assertIn("Couldn't reach GitHub", u["error"])

    async def test_settings_turn_update_checks_off(self):
        r = await self.client.patch("/api/settings", json={"check_updates": False})
        self.assertFalse((await r.json())["check_updates"])
        r = await self.client.patch("/api/settings", json={"check_updates": "yes"})
        self.assertEqual(r.status, 400)
        r = await self.client.patch("/api/settings", json={"check_updates": True}, headers={"Origin": "http://evil.example"})
        self.assertEqual(r.status, 403)

    async def test_health_and_page(self):
        r = await self.client.get("/api/health")
        self.assertEqual((await r.json())["service"], "armature-studio")
        r = await self.client.get("/")
        self.assertIn("<title>Geas</title>", await r.text())

    async def test_foreign_origin_cannot_command(self):
        r = await self.client.post("/api/estop", json={}, headers={"Origin": "https://evil.example"})
        self.assertEqual(r.status, 403)
        self.assertFalse(self.app["estop"].latched)

    async def test_token_allows_command_from_other_origin(self):
        r = await self.client.post("/api/estop", json={"source": "duck window", "duck": [{"id": "d1", "ok": True}]},
                                   headers={"Origin": "http://duck-c4ef.local:8000", "X-Armature-Token": "secret"})
        self.assertEqual(r.status, 200)
        self.assertTrue(self.app["estop"].latched)

    async def test_wrong_token_refused(self):
        r = await self.client.post("/api/estop", json={}, headers={"Origin": "http://x:8000", "X-Armature-Token": "nope"})
        self.assertEqual(r.status, 403)

    async def test_other_computers_watch_only(self):
        with mock.patch.object(srv, "_loopback", return_value=False):
            r = await self.client.post("/api/estop", json={})
            self.assertEqual(r.status, 403)
            r = await self.client.get("/api/devices")
            self.assertEqual(r.status, 200)

    async def test_stop_all_calls_every_device_in_parallel_and_latches(self):
        es = self.app["estop"]
        calls = []

        def slow():
            time.sleep(0.4)
            calls.append("slow")
            return "torque off"

        def broken():
            raise OSError("bus gone")

        es.register("a", "Amber", slow)
        es.register("b", "Bone", slow)
        es.register("c", "Piper", broken)
        t0 = time.monotonic()
        r = await self.client.post("/api/estop", json={"source": "Esc"})
        st = await r.json()
        self.assertLess(time.monotonic() - t0, 0.75)          # parallel, not 1.2 s
        self.assertTrue(st["latched"])
        self.assertEqual(sorted(x["ok"] for x in st["results"]), [False, True, True])
        with self.assertRaises(PermissionError):
            es.require_clear()
        r = await self.client.post("/api/estop/reset", json={})
        self.assertFalse((await r.json())["latched"])
        es.require_clear()
        logs = (await (await self.client.get("/api/logs")).json())["items"]
        self.assertTrue(any("Stop all from Esc" in i["message"] for i in logs))

    async def test_nothing_connected_does_not_latch(self):
        r = await self.client.post("/api/estop", json={"source": "Esc"})
        st = await r.json()
        self.assertFalse(st["latched"])
        self.assertTrue(st["nothing"])
        logs = (await (await self.client.get("/api/logs")).json())["items"]
        self.assertTrue(any("nothing to stop" in i["message"] for i in logs))

    async def test_duck_report_from_shell_is_recorded(self):
        r = await self.client.post("/api/estop", json={"source": "Esc", "duck": [{"id": "d1", "name": "Duck", "ok": True,
                                                                               "result": "E-STOP sent"}]})
        st = await r.json()
        self.assertEqual(st["results"][0]["name"], "Duck")

    async def test_add_rename_remove_duck(self):
        async def fake_probe(host, timeout=3.0):
            return {"ok": True, "url": f"http://{host}:8000/"}
        with mock.patch.object(srv, "probe", fake_probe):
            r = await self.client.post("/api/ducks", json={"host": "duck-c4ef.local", "nickname": "Quackers"})
            d = (await r.json())["duck"]
            r = await self.client.post("/api/ducks", json={"host": "duck-c4ef.local"})
            self.assertEqual((await r.json())["duck"]["id"], d["id"])          # same host, same duck
        r = await self.client.patch(f"/api/ducks/{d['id']}", json={"nickname": "Daisy"})
        self.assertEqual((await r.json())["duck"]["nickname"], "Daisy")
        saved = json.loads(open(f"{self.tmp.name}/ducks.json").read())
        self.assertEqual(saved["ducks"][0]["nickname"], "Daisy")
        r = await self.client.delete(f"/api/ducks/{d['id']}")
        self.assertTrue((await r.json())["ok"])
        self.assertEqual((await (await self.client.get("/api/devices")).json())["ducks"], [])

    async def test_bad_host_rejected(self):
        r = await self.client.post("/api/ducks", json={"host": "rm -rf /"})
        self.assertEqual(r.status, 400)

    async def test_unreachable_duck_not_added(self):
        async def fake_probe(host, timeout=3.0):
            return {"ok": False, "why": "No answer"}
        with mock.patch.object(srv, "probe", fake_probe):
            r = await self.client.post("/api/ducks", json={"host": "duck-0000.local"})
        self.assertEqual(r.status, 400)

    async def test_event_stream(self):
        ws = await self.client.ws_connect("/ws/events")
        hello = await ws.receive_json(timeout=2)
        self.assertEqual(hello["type"], "hello")
        await self.client.post("/api/estop", json={"source": "button"})
        seen = set()
        for _ in range(4):
            seen.add((await ws.receive_json(timeout=2))["type"])
            if {"estop", "log"} <= seen:
                break
        self.assertTrue({"estop", "log"} <= seen)
        await ws.close()


class HostCheck(unittest.IsolatedAsyncioTestCase):
    async def test_wrong_host_header_refused(self):
        with tempfile.TemporaryDirectory() as d:
            app = srv.make_app(d, default_ui_dir(), port=54321)
            client = TestClient(TestServer(app))
            await client.start_server()
            r = await client.get("/api/health", headers={"Host": "attacker.example:54321"})
            self.assertEqual(r.status, 421)
            r = await client.get("/api/health", headers={"Host": "127.0.0.1:54321"})
            self.assertEqual(r.status, 200)
            await client.close()


if __name__ == "__main__":
    unittest.main()


class VersionOrder(unittest.TestCase):
    def test_semantic_version_order(self):
        order = ["0.2.0", "0.2.1", "0.3.0-alpha", "0.3.0-alpha.1", "0.3.0-alpha.beta", "0.3.0-beta.2",
                 "0.3.0-beta.11", "0.3.0-rc.1", "0.3.0", "1.0.0"]
        for a, b in zip(order, order[1:]):
            self.assertTrue(versions.newer(b, a), f"{b} > {a}")
            self.assertFalse(versions.newer(a, b), f"{a} < {b}")
        self.assertFalse(versions.newer("0.3.0", "0.3.0"))
        self.assertFalse(versions.newer("junk", "0.1.0"))

    def test_release_builds_ignore_pre_releases(self):
        build = {"commit": "abc", "tag": "v1.0.0"}
        with mock.patch.object(versions, "BUILD", build), mock.patch.object(versions, "VERSION", "1.0.0"):
            self.assertEqual(versions.channel("1.0.0"), "release")
            self.assertEqual(versions.channel("1.0.0-beta.1"), "pre-release")
            self.assertEqual(versions.channel("1.0.0", {"commit": "abc", "tag": None}), "development")
            latest = versions.pick_latest([RELEASES[0], RELEASES[3]], current="1.0.0")
            self.assertEqual(latest["version"], "0.0.1")   # the beta is skipped for a release build
