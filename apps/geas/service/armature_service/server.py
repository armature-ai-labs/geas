"""The local HTTP service behind the Armature Studio window (and any browser on this computer).

Who may do what:
- Only this computer can send commands. Requests from other computers (when --lan lets them connect at all)
  can watch: GET and the event stream, nothing else.
- On this computer, a command must come from Studio's own page (same Origin) or carry the app's token, so
  another website open in a browser cannot press buttons here.
- The Host header must name this service, which stops DNS-rebinding tricks.
"""
import asyncio
import hmac
import ipaddress
import json
import os
from pathlib import Path

from aiohttp import WSMsgType, web

from . import VERSION, catalog
from . import version as versions
from .computer import Checks
from .ducks import Ducks, probe
from .estop import EStop
from .logbook import Logbook

SAFE = ("GET", "HEAD", "OPTIONS")


def _loopback(request):
    peer = request.remote or ""
    try:
        return ipaddress.ip_address(peer.split("%")[0]).is_loopback
    except ValueError:
        return False


class Settings:
    """Small per-user settings file (settings.json in the data folder)."""

    DEFAULTS = {"check_updates": True}

    def __init__(self, path):
        self.path = Path(path)
        try:
            saved = json.loads(self.path.read_text())
        except (OSError, ValueError):
            saved = {}
        self.values = {k: saved.get(k, v) for k, v in self.DEFAULTS.items()}

    def update(self, changes):
        for k, v in changes.items():
            if k not in self.DEFAULTS or type(v) is not type(self.DEFAULTS[k]):
                raise ValueError(f"Unknown or invalid setting: {k}")
            self.values[k] = v
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.values, indent=2))
        os.replace(tmp, self.path)
        return self.values


def make_app(data_dir, ui_dir, token=None, port=0, lan=False, updates=None, changelog=None):
    data_dir = Path(data_dir)
    log = Logbook(data_dir / "studio-log.jsonl")
    settings = Settings(data_dir / "settings.json")
    updates = updates or versions.UpdateChecker()
    # Bundled: CHANGELOG.md next to ui/. From a checkout: the repo's CHANGELOG.md, two folders above apps/geas.
    here = Path(ui_dir).resolve().parent
    changelog = Path(changelog) if changelog else next(
        (p for p in (here / "CHANGELOG.md", here.parent.parent / "CHANGELOG.md") if p.is_file()), here / "CHANGELOG.md")
    estop = EStop(log)
    ducks = Ducks(data_dir / "ducks.json", log)
    checks = Checks(data_dir / "duck-checks", log)
    sockets = set()

    def own_hosts():
        p = request_port[0] or port
        return {f"127.0.0.1:{p}", f"localhost:{p}", f"[::1]:{p}"}

    request_port = [port]

    @web.middleware
    async def guard(request, handler):
        if request.path.startswith("/api/") or request.path.startswith("/ws/"):
            host = request.headers.get("Host", "")
            if not lan and request_port[0] and host not in own_hosts():
                return web.json_response({"ok": False, "error": "Wrong host"}, status=421)
            command = request.method not in SAFE
            if command:
                if not _loopback(request):
                    return web.json_response({"ok": False, "error": "Other computers can watch but not control"},
                                             status=403)
                origin = request.headers.get("Origin")
                given = request.headers.get("X-Armature-Token", "")
                same = origin is None or origin.split("//", 1)[-1] in own_hosts()
                if not same and not (token and hmac.compare_digest(given, token)):
                    return web.json_response({"ok": False, "error": "Commands only from Studio itself"}, status=403)
        return await handler(request)

    async def broadcast(msg):
        for q in list(sockets):
            try:
                q.put_nowait(msg)
            except asyncio.QueueFull:
                pass

    async def health(request):
        return web.json_response({"ok": True, "service": "armature-studio", "version": VERSION,
                                  "channel": versions.channel(), "pid": os.getpid()})

    async def about(request):
        return web.json_response({"ok": True, **versions.about(changelog), "settings": settings.values})

    async def settings_get(request):
        return web.json_response({"ok": True, **settings.values})

    async def settings_patch(request):
        try:
            values = settings.update(await request.json())
        except (ValueError, TypeError, AttributeError) as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)
        return web.json_response({"ok": True, **values})

    async def run_update_check(force):
        before = (updates.last or {}).get("available")
        r = await updates.check(force=force)
        if r["available"] and not before:
            log.add(f"Armature Studio {r['latest']['version']} is available (you have {VERSION})", source="updates")
        await broadcast({"type": "update", "update": r})
        return r

    async def updates_get(request):
        """The last update check (no network call)."""
        return web.json_response({"ok": True, "update": updates.last, "enabled": settings.values["check_updates"]})

    async def updates_check(request):
        """Check GitHub now (a command, so only Studio itself can make this computer reach out)."""
        return web.json_response({"ok": True, "update": await run_update_check(force=True)})

    async def get_catalog(request):
        return web.json_response({"ok": True, "kinds": catalog.KINDS})

    async def devices(request):
        return web.json_response({"ok": True, "ducks": ducks.items, "arms": [], "estop": estop.state()})

    async def body(request):
        try:
            data = await request.json()
        except (ValueError, UnicodeDecodeError):
            data = None
        if not isinstance(data, dict):
            raise web.HTTPBadRequest(text=json.dumps({"ok": False, "error": "Expected a JSON object"}),
                                     content_type="application/json")
        return data

    async def duck_probe(request):
        data = await body(request)
        return web.json_response(await probe(str(data.get("host", "")).strip()))

    async def duck_add(request):
        data = await body(request)
        host = str(data.get("host", "")).strip()
        res = await probe(host)
        if not res["ok"] and not data.get("force"):
            return web.json_response({"ok": False, "error": res["why"]}, status=400)
        try:
            d = ducks.add(host, data.get("nickname"))
        except ValueError as e:
            return web.json_response({"ok": False, "error": str(e)}, status=400)
        await broadcast({"type": "devices"})
        return web.json_response({"ok": True, "duck": d})

    async def duck_patch(request):
        data = await body(request)
        try:
            d = ducks.rename(request.match_info["id"], str(data.get("nickname", "")))
        except KeyError:
            return web.json_response({"ok": False, "error": "No such duck"}, status=404)
        await broadcast({"type": "devices"})
        return web.json_response({"ok": True, "duck": d})

    async def duck_delete(request):
        await checks.stop(request.match_info["id"])
        d = ducks.remove(request.match_info["id"])
        if d:
            checks.forget(d["id"])
            log.add(f"Removed {d['nickname']} ({d['host']})", device=d["nickname"])
        await broadcast({"type": "devices"})
        return web.json_response({"ok": bool(d)})

    async def duck_status(request):
        d = ducks.get(request.match_info["id"])
        if not d:
            return web.json_response({"ok": False, "error": "No such duck"}, status=404)
        return web.json_response({"ok": True, "duck": d, "probe": await probe(d["host"], timeout=2.5)})

    def known_duck(request):
        d = ducks.get(request.match_info["id"])
        if not d:
            raise web.HTTPNotFound(text=json.dumps({"ok": False, "error": "No such duck"}), content_type="application/json")
        return d

    async def duck_computer(request):
        """How well this duck's own computer keeps up: the running check, if any, and the last one."""
        return web.json_response({"ok": True, **checks.view(known_duck(request)["id"])})

    async def duck_check_start(request):
        d = known_duck(request)
        try:
            checks.start(d, (await body(request)).get("minutes", 10))
        except ValueError as e:
            return web.json_response({"ok": False, "error": str(e)}, status=409)
        return web.json_response({"ok": True})

    async def duck_check_stop(request):
        return web.json_response({"ok": await checks.stop(known_duck(request)["id"])})

    async def estop_get(request):
        return web.json_response({"ok": True, **estop.state()})

    async def estop_post(request):
        try:
            data = await request.json()
        except (ValueError, UnicodeDecodeError):
            data = {}
        data = data if isinstance(data, dict) else {}
        extra = []
        duck = data.get("duck")         # The app shell reports what it did in the duck windows
        if isinstance(duck, list):
            for r in duck[:16]:
                if isinstance(r, dict):
                    extra.append({"device": str(r.get("id", "duck"))[:40], "name": str(r.get("name", "microDuck"))[:40],
                                  "ok": bool(r.get("ok")), "result": str(r.get("result", ""))[:200]})
        st = await estop.trigger(str(data.get("source", "button"))[:40], extra)
        await broadcast({"type": "estop", "estop": st})
        return web.json_response({"ok": True, **st})

    async def estop_reset(request):
        st = estop.reset()
        await broadcast({"type": "estop", "estop": st})
        return web.json_response({"ok": True, **st})

    async def logs(request):
        try:
            since = int(request.query.get("since", "0"))
        except ValueError:
            since = 0
        return web.json_response({"ok": True, "items": log.since(since), "seq": log.seq})

    async def log_post(request):
        data = await body(request)
        item = log.add(str(data.get("message", ""))[:2000], level=str(data.get("level", "info")),
                       device=str(data.get("device", "studio")), source=str(data.get("source", "app")))
        return web.json_response({"ok": True, "item": item})

    async def events(request):
        ws = web.WebSocketResponse(heartbeat=20)
        await ws.prepare(request)
        q = asyncio.Queue(maxsize=500)
        sockets.add(q)
        log.listeners.add(q)
        await ws.send_json({"type": "hello", "version": VERSION, "estop": estop.state(), "seq": log.seq})

        async def pump():
            while True:
                await ws.send_json(await q.get())

        task = asyncio.create_task(pump())
        try:
            async for msg in ws:
                if msg.type == WSMsgType.ERROR:
                    break                  # The stream is watch-only: incoming messages are ignored
        finally:
            task.cancel()
            sockets.discard(q)
            log.listeners.discard(q)
        return ws

    async def index(request):
        return web.FileResponse(Path(ui_dir) / "index.html", headers={"Cache-Control": "no-store"})

    async def on_startup(app):
        a = versions.about()
        build = ", ".join(x for x in (a["channel"], a["commit"] and f"commit {a['commit']}", a["built"] and f"built {a['built']}") if x)
        log.add(f"Armature Studio service {VERSION} started ({build})", source="service")
        if settings.values["check_updates"]:
            app["update_task"] = asyncio.create_task(run_update_check(force=False))

    app = web.Application(middlewares=[guard], client_max_size=1 << 20)
    app["log"], app["estop"], app["ducks"], app["checks"], app["port"] = log, estop, ducks, checks, request_port
    async def on_cleanup(app):
        await checks.close()
        task = app.get("update_task")
        if task and not task.done():
            task.cancel()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    r = app.router
    r.add_get("/", index)
    r.add_get("/api/health", health)
    r.add_get("/api/about", about)
    r.add_get("/api/settings", settings_get)
    r.add_patch("/api/settings", settings_patch)
    r.add_get("/api/updates", updates_get)
    r.add_post("/api/updates/check", updates_check)
    r.add_get("/api/catalog", get_catalog)
    r.add_get("/api/devices", devices)
    r.add_post("/api/ducks/probe", duck_probe)
    r.add_post("/api/ducks", duck_add)
    r.add_patch("/api/ducks/{id}", duck_patch)
    r.add_delete("/api/ducks/{id}", duck_delete)
    r.add_get("/api/ducks/{id}/status", duck_status)
    r.add_get("/api/ducks/{id}/computer", duck_computer)
    r.add_post("/api/ducks/{id}/computer/check", duck_check_start)
    r.add_post("/api/ducks/{id}/computer/stop", duck_check_stop)
    r.add_get("/api/estop", estop_get)
    r.add_post("/api/estop", estop_post)
    r.add_post("/api/estop/reset", estop_reset)
    r.add_get("/api/logs", logs)
    r.add_post("/api/logs", log_post)
    r.add_get("/ws/events", events)
    r.add_static("/", path=str(ui_dir), show_index=False)
    return app
