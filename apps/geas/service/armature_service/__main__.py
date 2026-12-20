"""python -m armature_service [--port N] [--token T] [--ui DIR] [--data DIR] [--lan] [--open] [--smoke-test]

The desktop app starts this with a free port and a secret token. Run it on its own to use Studio in a browser
(cameras work there today): python -m armature_service --port 8770 --open
"""
import argparse
import asyncio
import os
import socket
import sys
import tempfile
import webbrowser

from aiohttp import web

from . import VERSION
from .paths import data_dir, default_ui_dir
from .server import make_app
from .version import UpdateChecker


async def _no_releases():
    return []  # the smoke test never reaches out to GitHub


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ui_dir(given):
    if given:
        return given
    if getattr(sys, "frozen", False):            # PyInstaller folder build: ui/ sits next to it in the app
        here = os.path.dirname(sys.executable)
        for cand in (os.path.join(here, "..", "ui"), os.path.join(here, "ui")):
            if os.path.isfile(os.path.join(cand, "index.html")):
                return os.path.abspath(cand)
    return str(default_ui_dir())


async def smoke(args):
    import aiohttp
    port = free_port()
    with tempfile.TemporaryDirectory() as d:
        app = make_app(d, ui_dir(args.ui), token="smoke", port=port, updates=UpdateChecker(fetch=_no_releases))
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        base = f"http://127.0.0.1:{port}"
        async with aiohttp.ClientSession() as s:
            async with s.get(base + "/api/health") as r:
                h = await r.json()
            async with s.get(base + "/") as r:
                page = await r.text()
            # As the app does it: report one stopped device, so the stop latches (with nothing connected it would not)
            dev = [{"id": "smoke", "name": "Smoke test", "ok": True, "result": "stopped"}]
            async with s.post(base + "/api/estop", json={"source": "smoke", "duck": dev}) as r:
                st = await r.json()
        await runner.cleanup()
    ok = h.get("ok") and "<title>Geas</title>" in page and st.get("latched")
    print(f"smoke test {'passed' if ok else 'FAILED'}: version {h.get('version')}")
    return 0 if ok else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="armature-service", description="Armature Studio local service")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--token", default=os.environ.get("ARMATURE_STUDIO_TOKEN"))
    p.add_argument("--ui")
    p.add_argument("--data")
    p.add_argument("--lan", action="store_true", help="let other computers watch (never control)")
    p.add_argument("--open", action="store_true", help="open Studio in the default browser")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--version", action="store_true")
    args = p.parse_args(argv)
    if args.version:
        print(VERSION)
        return 0
    if args.smoke_test:
        return asyncio.run(smoke(args))
    port = args.port or free_port()
    app = make_app(data_dir(args.data), ui_dir(args.ui), token=args.token, port=port, lan=args.lan)
    url = f"http://127.0.0.1:{port}/"
    print(f"ARMATURE_STUDIO_READY {url}", flush=True)     # The desktop app waits for this line
    if args.open:
        webbrowser.open(url)
    web.run_app(app, host="0.0.0.0" if args.lan else "127.0.0.1", port=port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
