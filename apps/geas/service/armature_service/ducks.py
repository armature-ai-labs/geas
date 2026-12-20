"""microDucks this computer knows. Each duck runs its own Studio on port 8000; we keep its address and nickname."""
import asyncio
import json
import re
import time
import uuid

import aiohttp

PORT = 8000
HOST_RE = re.compile(r"^[A-Za-z0-9.-]{1,253}$")


def valid_host(host):
    return bool(host) and bool(HOST_RE.match(host)) and not host.startswith(("-", "."))


class Ducks:
    def __init__(self, path, log):
        self.path, self.log = path, log
        self.items = []
        try:
            self.items = json.loads(path.read_text()).get("ducks", [])
        except (OSError, ValueError):
            self.items = []

    def save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"ducks": self.items}, indent=1))
        tmp.replace(self.path)

    def get(self, duck_id):
        return next((d for d in self.items if d["id"] == duck_id), None)

    def add(self, host, nickname=None):
        host = host.strip().lower()
        if not valid_host(host):
            raise ValueError("That is not a valid duck address")
        existing = next((d for d in self.items if d["host"] == host), None)
        if existing:
            if nickname:
                existing["nickname"] = nickname.strip()[:40]
                self.save()
            return existing
        d = {"id": uuid.uuid4().hex[:12], "kind": "microduck", "host": host,
             "nickname": (nickname or "microDuck").strip()[:40] or "microDuck", "added": time.time()}
        self.items.append(d)
        self.save()
        self.log.add(f"Added {d['nickname']} at {host}", device=d["nickname"], source="studio")
        return d

    def rename(self, duck_id, nickname):
        d = self.get(duck_id)
        if not d:
            raise KeyError(duck_id)
        d["nickname"] = nickname.strip()[:40] or d["nickname"]
        self.save()
        return d

    def remove(self, duck_id):
        d = self.get(duck_id)
        self.items = [x for x in self.items if x["id"] != duck_id]
        self.save()
        return d


async def probe(host, timeout=3.0):
    """Ask host:8000 whether it is Armature Studio. Reads only; never signs in or changes anything."""
    if not valid_host(host):
        return {"ok": False, "why": "Not a valid address"}
    url = f"http://{host}:{PORT}/api/session"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as s:
            async with s.get(url, headers={"Accept": "application/json"}) as r:
                text = await r.text()
                if r.status < 500 and any(k in text for k in ('"csrf"', '"has_password"', '"duck"')):
                    try:
                        data = json.loads(text)
                    except ValueError:
                        data = {}
                    return {"ok": True, "url": f"http://{host}:{PORT}/", "duck": data.get("duck"),
                            "version": data.get("version") if isinstance(data.get("version"), str) else None,
                            "signed_in": bool(data.get("authenticated") or data.get("ok"))}
                return {"ok": False, "why": f"{host}:{PORT} answered, but not as Armature Studio"}
    except aiohttp.ClientConnectorDNSError:
        return {"ok": False, "why": f"Can't find {host} on this network"}
    except (asyncio.TimeoutError, TimeoutError):
        return {"ok": False, "why": f"{host} did not answer within {timeout:g} s"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"No answer from {host}:{PORT} ({type(e).__name__})"}
