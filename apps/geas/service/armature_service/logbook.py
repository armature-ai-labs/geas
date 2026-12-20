"""One timeline for every device and for Studio itself. Kept in memory for the UI and appended to a file."""
import asyncio
import json
import time
from collections import deque

LEVELS = ("info", "warn", "error")


class Logbook:
    def __init__(self, path=None, keep=2000):
        self.path = path
        self.items = deque(maxlen=keep)
        self.seq = 0
        self.listeners = set()

    def add(self, message, level="info", device="studio", source="studio", **extra):
        level = level if level in LEVELS else "info"
        self.seq += 1
        item = {"seq": self.seq, "t": time.time(), "level": level, "device": str(device)[:80],
                "source": str(source)[:40], "message": str(message)[:2000]}
        if extra:
            item["data"] = extra
        self.items.append(item)
        if self.path:
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(item) + "\n")
            except OSError:
                pass
        for q in list(self.listeners):
            try:
                q.put_nowait({"type": "log", "item": item})
            except asyncio.QueueFull:
                pass
        return item

    def since(self, seq=0, limit=500):
        out = [i for i in self.items if i["seq"] > seq]
        return out[-limit:]
