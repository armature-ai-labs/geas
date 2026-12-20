"""Which Armature Studio this is, and whether there is a newer one.

Build info comes from `_build.py`, which scripts/build_service.sh writes into packaged builds (commit, date, and the
release tag when the Release workflow built it). Running from a checkout, it is a development build and the commit
comes from git. The update check reads GitHub Releases for this public repository: no account, nothing sent but the
request itself, and only when the user allows it (Settings).
"""
import asyncio
import json
import re
import subprocess
import time
from pathlib import Path

import aiohttp

from . import VERSION

REPO = "armature-ai-labs/armature-studio"
RELEASES_URL = f"https://github.com/{REPO}/releases"
API_URL = f"https://api.github.com/repos/{REPO}/releases?per_page=20"
SEMVER = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$")

try:
    from ._build import BUILD  # written by scripts/build_service.sh
except ImportError:  # running from a checkout
    BUILD = None


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short=10", "HEAD"], cwd=Path(__file__).parent,
                             capture_output=True, text=True, timeout=2)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def parse(v):
    """(major, minor, patch, pre) or None. pre is a tuple, empty for a release."""
    m = SEMVER.match(v or "")
    if not m:
        return None
    pre = tuple(int(p) if p.isdigit() else p for p in m.group(4).split(".")) if m.group(4) else ()
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), pre


def newer(a, b):
    """True if version a is newer than version b (semantic version order: 0.3.0-beta.1 < 0.3.0)."""
    pa, pb = parse(a), parse(b)
    if not pa or not pb:
        return False
    if pa[:3] != pb[:3]:
        return pa[:3] > pb[:3]
    if not pa[3] or not pb[3]:
        return not pa[3] and bool(pb[3])  # a release beats its own pre-releases
    for x, y in zip(pa[3], pb[3]):
        if x != y:
            if isinstance(x, int) != isinstance(y, int):
                return isinstance(y, int)  # numbers sort before words
            return x > y
    return len(pa[3]) > len(pb[3])


_UNSET = object()


def channel(v=None, build=_UNSET):
    """release or pre-release for builds the Release workflow made (they carry a tag); development otherwise
    (running from a checkout, or a package built on someone's own computer)."""
    v = v or VERSION
    build = BUILD if build is _UNSET else build
    if not build or not build.get("tag"):
        return "development"
    return "pre-release" if parse(v) and parse(v)[3] else "release"


def about(changelog_path=None):
    b = BUILD or {}
    info = {
        "version": VERSION,
        "channel": channel(),
        "commit": b.get("commit") or _git_commit(),
        "built": b.get("built"),
        "tag": b.get("tag"),
        "releases_url": RELEASES_URL,
        "whats_new": None,
    }
    info["unreleased"] = None
    if changelog_path and Path(changelog_path).is_file():
        text = Path(changelog_path).read_text(encoding="utf-8")
        info["whats_new"] = changelog_section(text, VERSION)
        if info["channel"] == "development":  # merged since the last release, not in one yet
            info["unreleased"] = changelog_section(text, "Unreleased") or None
    return info


def changelog_section(text, version):
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", text, re.M | re.S)
    return m.group(1).strip() if m else None


def pick_latest(releases, current=VERSION):
    """The newest published release. Pre-releases count only if this build is one (or a development build)."""
    want_pre = channel(current) != "release"
    best = None
    for r in releases:
        if r.get("draft") or (r.get("prerelease") and not want_pre):
            continue
        v = (r.get("tag_name") or "").removeprefix("v")
        if parse(v) and (best is None or newer(v, best["version"])):
            best = {"version": v, "tag": r["tag_name"], "url": r.get("html_url") or f"{RELEASES_URL}/tag/{r['tag_name']}",
                    "notes": _changes_only(r.get("body") or ""), "published": r.get("published_at"), "prerelease": bool(r.get("prerelease"))}
    return best


def _changes_only(body):
    """A release's notes without the download instructions the Release workflow adds after a --- line."""
    return re.split(r"^---\s*$", body.replace("\r\n", "\n"), maxsplit=1, flags=re.M)[0].strip()


class UpdateChecker:
    """Checks GitHub at most once an hour unless forced; remembers the last answer."""

    def __init__(self, fetch=None, ttl=3600):
        self.fetch = fetch or self._fetch
        self.ttl = ttl
        self.last = None
        self._lock = asyncio.Lock()

    @staticmethod
    async def _fetch():
        headers = {"Accept": "application/vnd.github+json", "User-Agent": f"ArmatureStudio/{VERSION}"}
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=8)) as s:
            async with s.get(API_URL, headers=headers) as r:
                if r.status != 200:
                    raise RuntimeError(f"GitHub answered {r.status}")
                return json.loads(await r.text())

    async def check(self, force=False):
        async with self._lock:
            if self.last and not force and time.time() - self.last["checked_at"] < self.ttl:
                return self.last
            result = {"checked_at": time.time(), "current": VERSION, "latest": None, "available": False, "error": None}
            try:
                latest = pick_latest(await self.fetch())
                result["latest"] = latest
                result["available"] = bool(latest and newer(latest["version"], VERSION))
            except Exception as e:  # noqa: BLE001  (offline, rate limited, GitHub down: say so, never fail)
                result["error"] = f"Couldn't reach GitHub ({type(e).__name__}: {e})"[:200]
            self.last = result
            return result
