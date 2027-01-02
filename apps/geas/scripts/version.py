#!/usr/bin/env python3
"""The Geas app's version, kept the same everywhere it is written down. It is Geas's version: the root
scripts/set-version.sh sets the crates and calls this for the app.

    python3 scripts/version.py                 # show the version in each file; fails if they differ
    python3 scripts/version.py check --tag v0.3.0   # also fail unless the tag matches (the Release workflow)
    python3 scripts/version.py set 0.3.0       # write 0.3.0 everywhere and date CHANGELOG's Unreleased section
    python3 scripts/version.py set 0.3.0-beta.1     # a pre-release
    python3 scripts/version.py build           # the version of a build from this commit: 0.3.0, or 0.3.0-dev.64
    python3 scripts/version.py notes 0.3.0     # that version's CHANGELOG section (the release notes)

Versions are semantic: MAJOR.MINOR.PATCH, with an optional -pre-release suffix (0.3.0-beta.1). A plain version is
published as a normal release; one with a suffix as a pre-release. A build between releases is 0.3.0-dev.64: on the way
to 0.3.0, 64 commits after the last release. Nobody writes that number down; it comes from git.
"""
import datetime as dt
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEMVER = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$")
CHANGELOG = ROOT.parent.parent / "CHANGELOG.md"   # the repo's CHANGELOG: one version covers Geas and its app


def _json(path, *keys):
    def get():
        d = json.loads(path.read_text())
        for k in keys:
            d = d[k]
        return d

    def put(v):
        d = json.loads(path.read_text())
        t = d
        for k in keys[:-1]:
            t = t[k]
        t[keys[-1]] = v
        path.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n")

    return get, put


def _regex(path, pattern):
    rx = re.compile(pattern, re.M | re.S)

    def get():
        m = rx.search(path.read_text())
        return m.group(2) if m else None

    def put(v):
        text = path.read_text()
        new, n = rx.subn(lambda m: m.group(1) + v + m.group(3), text, count=1)
        if n != 1:
            raise SystemExit(f"{path.relative_to(ROOT)}: version not found")
        path.write_text(new)

    return get, put


FILES = {
    "app/src-tauri/tauri.conf.json": _json(ROOT / "app/src-tauri/tauri.conf.json", "version"),
    "app/src-tauri/Cargo.toml": _regex(ROOT / "app/src-tauri/Cargo.toml", r'(\[package\][^\[]*?\nversion = ")([^"]+)(")'),
    "app/src-tauri/Cargo.lock": _regex(ROOT / "app/src-tauri/Cargo.lock", r'(name = "armature-studio"\nversion = ")([^"]+)(")'),
    "app/package.json": _json(ROOT / "app/package.json", "version"),
    "app/package-lock.json": _json(ROOT / "app/package-lock.json", "version"),
    "app/package-lock.json (root package)": _json(ROOT / "app/package-lock.json", "packages", "", "version"),
    "service/Cargo.toml": _regex(ROOT / "service/Cargo.toml", r'(\[package\][^\[]*?\nversion = ")([^"]+)(")'),
    "service/Cargo.lock": _regex(ROOT / "service/Cargo.lock", r'(name = "geas-service"\nversion = ")([^"]+)(")'),
    "app/src-tauri/Cargo.lock (service)": _regex(ROOT / "app/src-tauri/Cargo.lock", r'(name = "geas-service"\nversion = ")([^"]+)(")'),
}


def versions():
    return {name: get() for name, (get, _) in FILES.items()}


def check(tag=None):
    found = versions()
    width = max(map(len, found))
    for name, v in found.items():
        print(f"{name:<{width}}  {v}")
    distinct = set(found.values())
    if len(distinct) != 1:
        raise SystemExit(f"versions differ: {', '.join(sorted(map(str, distinct)))}. Fix with: python3 scripts/version.py set X.Y.Z")
    (v,) = distinct
    if not SEMVER.match(v or ""):
        raise SystemExit(f"{v!r} is not a semantic version (MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-pre)")
    if tag is not None and tag.removeprefix("v") != v:
        raise SystemExit(f"tag {tag} does not match the app's version {v}")
    print(f"version {v} ({'pre-release' if '-' in v else 'release'})")
    return v


def section(version, text=None):
    """CHANGELOG lines under `## [version]`, up to the next `## [`."""
    text = CHANGELOG.read_text() if text is None else text
    m = re.search(rf"^## \[{re.escape(version)}\][^\n]*\n(.*?)(?=^## \[|\Z)", text, re.M | re.S)
    return m.group(1).strip() if m else None


def set_version(v):
    if not SEMVER.match(v):
        raise SystemExit(f"{v!r} is not a semantic version (MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-pre)")
    for _, put in FILES.values():
        put(v)
    text = CHANGELOG.read_text()
    if section(v, text) is None:
        today = dt.date.today().isoformat()
        if "## [Unreleased]" not in text:
            raise SystemExit("CHANGELOG.md has no '## [Unreleased]' section to date")
        text = text.replace("## [Unreleased]", f"## [Unreleased]\n\n## [{v}] - {today}", 1)
        CHANGELOG.write_text(text)
        print(f"CHANGELOG.md: Unreleased is now [{v}] - {today}")
    check()


def after(tag, commits):
    """The version of a build `commits` after the release `tag`."""
    m = SEMVER.match(tag.removeprefix("v"))
    if not m:
        raise SystemExit(f"{tag} is not a release tag")
    if commits == 0:
        return tag.removeprefix("v")
    # After a pre-release (0.3.0-beta.1) the next version is still 0.3.0.
    nxt = f"{m[1]}.{m[2]}.{m[3]}" if m[4] else f"{m[1]}.{int(m[2]) + 1}.0"
    return f"{nxt}-dev.{commits}"


def build_version():
    def git(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"git {' '.join(a)}: {r.stderr.strip()}\nRun git fetch --tags first.")
        return r.stdout.strip()

    tag = git("describe", "--tags", "--abbrev=0", "--match", "v[0-9]*")
    return after(tag, int(git("rev-list", "--count", f"{tag}..HEAD")))


def main(argv):
    cmd = argv[0] if argv else "check"
    if cmd == "check":
        tag = argv[argv.index("--tag") + 1] if "--tag" in argv else None
        check(tag)
    elif cmd == "set" and len(argv) == 2:
        set_version(argv[1].removeprefix("v"))
    elif cmd == "build" and len(argv) == 1:
        print(build_version())
    elif cmd == "notes" and len(argv) == 2:
        notes = section(argv[1].removeprefix("v"))
        if notes is None:
            raise SystemExit(f"CHANGELOG.md has no section for {argv[1]}")
        print(notes)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
