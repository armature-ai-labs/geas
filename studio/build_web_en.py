"""Build an English copy of the Training Studio web UI from the upstream (Chinese) files.

Upstream files are never edited: this copies software/training-studio/web to studio/web-en and
replaces every Chinese text segment using i18n/en.json. Segments without a translation are left
as they are and listed, so a new upstream release shows exactly what needs translating.

  python3 studio/build_web_en.py [--check]
"""
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEGMENT = re.compile(r"[^`'\"<>{}\n]*[一-鿿][^`'\"<>{}\n]*")
TRANSLATE = (".js", ".html")
SKIP = {"guide.html"}  # long user guide, kept in Chinese for now


def _typographic(text: str) -> str:
    text = text.replace("'", "\u2019")
    out, opening = [], True
    for ch in text:
        if ch == '"':
            out.append("\u201c" if opening else "\u201d")
            opening = not opening
        else:
            out.append(ch)
    return "".join(out)


def build(src: Path, dst: Path) -> list[str]:
    table = json.loads((HERE / "i18n" / "en.json").read_text(encoding="utf-8"))
    # Segments sit inside JS string literals of any quote style: never insert ASCII quotes.
    table = {k: _typographic(v) for k, v in table.items()}
    missing = set()
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)

    def swap(match):
        text = match.group(0)
        core = text.strip()
        if core not in table:
            missing.add(core)
            return text
        lead = text[: len(text) - len(text.lstrip())]
        tail = text[len(text.rstrip()):]
        return lead + table[core] + tail

    for path in dst.rglob("*"):
        if path.suffix in TRANSLATE and path.name not in SKIP:
            s = path.read_text(encoding="utf-8")
            s = SEGMENT.sub(swap, s).replace('lang="zh-CN"', 'lang="en"').replace("lang='zh-CN'", "lang='en'")
            path.write_text(s, encoding="utf-8")
    return sorted(missing)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    import armature_studio

    missing = build(armature_studio.STUDIO_DIR / "web", HERE / "web-en")
    print(f"web-en built; {len(missing)} untranslated segments")
    for m in missing:
        print("  ", m)
    if "--check" in sys.argv and missing:
        raise SystemExit(1)
