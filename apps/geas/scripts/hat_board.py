#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The RPI Robot HAT as Geas draws it, from Pollen Robotics' KiCad project (github.com/pollen-robotics/elec_RPI_Robot_HAT,
Apache-2.0). Writes ui/boards/hat.json: outline, parts with their pads and nets, tracks, vias and the printed text.

  python3 apps/geas/scripts/hat_board.py <folder of elec_RPI_Robot_HAT>
"""
import json, math, pathlib, re, subprocess, sys

TOKEN = re.compile(r'"((?:[^"\\]|\\.)*)"|([()])|([^\s()]+)')
# Body heights in mm by part or footprint: not in the board file. From the makers' drawings, rounded.
HIGH = [(r"^J(1|2|9)$", 8.4), (r"^J(13|14|3|11)$", 7.5), (r"^J[5-8]$", 4.2), (r"^J4$", 8.5), (r"^C19$", 7.7), (r"^L4$", 4.5), (r"^U1$", 1.6), (r"^U2$", 0.9),
        (r"^U(5|6|7|9|10)$", 1.1), (r"^U3$", 1.1), (r"^U12$", 0.83), (r"^U8$", 0.8), (r"^MK1$", 1.0), (r"^Q", 1.1), (r"^D", 1.0), (r"^Y", 0.9), (r"^TH", 0.8)]

# Bodies that the board file does not draw, or draws with their mounting holes: width and depth, and the middle where known.
BODY = {"J1": (5.08, 6.2), "J2": (5.08, 6.2), "J9": (5.08, 6.2), "J4": (50.8, 5.0, 0.0, 11.05), "MK1": (2.8, 1.9), "U4": (2.0, 3.0)}


def parse(text):
    stack = [[]]
    for m in TOKEN.finditer(text):
        if m[2] == "(":
            stack.append([])
        elif m[2] == ")":
            x = stack.pop()
            stack[-1].append(x)
        else:
            stack[-1].append(m[1] if m[1] is not None else m[3])
    return stack[0][0]


def all_of(x, key):
    return [y for y in x if isinstance(y, list) and y and y[0] == key]


def one(x, key):
    return next(iter(all_of(x, key)), None)


def num(x, key, n=2):
    v = one(x, key)
    return [float(a) for a in v[1:1 + n]] if v else None


def main(folder):
    folder = pathlib.Path(folder)
    b = parse((folder / "elec_RPI_Robot_HAT.kicad_pcb").read_text(encoding="utf-8"))
    edge = [num(x, k) for x in all_of(b, "gr_line") if one(x, "layer")[1] == "Edge.Cuts" for k in ("start", "end")]
    xs, ys = [p[0] for p in edge], [p[1] for p in edge]
    cx, cy, w, h = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2, max(xs) - min(xs), max(ys) - min(ys)
    r2 = lambda v: round(v, 2)
    at = lambda p: [r2(p[0] - cx), r2(cy - p[1])]  # millimetres from the middle of the board, y up
    nets = [""]

    def net(x):
        n = one(x, "net")
        name = n[-1] if n else ""
        name = re.sub(r"^/Schematic/\w+/", "", names.get(name, name)).replace("{slash}", "/")
        if not name or name.startswith("unconnected"):
            return 0
        if name not in nets:
            nets.append(name)
        return nets.index(name)
    names = {n[1]: n[2] for n in all_of(b, "net") if len(n) > 2}

    parts, holes = [], []
    for f in all_of(b, "footprint"):
        prop = {p[1]: p[2] for p in all_of(f, "property")}
        ref, value = prop.get("Reference", ""), prop.get("Value", "")
        o = one(f, "at")
        fx, fy, turn = float(o[1]), float(o[2]), math.radians(float(o[3]) if len(o) > 3 else 0)
        c, s = math.cos(turn), math.sin(turn)
        place = lambda p: (fx + p[0] * c + p[1] * s, fy - p[0] * s + p[1] * c)
        bottom = one(f, "layer")[1] == "B.Cu"
        pads = []
        for p in all_of(f, "pad"):
            q, size = one(p, "at"), num(p, "size")
            drill = one(p, "drill")
            # KiCad gives a pad's angle with the footprint's own in it.
            a = math.radians(float(q[3]) if len(q) > 3 else 0)
            flat = abs(math.sin(a)) > 0.7
            pw, ph = (size[1], size[0]) if flat else size
            xy = at(place([float(q[1]), float(q[2])]))
            hole = next((float(v) for v in (drill or [])[1:] if isinstance(v, str) and re.match(r"[\d.]+$", v)), 0)
            if p[2] == "np_thru_hole" or (not p[1] and hole > 1.5):
                holes.append([*xy, r2(hole)])
            pads.append([p[1], *xy, r2(pw), r2(ph), 1 if p[3] in ("circle", "oval") else 0, net(p), r2(hole)])
        if re.match(r"(MountingHole|H1$|H4$|H5$|H6$)", ref) or not pads and not ref.startswith(("J", "U")):
            for p in pads:
                if p[7]:
                    holes.append([p[1], p[2], p[7]])
            continue
        if ref.startswith(("FID", "G", "H")) or not ref:
            continue
        # The body: the outline that the board file draws for assembly, else the pads.
        pts = []
        for k in ("fp_line", "fp_rect", "fp_poly", "fp_circle"):
            for g in all_of(f, k):
                if one(g, "layer") and one(g, "layer")[1] in ("F.Fab", "B.Fab"):
                    if k == "fp_poly":
                        pts += [[float(v[1]), float(v[2])] for v in all_of(one(g, "pts"), "xy")]
                    elif k == "fp_circle":
                        m, e = num(g, "center"), num(g, "end")
                        rad = math.dist(m, e)
                        pts += [[m[0] - rad, m[1] - rad], [m[0] + rad, m[1] + rad]]
                    else:
                        pts += [num(g, "start"), num(g, "end")]
        pts = [at(place(p)) for p in pts] or [[p[1] + i * p[3] / 2, p[2] + j * p[4] / 2] for p in pads for i in (-1, 1) for j in (-1, 1)]
        lo, hi = [min(p[i] for p in pts) for i in (0, 1)], [max(p[i] for p in pts) for i in (0, 1)]
        if ref in BODY:
            mid = BODY[ref][2:] or [sum(p[i] for p in pads) / len(pads) for i in (1, 2)]
            lo, hi = [mid[i] - BODY[ref][i] / 2 for i in (0, 1)], [mid[i] + BODY[ref][i] / 2 for i in (0, 1)]
        high = next((v for k, v in HIGH if re.match(k, ref)), 0.5)
        parts.append({"ref": ref, "value": value, "x": r2((lo[0] + hi[0]) / 2), "y": r2((lo[1] + hi[1]) / 2), "w": r2(hi[0] - lo[0]), "d": r2(hi[1] - lo[1]), "h": high,
                      "side": -1 if bottom else 1, "fit": not value.startswith("DNP"), "pads": pads})
    side = {"F.Cu": 1, "B.Cu": -1, "In2.Cu": 2}
    tracks = [[side[one(x, "layer")[1]], *at(num(x, "start")), *at(num(x, "end")), r2(num(x, "width", 1)[0]), net(x)] for x in all_of(b, "segment") if one(x, "layer")[1] in side]
    vias = [[*at(num(x, "at")), net(x)] for x in all_of(b, "via")]
    text = [[x[1].replace("\\n", "\n"), *at([float(v) for v in one(x, "at")[1:3]])] for x in all_of(b, "gr_text") if one(x, "layer")[1] == "F.SilkS"]
    commit = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    out = {"source": "github.com/pollen-robotics/elec_RPI_Robot_HAT, Apache-2.0, ASE01187-D1", "commit": commit, "w": r2(w), "h": r2(h), "t": 1.0, "r": 3.5,
           "holes": holes, "nets": nets, "parts": sorted(parts, key=lambda p: p["ref"]), "tracks": tracks, "vias": vias, "text": text}
    to = pathlib.Path(__file__).resolve().parents[1] / "ui/boards/hat.json"
    to.parent.mkdir(exist_ok=True)
    to.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    print(to, f"{to.stat().st_size / 1e3:.0f} kB", len(parts), "parts", len(nets) - 1, "nets", len(tracks), "tracks")


main(sys.argv[1])
