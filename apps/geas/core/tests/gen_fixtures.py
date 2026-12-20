"""Reference numbers from lerobot_3d's Python code, for the Rust parity tests (tests/parity.rs).

    python -m venv venv && . venv/bin/activate && pip install numpy urchin open3d
    python core/tests/gen_fixtures.py /path/to/lerobot_3d

Writes core/tests/fixtures/*.json. Uses lerobot_3d's own rgbd.py (numpy), the same Open3D calls as its
get_fused_point_cloud, and urchin forward kinematics on the bundled URDFs.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d
from urchin import URDF

HERE = Path(__file__).resolve().parent
OUT = HERE / "fixtures"
ASSETS = HERE.parent / "assets"


def load_rgbd(lerobot_3d: Path):
    spec = importlib.util.spec_from_file_location("rgbd", lerobot_3d / "src/lerobot_3d/point_clouds/rgbd.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rot(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def pose(axis, angle, t):
    T = np.eye(4)
    T[:3, :3] = rot(axis, angle)
    T[:3, 3] = t
    return T


def rgbd_fixture(rgbd, rng):
    h, w, ch, cw = 48, 64, 40, 56
    depth = rng.integers(300, 2500, size=(h, w)).astype(np.uint16)
    depth[rng.random((h, w)) < 0.15] = 0
    K_d = np.array([[60.0, 0, 31.7], [0, 61.0, 23.2], [0, 0, 1]])
    K_c = np.array([[52.0, 0, 27.4], [0, 52.5, 19.6], [0, 0, 1]])
    T_cd = pose([0.2, 1, 0.1], 0.03, [0.015, -0.002, 0.001])
    color = rng.integers(0, 256, size=(ch, cw, 3)).astype(np.uint8)
    scale = 0.001
    pts = rgbd.depth_to_points(depth, K_d, scale, stride=1, max_depth=1.5)
    cpts, ccol = rgbd.colored_cloud(depth, K_d, scale, color, K_c, T_cd, stride=2, max_depth=2.0)
    reg = rgbd.register_depth_to_color(depth, K_d, scale, T_cd, K_c, color.shape)
    return {
        "depth": depth.ravel().tolist(), "width": w, "height": h, "color": color.ravel().tolist(),
        "color_width": cw, "color_height": ch, "depth_scale": scale, "K_depth": K_d.tolist(), "K_color": K_c.tolist(),
        "T_color_depth": T_cd.tolist(),
        "points_max1_5": pts.tolist(),
        "colored_points_stride2": cpts.tolist(), "colored_colors_stride2": ccol.tolist(),
        "registered": reg.ravel().tolist(),
    }


def open3d_fused(cams):
    """lerobot_3d get_fused_point_cloud, verbatim apart from the Datapoint fields (color here is RGB)."""
    merged = o3d.geometry.PointCloud()
    for c in cams:
        depth = np.ascontiguousarray(np.array(c["depth"], np.float32).reshape(c["h"], c["w"]))
        if c["mask"] is not None:
            depth[np.array(c["mask"]).reshape(c["h"], c["w"]) == 0] = 0.0
        intr = o3d.camera.PinholeCameraIntrinsic(c["w"], c["h"], c["fx"], c["fy"], c["cx"], c["cy"])
        rgb = np.ascontiguousarray(np.array(c["rgb"], np.uint8).reshape(c["h"], c["w"], 3))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(rgb), o3d.geometry.Image(depth), depth_scale=1.0 / c["depth_scale"],
            depth_trunc=c["max_depth"], convert_rgb_to_intensity=False)
        pc = o3d.geometry.PointCloud.create_from_rgbd_image(rgbd, intr)
        pc.transform(np.array(c["X_WC"]))
        merged += pc
    return np.asarray(merged.points), np.round(np.asarray(merged.colors) * 255).astype(int)


def fusion_fixture(rng):
    cams = []
    for i in range(2):
        h, w = 24, 32
        depth = rng.integers(200, 3000, size=h * w)
        depth[rng.random(h * w) < 0.1] = 0
        mask = (rng.random(h * w) > 0.3).astype(int).tolist() if i == 1 else None
        cams.append({
            "w": w, "h": h, "depth": depth.tolist(), "rgb": rng.integers(0, 256, size=h * w * 3).tolist(),
            "fx": 30.0 + i, "fy": 30.5, "cx": 15.3, "cy": 11.8, "depth_scale": 0.001, "max_depth": 2.2, "mask": mask,
            "X_WC": pose([1, -0.3, 0.4], 0.7 * (i + 1), [0.2 * i, 0.1, 0.5]).tolist(),
        })
    pts, cols = open3d_fused(cams)
    return {"cameras": cams, "points": pts.tolist(), "colors": cols.tolist()}


def fk_fixture(urdf_path, rng):
    robot = URDF.load(str(urdf_path), lazy_load_meshes=True)
    movable = [j for j in robot.actuated_joints]
    cases = []
    for _ in range(4):
        cfg = {}
        for j in movable:
            lo = j.limit.lower if j.limit is not None and j.limit.lower is not None else -np.pi
            hi = j.limit.upper if j.limit is not None and j.limit.upper is not None else np.pi
            cfg[j.name] = float(rng.uniform(lo, hi))
        fk = robot.link_fk(cfg=cfg)
        cases.append({"q": cfg, "poses": {link.name: T.tolist() for link, T in fk.items()}})
    return {"urdf": str(urdf_path.relative_to(ASSETS)), "cases": cases}


def main():
    lerobot_3d = Path(sys.argv[1]).resolve()
    rng = np.random.default_rng(7)
    OUT.mkdir(exist_ok=True)
    fixtures = {
        "rgbd.json": rgbd_fixture(load_rgbd(lerobot_3d), rng),
        "fusion.json": fusion_fixture(rng),
        "fk_so101.json": fk_fixture(ASSETS / "so101/so101_new_calib.urdf", rng),
        "fk_yam.json": fk_fixture(ASSETS / "yam/yam_station_linear_4310_d405.urdf", rng),
    }
    for name, data in fixtures.items():
        (OUT / name).write_text(json.dumps(data, separators=(",", ":")))
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
