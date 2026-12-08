"""Write RealEstate10K-style camera files (VideoX-Fun / CameraCtrl format) for one scene, all six cameras.

Each line after the header: frame fx fy cx cy 0 0 <3x4 world->camera, row-major>, intrinsics normalised by the
source image size (3504x2272). World = ego frame at t0 (x forward, y left, z up), scaled by --scale (units per metre).
The path is the scene's expert_like (validation) or a planner path, densified to 121 frames at 24 fps (0..5.0 s).

Usage: python make_camera_poses.py --parquet VAL.parquet --sid 0000903 [--path expert_like] [--scale 0.05] --out DIR
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from warp_render import _CAL, CAMS, SRC_H, SRC_W  # noqa: E402

N_FRAMES, FPS = 121, 24


def load(parquet, sid):
    pf = pq.ParquetFile(parquet)
    for g in range(pf.num_row_groups):
        ids = pf.read_row_group(g, columns=["scenario_id"]).column("scenario_id").to_pylist()
        if sid in ids:
            return pf.read_row_group(g, columns=["trajectory", "driving_instruction"]).slice(ids.index(sid), 1).to_pylist()[0]
    raise SystemExit(f"{sid} not in {parquet}")


def dense_path(past, future):
    """Positions and headings at 24 fps for t = 0..5.0 s; t0 = last past point = origin."""
    t_known = np.concatenate([0.2 * np.arange(-len(past) + 1, 1), 0.2 * np.arange(1, len(future) + 1)])
    xy = np.concatenate([past, future])
    t = np.arange(N_FRAMES) / FPS
    x, y = np.interp(t, t_known, xy[:, 0]), np.interp(t, t_known, xy[:, 1])
    # heading from a finer, wider sampling so it is smooth and defined at t0
    tf = np.arange(-0.4, 5.0 + 1e-9, 1 / FPS)
    xf, yf = np.interp(tf, t_known, xy[:, 0]), np.interp(tf, t_known, xy[:, 1])
    yaw_f = np.unwrap(np.arctan2(np.gradient(yf), np.gradient(xf)))
    k = 9  # ~0.375 s moving average
    yaw_f = np.convolve(np.pad(yaw_f, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
    yaw = np.interp(t, tf, yaw_f)
    yaw -= yaw[0]  # ego frame at t0 has heading 0
    return np.stack([x, y], 1), yaw


def rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--sid", required=True)
    ap.add_argument("--path", default="expert_like")
    ap.add_argument("--scale", type=float, default=0.05, help="pose units per metre")
    ap.add_argument("--out", required=True)
    ap.add_argument("--traj-jsonl", help="take the future path from this file (future_trajectory of --sid), e.g. our planner")
    a = ap.parse_args()
    row = load(a.parquet, a.sid)
    past = np.asarray(row["trajectory"]["past"], float)
    if a.traj_jsonl:
        fut = next(np.asarray(r["future_trajectory"], float) for r in map(json.loads, open(a.traj_jsonl))
                   if r["scenario_id"] == a.sid)
        a.path = "planner:" + Path(a.traj_jsonl).parent.name
    else:
        fut = np.asarray(row["trajectory"][a.path], float)
    xy, yaw = dense_path(past, fut)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for cam in CAMS:
        fx, cx, cy, R, tcal = _CAL[cam]
        R, tcal = np.asarray(R), np.asarray(tcal)
        lines = [f"{a.sid} {cam} path={a.path} scale={a.scale}"]
        for i in range(N_FRAMES):
            Rw = R @ rz(yaw[i]).T                      # world -> camera rotation at frame i
            p = np.array([xy[i, 0], xy[i, 1], 0.0])
            tw = a.scale * tcal - Rw @ (a.scale * p)  # world scaled by `scale`
            w2c = np.concatenate([Rw, tw[:, None]], 1).reshape(-1)
            vals = [fx / SRC_W, fx / SRC_H, cx / SRC_W, cy / SRC_H, 0, 0, *w2c]
            lines.append(f"{i} " + " ".join(f"{v:.9g}" for v in vals))
        (out / f"{cam}.txt").write_text("\n".join(lines) + "\n")
    meta = {"sid": a.sid, "instruction": row["driving_instruction"], "path": a.path, "scale": a.scale,
            "end_xy_m": xy[-1].round(2).tolist(), "end_yaw_deg": round(float(np.degrees(yaw[-1])), 2),
            "speed_t0_mps": round(float(np.hypot(*(xy[1] - xy[0])) * FPS), 2)}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
