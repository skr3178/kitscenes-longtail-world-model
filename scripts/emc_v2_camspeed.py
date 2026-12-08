"""Speed read from ONE side-camera clip (emc_v2 method), next to the planned speed. For checking generated side clips.

Usage: emc_v2_camspeed.py --traj trajectories.jsonl --H 1.9 CLIP.mp4 [CLIP2.mp4 ...]
  each clip path must end in <sid>/<camera>.mp4; camera is one of front_left, front_right, rear_left, rear_right.
  --H: ground height below the ego origin that the clip was made with (real footage / Wan: 1.9, our sub1 warp: 2.4).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emc_v2 as E


def cam_speed(path, cam_name, planned, H):
    cam = E.get_cams(H)[cam_name]
    clip = E.Clip(E.read_gray(path), E.DIST_LEVELS[:2])
    clip.cache = {}
    hd = np.unwrap(np.arctan2(np.diff(planned[:, 1]), np.diff(planned[:, 0])))
    yaw = np.concatenate([[hd[1] - hd[0]], np.diff(hd)]) if np.linalg.norm(np.diff(planned, axis=0), axis=1).min() > 0.05 else np.zeros(24)
    n = 24
    S = np.zeros((n, len(E.D_GRID)))
    gate = np.ones(n)
    for k in range(n):
        gate[k] = 1.0 if E.fixed_share(cam, clip, k) >= 0.70 else 0.25
        S[k] = E.side_scores(cam, clip, 0, k, E.D_GRID, float(yaw[k]), E.D_LOW, gate[k])
    path_idx = E.viterbi(S)
    d = E.D_GRID[path_idx].copy()
    for k in range(n):
        cands = d[k] + np.arange(-0.12, 0.1201, 0.02)
        tot = E.side_scores(cam, clip, 1, k, cands, float(yaw[k]), None, gate[k])
        if tot.max() > 0.05:
            d[k] = E.refine_peak(cands, tot)[0]
    return np.maximum(E.smooth(d, med=3, avg=3), 0.0) / 0.2, S[np.arange(n), path_idx]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--traj", required=True)
    ap.add_argument("--H", type=float, default=1.9)
    a = ap.parse_args()
    traj = E.load_traj(a.traj)
    print("clip | planned m/s (0-3 s, 3-5 s) | read from the clip (0-3 s, 3-5 s) | ratio | evidence")
    for c in a.clips:
        p = Path(c)
        sid, cam = p.parent.name, p.stem
        pl = np.linalg.norm(np.diff(traj[sid], axis=0), axis=1) / 0.2
        v, ev = cam_speed(p, cam, traj[sid], a.H)
        r = (v.mean() + 1e-6) / (pl.mean() + 1e-6)
        print(f"{c} | {pl[:14].mean():5.1f} {pl[14:].mean():5.1f} | {v[:14].mean():5.1f} {v[14:].mean():5.1f} | {r:4.2f} | {ev.mean():.2f}", flush=True)
