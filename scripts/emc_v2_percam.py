"""Bracket for the unknown way the board combines the four side cameras into one speed.

Speed per step is read from EACH side camera on its own (emc_v2 method, planned yaw), then combined per step by
median and by mean. Classes and the speed rule follow emc_v2.match. emc_v2.py itself sums the cameras' match curves
(one perfectly still camera then wins), so the three numbers bracket a still-camera mix:
  sum (emc_v2 score)  = pessimistic,  mean = middle,  median = optimistic.

Usage: emc_v2_percam.py --traj T.jsonl --ids-file IDS --H 2.4 [--jobs 10] NAME=DIR [NAME=DIR ...]
  DIR holds <sid>/<cam>.mp4 for the side cameras (links are followed; each real file is read once and cached in
  outputs/emc_v2/percam_cache/).
"""
import argparse, hashlib, json, os, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emc_v2 as E
from emc_v2_camspeed import cam_speed

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/emc_v2/percam_cache"
SIDE = ("front_left", "front_right", "rear_left", "rear_right")
TRAJ, H = None, 2.4


def _one(job):
    import cv2
    cv2.setNumThreads(1)                # one thread per worker: the box is shared with the renders and the rater
    real, sid, cam = job
    key = hashlib.sha1(f"{real}|{os.path.getmtime(real)}|{H}".encode()).hexdigest()[:20]
    f = CACHE / f"{key}.json"
    if f.exists():
        return real, json.loads(f.read_text())
    v, ev = cam_speed(Path(real), cam, TRAJ[sid], H)
    out = dict(step=(v * 0.2).tolist(), evidence=float(ev.mean()))
    f.write_text(json.dumps(out))
    return real, out


def main():
    global TRAJ, H
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--traj", required=True)
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--H", type=float, default=2.4)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    TRAJ, H = E.load_traj(a.traj), a.H
    ids = open(a.ids_file).read().split()
    CACHE.mkdir(parents=True, exist_ok=True)
    runs = [(r.split("=", 1)[0], Path(r.split("=", 1)[1])) for r in a.runs]
    jobs = {}
    for _, d in runs:
        for s in ids:
            for c in SIDE:
                jobs[os.path.realpath(d / s / f"{c}.mp4")] = (s, c)
    with Pool(a.jobs) as pool:
        res = dict(pool.imap_unordered(_one, [(real, s, c) for real, (s, c) in jobs.items()], chunksize=2))
    print(f"{len(ids)} scenes, {len(jobs)} distinct side clips")
    print(f"{'run':10s} {'median rule':>12s} {'mean rule':>10s}   speed read/planned (median over scenes): median rule, mean rule")
    for name, d in runs:
        tot = {"median": 0, "mean": 0}
        rat = {"median": [], "mean": []}
        for s in ids:
            steps = np.array([res[os.path.realpath(d / s / f"{c}.mp4")]["step"] for c in SIDE])       # 4 x 24
            plan = TRAJ[s]
            hd = np.unwrap(np.arctan2(np.diff(plan[:, 1]), np.diff(plan[:, 0])))
            moving = np.linalg.norm(np.diff(plan, axis=0), axis=1).min() > 0.05
            head = hd if moving else np.zeros(24)                                                     # heading of each step
            pl_speed = np.linalg.norm(np.diff(plan, axis=0), axis=1).mean() / 0.2
            for rule, comb in (("median", np.median(steps, 0)), ("mean", steps.mean(0))):
                # same layout as emc_v2.recover: 25 points from the origin, 24 steps
                xy = np.vstack([[0.0, 0.0], np.cumsum(np.stack([np.cos(head), np.sin(head)], 1) * comb[:, None], 0)])
                n, _ = E.match(plan, xy)
                tot[rule] += n
                if pl_speed > 0.5:
                    rat[rule].append(comb.mean() / 0.2 / pl_speed)
        print(f"{name:10s} {tot['median'] / (4 * len(ids)):12.3f} {tot['mean'] / (4 * len(ids)):10.3f}   "
              f"{np.median(rat['median']):.2f}, {np.median(rat['mean']):.2f}")


if __name__ == "__main__":
    main()
