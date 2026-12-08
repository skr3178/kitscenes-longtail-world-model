"""Per-scene list for choosing between front-camera seeds (emc_v2 method, CPU only).

For each front clip: read the yaw per step from the clip, combine it with the rear-camera yaw and the side-camera
speed already stored for the warp cameras (an emc_v2 score file of the all-warp entry), and report how many of the
4 EMC classes the scene would match, plus how far front and rear disagree.

Usage: emc_v2_frontlist.py --base outputs/emc_v2/allwarp400.json --traj outputs/sub1_warp/trajectories.jsonl \
           --fronts outputs/front400/cam/seed0:seed0 [DIR:tag ...] --out outputs/emc_v2/front_list.csv [--jobs 10]
  DIR holds <sid>/front.mp4.
"""
import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emc_v2 as E

SEG = ((0, 14), (14, 24))


def arr(x):
    return np.array([np.nan if v is None else v for v in x], float)


def one(job):
    sid, tag, clip_path, planned, base, H = job
    cv2.setNumThreads(1)
    try:
        cam = E.get_cams(H)["front"]
        clip = E.Clip(E.read_gray(clip_path), E.YAW_LEVELS)
        n = 24
        yf, sf = np.full(n, np.nan), np.zeros(n)
        for k in range(n):
            val, sc, _c, _f = E.search(cam, cam.far_uv, cam.far_P, clip, k, E.YAW_LEVELS, E.YAW_RANGE, 0.0, "yaw")
            sf[k] = sc
            if sc >= 0.15:
                yf[k] = val
        yr, sr, d_s = arr(base["yaw_rear"]), arr(base["yaw_score_rear"]), arr(base["dist_used"])
        wts = np.stack([np.maximum(sf - 0.4, 0.01) ** 2 * ~np.isnan(yf), np.maximum(sr - 0.4, 0.01) ** 2 * ~np.isnan(yr)])
        vals = np.stack([np.nan_to_num(yf), np.nan_to_num(yr)])
        ym = np.where(wts.sum(0) > 0, (wts * vals).sum(0) / np.maximum(wts.sum(0), 1e-12), np.nan)
        y_s = E.smooth(ym, med=3, avg=3)
        head = np.concatenate([[0.0], np.cumsum(y_s)])
        mid = 0.5 * (head[:-1] + head[1:])
        xy = np.vstack([[0.0, 0.0], np.cumsum(np.stack([np.cos(mid), np.sin(mid)], 1) * d_s[:, None], axis=0)])
        agree, fr, rr = [], [], []
        for a, b in SEG:
            f, r = np.nansum(yf[a:b]), np.nansum(yr[a:b])
            fr.append(np.degrees(f)); rr.append(np.degrees(r))
            agree.append(bool(abs(f - r) <= np.radians(2.0) + 0.25 * max(abs(f), abs(r))))
        m, det = E.match(planned, xy, agree)
        steps = np.linalg.norm(np.diff(planned, axis=0), axis=1)
        hd = np.unwrap(np.arctan2(np.diff(planned[:, 1]), np.diff(planned[:, 0])))
        py = np.where(steps[1:] > 0.05, np.diff(hd), 0.0)
        pl = [float(np.degrees(py[a:max(b - 1, a)].sum())) for a, b in SEG]
        return dict(scenario_id=sid, seed=tag, matches=m, steer_hits=sum(s["steer_ok"] for s in det),
                    acc_hits=sum(s["acc_ok"] for s in det), agree_0_3s=int(agree[0]), agree_3_5s=int(agree[1]),
                    front_deg_0_3s=round(fr[0], 2), rear_deg_0_3s=round(rr[0], 2), plan_deg_0_3s=round(pl[0], 2),
                    front_deg_3_5s=round(fr[1], 2), rear_deg_3_5s=round(rr[1], 2), plan_deg_3_5s=round(pl[1], 2),
                    front_rear_gap_deg=round(abs(fr[0] - rr[0]) + abs(fr[1] - rr[1]), 2), front_score=round(float(sf.mean()), 3))
    except Exception as e:
        return dict(scenario_id=sid, seed=tag, matches=-1, error=repr(e))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--traj", required=True)
    ap.add_argument("--fronts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=10)
    a = ap.parse_args()
    base = json.load(open(a.base))
    traj = E.load_traj(a.traj)
    jobs = []
    for spec in a.fronts:
        d, tag = spec.rsplit(":", 1) if ":" in spec else (spec, Path(spec).name)
        for p in sorted(Path(d).glob("*/front.mp4")):
            sid = p.parent.name
            b = base["scenes"].get(sid, {})
            if sid in traj and "diag" in b:
                jobs.append((sid, tag, str(p), traj[sid], b["diag"], base["H"]))
    rows = []
    with Pool(a.jobs) as pool:
        for r in pool.imap(one, jobs):
            rows.append(r)
    rows.sort(key=lambda r: (r["scenario_id"], r["seed"]))
    keys = ["scenario_id", "seed", "matches", "steer_hits", "acc_hits", "agree_0_3s", "agree_3_5s", "front_deg_0_3s", "rear_deg_0_3s",
            "plan_deg_0_3s", "front_deg_3_5s", "rear_deg_3_5s", "plan_deg_3_5s", "front_rear_gap_deg", "front_score", "error"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["matches"] >= 0]
    print(f"{len(ok)} clips -> {a.out}; mean matches {np.mean([r['matches'] for r in ok]):.2f}/4, "
          f"steering hits {np.mean([r['steer_hits'] for r in ok]) / 2:.2f}, both segments agree {np.mean([r['agree_0_3s'] and r['agree_3_5s'] for r in ok]):.2f}")
