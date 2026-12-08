"""Step 0: fit and test a local -> board conversion for PQ, using per-scene real footage as the bar.

Inputs : outputs/ref400/ratings.json (real past + held frame, all 400 scenes x 6 cams)
         outputs/sub1_rating/ratings.json (submission #1 clips)
Board  : our 7 category PQ numbers (fit) and LastFrameFrontHold's 7 numbers (held-out test; front only, others count 0)

Each model has ONE free number k. Clip score s = min(100, 100 * x / (k * ref)), scene = 0.5 front + 0.1 x 5 others.
  scale  : x, ref on the 0-100 "norm" scale  |  on the 1-5 q scale
  ref    : real past clip of the same scene and camera | held frame clip | category mean of real past (per camera)
  cap    : per clip | per scene (cap the weighted scene ratio instead)
Outputs: report on stdout; outputs/ref400/below_bar.csv (sub1 clips under their bar, best model);
         ESRGAN 10-scene test re-scored with the best model.
Usage: python board_model.py
"""
import collections
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
W = np.array([0.5, 0.1, 0.1, 0.1, 0.1, 0.1])
CATS = ["specifically selected", "heavy rain", "construction zone", "overtake or lane change", "intersection", "nighttime",
        "snow & wintry mix"]
OURS = dict(zip(CATS, [99.38, 88.10, 89.50, 90.67, 90.21, 98.53, 94.94]))            # lf016, 92.35
HOLD = dict(zip(CATS, [46.49, 46.78, 48.90, 48.81, 49.07, 49.63, 46.79]))            # LastFrameFrontHold-876-v1, 48.29

types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}


def grab(path, key):
    out = collections.defaultdict(dict)
    for p, v in json.loads(Path(path).read_text()).items():
        if key in p:
            p = Path(p)
            out[p.parts[-2]][p.stem] = v["q"]
    return out


ref = ROOT / "outputs/ref400/ratings.json"
REAL, HELD = grab(ref, "/ref400/real/"), grab(ref, "/ref400/hold/")
SUB = grab(ROOT / "outputs/sub1_rating/ratings.json", "/sub1_warp/videos/")
sids = sorted(s for s in SUB if len(SUB[s]) == 6 and len(REAL.get(s, {})) == 6 and len(HELD.get(s, {})) == 6)
print(f"{len(sids)} scenes with sub1 + real + hold ratings on all 6 cameras")
cat = np.array([types[s] for s in sids])
Q = {name: np.array([[d[s][c] for c in CAMS] for s in sids]) for name, d in (("sub", SUB), ("real", REAL), ("hold", HELD))}


def norm(q):
    return 100 * (q - 1) / 4


def cat_mean_ref(r):
    out = np.empty_like(r)
    for k in CATS:
        m = cat == k
        out[m] = r[m].mean(0)
    return out


def scene_scores(x, r, k, cap, front_only=False):
    w = np.array([1.0, 0, 0, 0, 0, 0]) * 0.5 if front_only else W
    if cap == "clip":
        return np.minimum(100, 100 * x / (k * r)) @ w
    return np.minimum(100 * (w.sum()), 100 * (x @ w) / (k * (r @ w)) * w.sum())


def by_cat(s):
    return {k: float(s[cat == k].mean()) for k in CATS}


def err(pred, board):
    e = np.array([pred[k] - board[k] for k in CATS])
    return float(np.abs(e).mean()), float(np.abs(e).max())


models = {}
for scale in ("norm", "q"):
    f = norm if scale == "norm" else (lambda q: q)
    for refname in ("real", "hold", "catmean_real"):
        for cap in ("clip", "scene"):
            x = f(Q["sub"])
            r = f(Q["real"]) if refname == "real" else f(Q["hold"]) if refname == "hold" else cat_mean_ref(f(Q["real"]))
            best = None
            for k in np.arange(0.80, 1.30001, 0.0025):
                e = err(by_cat(scene_scores(x, r, k, cap)), OURS)
                if best is None or e[0] < best[0][0]:
                    best = (e, k)
            (mae, mx), k = best
            # held-out: the front-only hold entry, same k (its other cameras count 0)
            xh = f(Q["hold"])
            ph = by_cat(scene_scores(xh, r, k, cap, front_only=True))
            mae_h, mx_h = err(ph, HOLD)
            models[(scale, refname, cap)] = dict(k=k, mae=mae, max=mx, mae_hold=mae_h, max_hold=mx_h,
                                                 pred=by_cat(scene_scores(x, r, k, cap)), pred_hold=ph)

print("\nmodel (scale / reference / cap)        k     fit on ours: mean / max    held-out hold entry: mean / max")
for key, m in sorted(models.items(), key=lambda kv: kv[1]["mae"] + kv[1]["mae_hold"]):
    print(f"  {'/'.join(key):34s} {m['k']:.4f}   {m['mae']:5.2f} / {m['max']:5.2f}            {m['mae_hold']:5.2f} / {m['max_hold']:5.2f}")

best_key = min(models, key=lambda kk: models[kk]["mae"] + models[kk]["mae_hold"])
B = models[best_key]
print(f"\nbest: {'/'.join(best_key)}, k = {B['k']:.4f}")
print(f"{'category':26s} {'board ours':>10s} {'pred':>6s} | {'board hold':>10s} {'pred':>6s}")
for k in CATS:
    print(f"  {k:24s} {OURS[k]:10.2f} {B['pred'][k]:6.2f} | {HOLD[k]:10.2f} {B['pred_hold'][k]:6.2f}")
n = {k: int((cat == k).sum()) for k in CATS}
tot = sum(B["pred"][k] * n[k] for k in CATS) / sum(n.values())
print(f"  {'overall':24s} {92.35:10.2f} {tot:6.2f}")
passed = B["mae"] <= 1.5 and B["max"] <= 3 and B["mae_hold"] <= 2
print("PASS MARK (mean <= 1.5, max <= 3 on ours; hold mean <= 2):", "MET" if passed else "NOT MET")

# reference statistics by category
print("\nreference ratings by category (norm, weighted over cameras): real past / held frame / sub1 / sub1 ÷ real")
for k in CATS:
    m = cat == k
    rr, hh, ss = (norm(Q[v][m]) @ W for v in ("real", "hold", "sub"))
    print(f"  {k:24s} n={m.sum():3d}  {rr.mean():5.1f} / {hh.mean():5.1f} / {ss.mean():5.1f} / {np.mean(norm(Q['sub'][m]) / norm(Q['real'][m])):.3f}")

# below-bar list for sub1 under the best model
scale, refname, cap = best_key
f = norm if scale == "norm" else (lambda q: q)
x = f(Q["sub"])
r = f(Q["real"]) if refname == "real" else f(Q["hold"]) if refname == "hold" else cat_mean_ref(f(Q["real"]))
ratio = x / (B["k"] * r)
rows = []
for i, s in enumerate(sids):
    for j, c in enumerate(CAMS):
        if ratio[i, j] < 1:
            rows.append((s, types[s], c, norm(Q["sub"][i, j]), norm(Q["real"][i, j]), ratio[i, j],
                         W[j] * (100 - 100 * ratio[i, j]) / len(sids)))
rows.sort(key=lambda t: -t[-1])
out = ROOT / "outputs/ref400/below_bar.csv"
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["scenario_id", "category", "camera", "sub1_norm", "real_norm", "ratio_to_bar", "board_points_lost"])
    for t in rows:
        w.writerow([t[0], t[1], t[2], f"{t[3]:.1f}", f"{t[4]:.1f}", f"{t[5]:.3f}", f"{t[6]:.4f}"])
lost = collections.defaultdict(float)
for t in rows:
    lost[t[2]] += t[-1]
print(f"\n{len(rows)} of {x.size} sub1 clips under their bar -> {out}")
print("predicted points lost by camera: " + "  ".join(f"{c} {lost[c]:.2f}" for c in CAMS))
lostcat = collections.defaultdict(float)
for t in rows:
    lostcat[t[1]] += t[-1]
print("by category: " + "  ".join(f"{k[:12]} {lostcat[k]:.2f}" for k in CATS))

# ESRGAN 10-scene test re-scored
er = ROOT / "outputs/esrgan_test/ratings.json"
if er.exists():
    E = collections.defaultdict(lambda: collections.defaultdict(dict))
    for p, v in json.loads(er.read_text()).items():
        p = Path(p)
        E[p.parts[-3]][p.parts[-2]][p.stem] = v["q"]
    print("\nReal-ESRGAN test (10 scenes) under the best model: predicted scene PQ, mean")
    for var in ("base", "x4p", "x4p_half", "gv3"):
        ss = [s for s in E[var] if s in REAL]
        xv = f(np.array([[E[var][s][c] for c in CAMS] for s in ss]))
        rv = f(np.array([[(REAL if refname != "hold" else HELD)[s][c] for c in CAMS] for s in ss]))
        if refname == "catmean_real":
            rv = np.array([r[sids.index(s)] for s in ss])
        sc = scene_scores(xv, rv, B["k"], cap)
        print(f"  {var:9s} {sc.mean():6.2f}   clips at/above bar {int((xv >= B['k'] * rv).sum())}/{xv.size}")
