#!/usr/bin/env python3
"""E1-full: an organiser-style EMC evaluator calibrated on REAL footage only (4 Dec).

Recovered ego path per clip set: speed per frame pair = scale * combine_c(k_c * median|u|_c) over the 4 side cams
(k_c from the real past clips, as in emc_v2_realcal.py); yaw per frame pair = k_f * u_front (and k_r * u_rear when the
rear was measured; mean of the two), k_f / k_r fitted on the real front / rear past clips against the true heading
change. Path built like emc_v2.py (mid-heading integration). Official class functions (site about.py) per segment on plan
and recovered path, speed check (min+0.5)/(max+0.5) >= 0.5 gates both classes. EMC = mean matches / 4, divided by the same
pipeline on the real past clips (true past path vs path recovered from the real clips), clamped at 1.
Strict view: the steering class also needs front/rear agreement (2 deg + 25 %, as emc_v2.py).

Usage: emc_v3_full.py [--detail TAG]   (prints the table; --detail writes per-scene results for TAG to outputs/emc_v3/)
"""
import csv, json, os, pickle, re, sys
from collections import defaultdict
import numpy as np

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/"
SP = "/tmp/claude-1000/-home-skr-Downloads-tiny-gpu/7fffcb37-e690-4d0e-a11d-1862b13b9daa/scratchpad/"
os.chdir(ROOT)
SIDE = ("front_left", "front_right", "rear_left", "rear_right")
_src = open("challenge/space/src/e2e/about.py").read()
_ns = {"np": np}
for _n in ("classify_overall_acceleration", "classify_steering_by_lateral_offset"):
    exec(re.search(rf"^def {_n}\(.*?(?=^def |\Z)", _src, re.S | re.M).group(0), _ns)
C_ACC, C_STEER = _ns["classify_overall_acceleration"], _ns["classify_steering_by_lateral_offset"]

J = lambda p: json.load(open(p))
T = {r["scenario_id"]: np.asarray(r["past"], float)[:, :2] for r in pickle.load(open("outputs/mms/test400.pkl", "rb"))}
PLAN = {}
for line in open("outputs/sub4h3/trajectories.jsonl"):
    r = json.loads(line); PLAN[r["scenario_id"]] = np.asarray(r["future_trajectory"], float)
REAL = dict(side=J("outputs/emc_v2/flowstat/realpast.json"), fy=J(SP + "ry_real_fr.json"), ry=J(SP + "ry_real_rr.json"))
FY17, FY18 = J(SP + "fy_17.json"), J(SP + "fy_new.json")
RY = {t: J(SP + f"ryaw_{t}.json") for t in ("h3", "18", "17") if os.path.exists(SP + f"ryaw_{t}.json")}
PK = {  # tag: (side flow, front yaw, rear yaw or None, choice csv or None, board)
    "lf016": ("lf016", FY17, RY.get("17"), None, 1.00),
    "lf017": ("lf017", FY17, RY.get("17"), None, 0.98),
    "lf018": ("lf018", FY18, RY.get("18"), "outputs/sub3/choice.csv", 0.31),
    "sub4h1": ("sub4h1", FY18, None, "outputs/sub4h1/choice.csv", None),
    "sub4h2": ("sub4h2", FY18, None, "outputs/sub4h2/choice.csv", None),
    "sub4h3": ("sub4h3", FY18, RY.get("h3"), "outputs/sub4h3/choice.csv", None),
}
for extra in sys.argv[1:]:
    if extra.startswith("--pkg="):  # --pkg=tag:flowjson:choicecsv
        t, f, c = extra[6:].split(":"); PK[t] = (f, FY18, None, c, None)


def smooth(x, on):
    if not on:
        return np.asarray(x, float)
    x = np.asarray(x, float); n = len(x)
    m = np.array([np.median(x[max(0, i - 1):i + 2]) for i in range(n)])
    return np.array([m[max(0, i - 1):i + 2].mean() for i in range(n)])


def build(v, dpsi):
    head = np.concatenate([[0.0], np.cumsum(dpsi)])
    mid = 0.5 * (head[:-1] + head[1:])
    return np.vstack([[0.0, 0.0], np.cumsum(np.stack([np.cos(mid), np.sin(mid)], 1) * (v * 0.2)[:, None], axis=0)])


def classes(xy, segs):
    out = []
    for a, b in segs:
        s = xy[a:b]
        sp = np.linalg.norm(np.diff(s, axis=0), axis=1).mean() / 0.2
        st = C_STEER(s[:, 0], s[:, 1]) if np.linalg.norm(s[1] - s[0]) > 1e-6 else "steer straight"
        out.append((st, C_ACC(s[:, 0], s[:, 1]), float(sp)))
    return out


def match(pl, rc, segs, agree=(True, True)):
    n = ns = 0; det = []
    for (ps, pa, pv), (rs, ra, rv), ag in zip(classes(pl, segs), classes(rc, segs), agree):
        r = (min(pv, rv) + 0.5) / (max(pv, rv) + 0.5); ok = r >= 0.5
        n += ok * ((ps == rs) + (pa == ra)); ns += ok * ((ps == rs and ag) + (pa == ra))
        det.append(dict(ratio=round(r, 3), pv=round(pv, 2), rv=round(rv, 2), steer=(ps, rs), acc=(pa, ra), agree=ag))
    return n, ns, det


def agreement(fy, ry, segs_pairs):
    if ry is None:
        return (True, True)
    out = []
    for a, b in segs_pairs:
        f, r = np.sum(fy[a:b]), np.sum(ry[a:b])
        out.append(bool(abs(f - r) <= np.radians(2.0) + 0.25 * max(abs(f), abs(r))))
    return tuple(out)


# ---- calibration on real past clips ----
kc = {}
for c in SIDE:
    rat = []
    for s, p in T.items():
        v = np.linalg.norm(np.diff(p, axis=0), axis=1) / 0.2
        f = np.array([q[0] for q in REAL["side"][s][c]]); m = (v > 3) & (f > 0.2); rat += list(v[m] / f[m])
    kc[c] = float(np.median(rat))


def true_dpsi(p):
    d = np.diff(p, axis=0); h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    v = np.linalg.norm(d, axis=1) / 0.2
    g = np.gradient(h)  # per pair, centred
    return g, v


def kfit(key):
    num = den = 0.0
    for s, p in T.items():
        g, v = true_dpsi(p); u = np.asarray(REAL[key][s], float)
        m = v > 2
        num += float(np.sum(g[m] * u[m])); den += float(np.sum(u[m] ** 2))
    return num / den


KF, KR = kfit("fy"), kfit("ry")
# yaw fit quality on real (per 2 s segment heading change)
err = []
for s, p in T.items():
    g, v = true_dpsi(p)
    for a, b in ((0, 10), (10, 20)):
        err.append((np.sum(g[a:b]), KF * np.sum(REAL["fy"][s][a:b]), KR * np.sum(REAL["ry"][s][a:b])))
err = np.degrees(np.array(err))
print(f"k_c {', '.join(f'{c} {kc[c]:.2f}' for c in SIDE)} | k_front {KF:.5f} rad/px, k_rear {KR:.5f} rad/px")
print(f"real 2 s heading change: |front-true| median {np.median(abs(err[:,1]-err[:,0])):.2f} deg, p90 {np.percentile(abs(err[:,1]-err[:,0]),90):.2f};"
      f" |rear-true| median {np.median(abs(err[:,2]-err[:,0])):.2f}, p90 {np.percentile(abs(err[:,2]-err[:,0]),90):.2f};"
      f" corr front {np.corrcoef(err[:,0],err[:,1])[0,1]:.2f} rear {np.corrcoef(err[:,0],err[:,2])[0,1]:.2f}")

COMB = {"median": np.median, "mean": np.mean}
RSEG, RPAIR = ((0, 11), (10, 21)), ((0, 10), (10, 20))
SEG, PAIR = ((0, 15), (14, 25)), ((0, 14), (14, 24))


def recover(side, fy, ry, s, comb, sc, sm, n):
    v = np.array([sc * COMB[comb]([kc[c] * side[s][c][i][0] for c in SIDE]) for i in range(n)])
    yf = KF * np.asarray(fy[s][:n], float)
    if ry is not None and s in ry:
        yr = KR * np.asarray(ry[s][:n], float); y = 0.5 * (yf + yr)
    else:
        yr = None; y = yf
    return build(smooth(v, sm), smooth(y, sm)), yf, yr


def real_rate(comb, sc, sm):
    tot = tots = 0
    for s, p in T.items():
        rc, yf, yr = recover(REAL["side"], REAL["fy"], REAL["ry"], s, comb, sc, sm, 20)
        n, ns, _ = match(p, rc, RSEG, agreement(yf, yr, RPAIR))
        tot += n; tots += ns
    return tot / (4 * len(T)), tots / (4 * len(T))


def tiers(choice):
    if choice is None:
        return None
    rows = {(r["sid"], r["cam"]): r for r in csv.DictReader(open(choice))}
    return {s: sum(rows[(s, c)]["tier"] == "moving" for c in SIDE) for s in {k[0] for k in rows}}


def pkg_rate(tag, comb, sc, sm, keep=False):
    fl, fy, ry, ch, _ = PK[tag]
    side = J(f"outputs/emc_v2/flowstat/{fl}.json")
    tr = tiers(ch); per = {}
    for s in PLAN:
        if s not in side or s not in fy:
            continue
        rc, yf, yr = recover(side, fy, ry, s, comb, sc, sm, 24)
        n, ns, det = match(PLAN[s], rc, SEG, agreement(yf, yr, PAIR))
        per[s] = dict(n=n, ns=ns, tier=None if tr is None else tr.get(s), det=det if keep else None)
    return per


if __name__ == "__main__":
    detail = sys.argv[sys.argv.index("--detail") + 1] if "--detail" in sys.argv else None
    sides = {t: J(f"outputs/emc_v2/flowstat/{PK[t][0]}.json") for t in PK}
    for sm in (False, True):
        for comb in COMB:
            for sc in (0.6, 0.8, 1.0, 1.2):
                pr, prs = real_rate(comb, sc, sm)
                line = []
                for t in PK:
                    per = pkg_rate(t, comb, sc, sm)
                    raw = np.mean([x["n"] for x in per.values()]) / 4
                    e = min(1, raw / pr)
                    tt = ""
                    if per and next(iter(per.values()))["tier"] is not None:
                        g = defaultdict(list)
                        for x in per.values():
                            g[x["tier"]].append(x["n"] / 4)
                        tt = "[" + " ".join(f"{k}:{min(1, np.mean(g[k]) / pr):.2f}" for k in (4, 3, 2, 1, 0) if g[k]) + "]"
                    line.append(f"{t} {e:.2f}{tt}")
                print(f"smooth={int(sm)} {comb:6s} s={sc:.1f} real {pr:.3f} | " + "  ".join(line), flush=True)
    if detail:
        os.makedirs("outputs/emc_v3", exist_ok=True)
        cfg = [(c, s, sm) for sm in (False, True) for c in COMB for s in (0.6, 0.8, 1.0, 1.2)]
        out = {}
        for c, s, sm in cfg:
            pr, _ = real_rate(c, s, sm)
            per = pkg_rate(detail, c, s, sm, keep=True)
            out[f"{c}_{s}_{int(sm)}"] = dict(real=pr, per=per)
        json.dump(out, open(f"outputs/emc_v3/{detail}_detail.json", "w"))
        print("wrote", f"outputs/emc_v3/{detail}_detail.json")
