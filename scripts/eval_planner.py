"""Score path planners with the official MMS (and L2 to the expert) on scenes that carry reference paths.

The MMS code is taken verbatim from the challenge page (challenge/space/src/about.py, MMS_IMPLEMENTATION_TEXT).
References: ref0 = expert_like (10), ref1 = wrong_speed (7), ref2 = whichever of neglect_instruction (4),
off_road (1), crash (0) is present (missing ones are stored as [[-100, -100]]).

Usage: python eval_planner.py parquet [parquet ...] [--planners cv ours expert] [--csv out.csv]
"""
import argparse
import collections
import re
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

_src = (HERE.parent / "challenge/space/src/about.py").read_text()
_code = re.search(r'MMS_IMPLEMENTATION_TEXT = """.*?```python\n(.*?)```', _src, re.S).group(1)
_ns = {}
exec(_code, _ns)
mms_score = _ns["mms_score"]

THIRD = (("neglect_instruction", 4), ("off_road", 1), ("crash", 0))
DT = 0.2


def _ref(v):
    if v is None:
        return None
    a = np.asarray(v, dtype=float)[:, :2]
    return None if a.shape[0] < 2 or np.all(a <= -99) else a


def refs(traj):
    r0, r1 = _ref(traj["expert_like"]), _ref(traj["wrong_speed"])
    r2, p2 = None, 3.5
    for k, p in THIRD:
        a = _ref(traj.get(k))
        if a is not None:
            r2, p2 = a, p
            break
    return r0, r1, r2, p2


def score(pred, past, traj):
    r0, r1, r2, p2 = refs(traj)
    return float(mms_score(np.asarray(pred, float), np.asarray(past, float), r0, r1, r2, p2))


# ---------------------------------------------------------------- planners
def plan_cv(past, instruction):
    """Constant velocity along the last displacement (the 'kinematic baseline')."""
    past = np.asarray(past, float)
    v = (past[-1] - past[-2]) / DT
    return past[-1] + v[None] * DT * np.arange(1, 26)[:, None]


def planners():
    from planner import plan
    return {"cv": plan_cv, "ours": plan, "ours_firm": lambda past, instr: plan(past, instr, firm=True)}


def load(files):
    cols = ["scenario_id", "driving_instruction", "scenario_type", "trajectory"]
    out = []
    for f in files:
        out += pq.read_table(f, columns=cols).to_pylist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parquet", nargs="+")
    ap.add_argument("--planners", nargs="+", default=["cv", "ours", "ours_firm", "expert"])
    ap.add_argument("--csv", default="")
    args = ap.parse_args()
    rows = load(args.parquet)
    n_all = len(rows)   # scenes whose expert path is not the full 25 points cannot be scored (1 train scene): drop them
    rows = [r for r in rows if len(r["trajectory"]["expert_like"]) == 25]
    if len(rows) < n_all:
        print(f"dropped {n_all - len(rows)} scene(s) with a short expert path")
    table = planners()
    res = collections.defaultdict(dict)
    for r in rows:
        past = np.asarray(r["trajectory"]["past"], float)[:, :2]
        r0 = _ref(r["trajectory"]["expert_like"])
        for name in args.planners:
            pred = r0 if name == "expert" else table[name](past, r["driving_instruction"])
            res[name][r["scenario_id"]] = (score(pred, past, r["trajectory"]),
                                           float(np.linalg.norm(np.asarray(pred) - r0, axis=1).mean()))
    print(f"{len(rows)} scenes")
    for name in args.planners:
        m = np.array([v[0] for v in res[name].values()])
        l2 = np.array([v[1] for v in res[name].values()])
        print(f"{name:8s} MMS {m.mean():.3f}  L2 mean {l2.mean():.2f} median {np.median(l2):.2f}")
    for key in ("scenario_type", "driving_instruction"):
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r[key]].append(r["scenario_id"])
        print(f"\nby {key}:")
        for g, ids in sorted(groups.items(), key=lambda kv: -len(kv[1])):
            line = "  ".join(f"{n} {np.mean([res[n][i][0] for i in ids]):.2f}" for n in args.planners)
            print(f"  {g[:28]:28s} n={len(ids):3d}  {line}")
    if args.csv:
        with open(args.csv, "w") as f:
            f.write("scenario_id,type,instruction," + ",".join(f"{n}_mms,{n}_l2" for n in args.planners) + "\n")
            for r in rows:
                s = r["scenario_id"]
                f.write(f"{s},{r['scenario_type']},{r['driving_instruction']}," +
                        ",".join(f"{res[n][s][0]:.3f},{res[n][s][1]:.3f}" for n in args.planners) + "\n")


if __name__ == "__main__":
    main()
