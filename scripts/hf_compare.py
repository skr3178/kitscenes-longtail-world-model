"""Front choice after the HF runs (3 Dec). Clip score = min(100, 100 q / (1.0275 q_held)), all clips gv3 + CRF 18.
Candidates per scene: local 5B seed 0, HF 5B seed 0 (missing ones), HF 5B seed 1, A14B seed 0 (test scenes).
Writes outputs/front_best/RESULTS.md and outputs/front_best/best.csv (sid, source, score, path).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = 1.0275
Q = {}
for f in ("outputs/ref400/ratings.json", "outputs/front400/gv3_ratings.json", "outputs/hfrun_fronts1/ratings.json",
          "outputs/hfrun_a14b_test/ratings.json"):
    p = ROOT / f
    if p.exists():
        Q.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads(p.read_text()).items()})
SRC = {"5b_s0_local": "outputs/front400/gv3/gv3/{s}/front.mp4",
       "5b_s0_hf": "outputs/hfrun_fronts1/gv3_seed0/gv3/{s}/front.mp4",
       "5b_s1_hf": "outputs/hfrun_fronts1/gv3_seed1/gv3/{s}/front.mp4",
       "a14b_s0": "outputs/hfrun_a14b_test/gv3_seed0/gv3/{s}/front.mp4"}
sids = (ROOT / "outputs/front400_order.txt").read_text().split()
sc = {}
for s in sids:
    hold = Q.get(f"outputs/ref400/hold/{s}/front.mp4")
    for n, pat in SRC.items():
        k = pat.format(s=s)
        if hold and k in Q:
            sc.setdefault(s, {})[n] = min(100.0, 100 * Q[k] / (K * hold))
out = ["# Front choice after HF runs", ""]
# A14B test
test = [l.split(":")[0] for l in (ROOT / "outputs/hfrun_a14b_test/clips.txt").read_text().split()]
rows = [(s, sc.get(s, {})) for s in test]
cols = ["5b_s0_local", "5b_s1_hf", "a14b_s0"]
out += ["## A14B test (16 hardest scenes, seed 0, 30 steps)", "", "| scene | 5B s0 | 5B s1 | best 5B | A14B s0 | best all |",
        "|---|---:|---:|---:|---:|---:|"]
agg = {c: [] for c in ("5b_s0_local", "5b_s1_hf", "b5", "a14b_s0", "ball")}
for s, d in rows:
    b5 = max([d[c] for c in ("5b_s0_local", "5b_s1_hf") if c in d], default=None)
    ball = max([v for v in d.values()], default=None)
    vals = [d.get("5b_s0_local"), d.get("5b_s1_hf"), b5, d.get("a14b_s0"), ball]
    out.append(f"| {s} | " + " | ".join("—" if v is None else f"{v:.1f}" for v in vals) + " |")
    if all(v is not None for v in vals):
        for c, v in zip(agg, vals):
            agg[c].append(v)
n = len(agg["ball"])
if n:
    out.append(f"| **mean of {n} complete** | " + " | ".join(f"{sum(v)/n:.2f} ({sum(x >= 100 for x in v)})" for v in agg.values()) + " |")
# all scenes
best = {s: max(d.items(), key=lambda t: t[1]) for s, d in sc.items()}
v = [b[1] for b in best.values()]
if v:
    out += ["", "## Best available front per scene", "",
            f"{len(v)}/400 scenes have a rated front; mean {sum(v)/len(v):.2f}; at bar {sum(x >= 100 for x in v)}; "
            f"below 99: {sum(x < 99 for x in v)}; front loss to scene PQ (0.5 x deficit / 400): {0.5*sum(100-x for x in v)/400:.3f}",
            "", "Wins by source: " + ", ".join(f"{n} {sum(b[0] == n for b in best.values())}" for n in SRC)]
d = ROOT / "outputs/front_best"
d.mkdir(exist_ok=True)
(d / "best.csv").write_text("sid,source,score,path\n" + "".join(
    f"{s},{n},{x:.2f},{SRC[n].format(s=s)}\n" for s, (n, x) in sorted(best.items(), key=lambda t: t[1][1])))
txt = "\n".join(out) + "\n"
(d / "RESULTS.md").write_text(txt)
print(txt)
