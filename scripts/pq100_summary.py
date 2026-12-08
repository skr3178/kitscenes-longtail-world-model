"""PQ-100 tests (3 Dec): (1) gv3 seed-0 fronts over all scenes, (2) side 'variant bank' best-of-N on the 21 step2_min scenes.
Clip score = min(100, 100 q / (1.0275 q_held)). Writes outputs/sidebank/RESULTS.md and outputs/front400/below_bar_fronts.csv.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = 1.0275
SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]


def load(*fs):
    q = {}
    for f in fs:
        p = ROOT / f
        if p.exists():
            q.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads(p.read_text()).items()})
    return q


Q = load("outputs/ref400/ratings.json", "outputs/single/ratings.json", "outputs/sidebank/ratings.json",
         "outputs/front400/gv3_ratings.json")
sc = lambda s, c, q: min(100.0, 100 * q / (K * Q[f"outputs/ref400/hold/{s}/{c}.mp4"]))
out = ["# PQ-100 tests, 3 Dec", ""]

# fronts
fr = {}
for p in sorted((ROOT / "outputs/front400/gv3/gv3").glob("*/front.mp4")):
    k = str(p.relative_to(ROOT))
    if k in Q:
        fr[p.parent.name] = sc(p.parent.name, "front", Q[k])
if fr:
    v = sorted(fr.values())
    out += ["## Fronts: seed 0 + gv3", "", f"{len(v)} scenes; mean {sum(v)/len(v):.2f}; at bar {sum(x >= 100 for x in v)}; "
            f"below 99: {sum(x < 99 for x in v)}; below 95: {sum(x < 95 for x in v)}; min {v[0]:.1f}", "",
            f"Scene-PQ loss from fronts (0.5 weight, mean over 400 if rest = 100): {0.5*sum(100-x for x in v)/400:.3f}", ""]
    (ROOT / "outputs/front400/below_bar_fronts.csv").write_text(
        "sid,score\n" + "".join(f"{s},{x:.2f}\n" for s, x in sorted(fr.items(), key=lambda t: t[1]) if x < 100))

# side bank
ids = (ROOT / "outputs/step2_min/ids.txt").read_text().split()
VAR = {"base gv3 (crf18)": "outputs/single/crf18_medium", "crf15+sh24": "outputs/single/crf15_slow_sh24"}
VAR.update({d.name: f"outputs/sidebank/{d.name}" for d in sorted((ROOT / "outputs/sidebank").iterdir()) if d.is_dir()})
cols = {}
for n, d in VAR.items():
    c = {(s, cam): sc(s, cam, Q[f"{d}/{s}/{cam}.mp4"]) for s in ids for cam in SIDE if f"{d}/{s}/{cam}.mp4" in Q}
    if c:
        cols[n] = c
if cols:
    out += ["## Sides: 21 step2_min scenes x 5 cameras", "", "| variant | clips | mean | at bar | below 99 |", "|---|---:|---:|---:|---:|"]
    for n, c in cols.items():
        v = list(c.values())
        out.append(f"| {n} | {len(v)} | {sum(v)/len(v):.2f} | {sum(x >= 100 for x in v)} | {sum(x < 99 for x in v)} |")
    full = [n for n, c in cols.items() if len(c) == len(ids) * 5]
    for name, use in (("best-of all (CRF 18 only)", [n for n in full if n != "crf15+sh24"]), ("best-of all", full)):
        if len(use) > 1:
            best = [max(cols[n][k] for n in use) for k in cols[use[0]]]
            out.append(f"| **{name}** ({len(use)}) | {len(best)} | {sum(best)/len(best):.2f} | {sum(x >= 100 for x in best)} | "
                       f"{sum(x < 99 for x in best)} |")
    if len(full) > 1:
        wins = {n: 0 for n in full}
        for k in cols[full[0]]:
            wins[max(full, key=lambda n: cols[n][k])] += 1
        out += ["", "Wins per variant: " + ", ".join(f"{n} {w}" for n, w in wins.items())]
txt = "\n".join(out) + "\n"
(ROOT / "outputs/sidebank/RESULTS.md").write_text(txt)
print(txt)
