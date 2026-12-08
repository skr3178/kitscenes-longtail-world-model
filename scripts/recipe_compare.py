"""Recipe search table: front clip score (step 0 evaluator, held-frame bar x 1.0275) per scene and setting.

Reads all ratings in outputs/wan14, outputs/recipe, outputs/sub1_rating, outputs/ref400. Writes outputs/recipe/COMPARE.md.
Rows: the 6 recipe scenes (and the 14 wan14 scenes for the settings run on them).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
K = 1.0275
Q = {}
for f in ("outputs/wan14/ratings.json", "outputs/recipe/ratings.json", "outputs/sub1_rating/ratings.json",
          "outputs/ref400/ratings.json"):
    p = ROOT / f
    if p.exists():
        for k, v in json.loads(p.read_text()).items():
            k = k.split("kitscenes-longtail-challenge/")[-1]
            Q[k] = v["q"]
V = {  # name -> path pattern
    "our warp": "outputs/sub1_warp/videos/{s}/front.mp4",
    "plain s0": "outputs/wan14/plain/{s}/front.mp4",
    "plain s0+up": "outputs/wan_gv3/plain/gv3/{s}/front.mp4",
    "cam s0": "outputs/wan14/camctrl/seed0/{s}/front.mp4",
    "cam s0+up": "outputs/wan_gv3/camctrl/gv3/{s}/front.mp4",
    "S3 prompt": "outputs/recipe/S3_prompt/seed0/{s}/front.mp4",
    "S3+up": "outputs/recipe/S3_prompt_gv3/gv3/{s}/front.mp4",
    "S2 1152": "outputs/recipe/S2_1152/seed0/{s}/front.mp4",
    "S2+up": "outputs/recipe/S2_1152_gv3/gv3/{s}/front.mp4",
    "S4 50st": "outputs/recipe/S4_50steps/seed0/{s}/front.mp4",
    "S4+up": "outputs/recipe/S4_50steps_gv3/gv3/{s}/front.mp4",
    "20 steps": "outputs/recipe/T20/seed0/{s}/front.mp4",
    "20st+up": "outputs/recipe/T20_gv3/gv3/{s}/front.mp4",
    "TeaCache": "outputs/recipe/TC10/seed0/{s}/front.mp4",
    "TC+up": "outputs/recipe/TC10_gv3/gv3/{s}/front.mp4",
    "20st+TC": "outputs/recipe/T20TC10/seed0/{s}/front.mp4",
    "20st+TC+up": "outputs/recipe/T20TC10_gv3/gv3/{s}/front.mp4",
}
BEST = {"best-of-3": ["outputs/wan14/camctrl/seed0/{s}/front.mp4", "outputs/recipe/S1_seed1/seed1/{s}/front.mp4",
                      "outputs/recipe/S1_seed2/seed2/{s}/front.mp4"],
        "best-of-3+up": ["outputs/wan_gv3/camctrl/gv3/{s}/front.mp4", "outputs/recipe/S1_seed1_gv3/gv3/{s}/front.mp4",
                         "outputs/recipe/S1_seed2_gv3/gv3/{s}/front.mp4"]}
for sid_file in ("outputs/recipe/ids.txt", "outputs/wan14/ids.txt"):
    pass
R6 = (ROOT / "outputs/recipe/ids.txt").read_text().split()
R14 = (ROOT / "outputs/wan14/ids.txt").read_text().split()


def sc(s, q):
    return min(100.0, 100 * q / (K * Q[f"outputs/ref400/hold/{s}/front.mp4"]))


def table(sids, title):
    cols = {}
    for n, pat in V.items():
        cols[n] = {s: Q[pat.format(s=s)] for s in sids if pat.format(s=s) in Q}
    for n, pats in BEST.items():
        cols[n] = {s: max(Q[p.format(s=s)] for p in pats if p.format(s=s) in Q) for s in sids
                   if all(p.format(s=s) in Q for p in pats)}
    cols = {n: c for n, c in cols.items() if c}
    out = [f"## {title}", "", "| scene | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for s in sids:
        out.append(f"| {s} | " + " | ".join(f"{sc(s, c[s]):.1f}" if s in c else "—" for c in cols.values()) + " |")
    out.append("| **mean (n at 100)** | " + " | ".join(
        f"{sum(sc(s, q) for s, q in c.items()) / len(c):.1f} ({sum(sc(s, q) >= 100 for s, q in c.items())}/{len(c)})"
        for c in cols.values()) + " |")
    return out


txt = "\n".join(["# Recipe search: front clip score (100 = at or above the bar)", ""] + table(R6, "6 recipe scenes") + [""]
                + table(R14, "14 dev scenes")) + "\n"
(ROOT / "outputs/recipe/COMPARE.md").parent.mkdir(parents=True, exist_ok=True)
(ROOT / "outputs/recipe/COMPARE.md").write_text(txt)
print(txt)
