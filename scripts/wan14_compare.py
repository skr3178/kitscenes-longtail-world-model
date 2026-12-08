"""Compare front-camera clips on the 14 dev scenes: our warp (sub1) vs plain Wan2.2 vs FastWan vs camera-path Wan2.2.

Score per clip = step 0 evaluator: min(100, 100 * q / (1.0275 * q_held_frame)) on the 1-5 q scale (front camera = 50 % of PQ).
Inputs: outputs/wan14/ratings.json, outputs/ref400/ratings.json, outputs/sub1_rating/ratings.json, outputs/wan14/*/run.json
Writes outputs/wan14/COMPARE.md and prints it.
"""
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
K = 1.0275
O = ROOT / "outputs/wan14"
SIDS = (O / "ids.txt").read_text().split()
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}


def front_q(path, marker):
    out = {}
    for p, v in json.loads(Path(path).read_text()).items():
        p = Path(p)
        if marker in str(p) and p.stem == "front":
            out[p.parts[-2]] = v["q"]
    return out


ref = ROOT / "outputs/ref400/ratings.json"
cols = {"held frame": front_q(ref, "/ref400/hold/"), "real past": front_q(ref, "/ref400/real/"),
        "our warp (sub1)": front_q(ROOT / "outputs/sub1_rating/ratings.json", "/sub1_warp/videos/")}
w = O / "ratings.json"
for name, sub in (("plain Wan2.2", "/wan14/plain/"), ("FastWan", "/wan14/fast/"), ("camera-path", "/wan14/camctrl/")):
    cols[name] = front_q(w, sub) if w.exists() else {}
bar = cols["held frame"]


def score(q, s):
    return min(100.0, 100 * q / (K * bar[s]))


names = list(cols)
lines = ["# 14 dev scenes, front camera: predicted clip score (step 0 evaluator; 100 = at or above the bar)", "",
         "| Scene | Category | " + " | ".join(names) + " |", "|---|---|" + "---:|" * len(names)]
for s in SIDS:
    cells = [f"{score(cols[n][s], s):.1f}" if s in cols[n] else "—" for n in names]
    lines.append(f"| {s} | {types[s]} | " + " | ".join(cells) + " |")
means = []
for n in names:
    v = [score(cols[n][s], s) for s in SIDS if s in cols[n]]
    at = sum(x >= 100 for x in v)
    means.append(f"{sum(v) / len(v):.1f} ({at}/{len(v)} at 100)" if v else "—")
lines.append("| **mean** | | " + " | ".join(means) + " |")
lines += ["", "Raw rating (0-100) means: " + ", ".join(
    f"{n} {sum(100 * (cols[n][s] - 1) / 4 for s in SIDS if s in cols[n]) / max(1, sum(s in cols[n] for s in SIDS)):.1f}" for n in names)]
for n, d in (("plain Wan2.2", "plain"), ("FastWan", "fast")):
    rj = O / d / "run.json"
    if rj.exists():
        sec = [c["seconds"] for c in json.loads(rj.read_text())["clips"]]
        lines.append(f"{n}: {len(sec)} clips, median {sorted(sec)[len(sec) // 2]:.0f} s a clip")
log = ROOT / "logs/wan14.log"
if log.exists():
    sec = [float(l.split(": ")[1].split(" s")[0]) for l in log.read_text().splitlines() if l.startswith("front: ") and " s, " in l]
    if sec:
        lines.append(f"camera-path: {len(sec)} clips, median {sorted(sec)[len(sec) // 2]:.0f} s a clip")
txt = "\n".join(lines) + "\n"
(O / "COMPARE.md").write_text(txt)
print(txt)
