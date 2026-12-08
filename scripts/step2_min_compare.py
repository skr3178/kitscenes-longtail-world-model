"""Compare step-2 minimal variants with the real footage of the same scene, clip by clip (21 calibration scenes).

Inputs: outputs/ratings_20261128.json (calib/real/, calib/hold/), outputs/sub1_rating/ratings.json (V0 = sub1),
outputs/step2_min/ratings.json (V1 crf18, V2 crf18_gv3, V3 sub1_gv3). Also checks the re-rendered paths equal sub1's,
format problems, and clip sizes (zip-size estimate for 2,400 clips).
Proxy score per scene = 100 * sum_cam w_cam * min(1, ours / real), w = front 0.5, others 0.1 (k = 1).
Writes outputs/step2_min/COMPARE.md and prints it.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from video_io import check_mp4  # noqa: E402

O = ROOT / "outputs/step2_min"
W = {"front": .5, "front_left": .1, "front_right": .1, "rear": .1, "rear_left": .1, "rear_right": .1}
cats = dict(l.rstrip("\n").split("\t") for l in open(ROOT / "outputs/calib/scenes.tsv") if l.strip())
ids = sorted(cats)


def index(path, marker):
    """{(sid, cam): raw} for keys containing marker/<sid>/<cam>.mp4."""
    out = {}
    if not Path(path).exists():
        return out
    for k, v in json.loads(Path(path).read_text()).items():
        if marker in k:
            p = Path(k)
            out[(p.parent.name, p.stem)] = v["norm"]
    return out


real = index(ROOT / "outputs/ratings_20261128.json", "calib/real/")
hold = index(ROOT / "outputs/ratings_20261128.json", "calib/hold/")
r2 = ROOT / "outputs/step2_min/ratings.json"
V = {"V0 sub1 (CRF 23)": (index(ROOT / "outputs/sub1_rating/ratings.json", "sub1_warp/videos/"), ROOT / "outputs/sub1_warp/videos"),
     "V1 CRF 18": (index(r2, "step2_min/crf18/videos/"), O / "crf18/videos"),
     "V2 CRF 18 + gv3": (index(r2, "gv3_on_crf18/gv3/"), O / "gv3_on_crf18/gv3"),
     "V3 sub1 + gv3": (index(r2, "gv3_on_sub1/gv3/"), O / "gv3_on_sub1/gv3"),
     "held frame": (hold, None)}

L = ["# Step 2 minimal test: variants vs real footage, 21 calibration scenes (126 clips)", "",
     "| Variant | Clips rated | Mean ours/real | Front ours/real | Clips ≥ real | Proxy score (k=1) | Mean raw | MB a clip | Est. zip GB (2,400) | Format problems |",
     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
percat = {}
for name, (r, vdir) in V.items():
    keys = [(s, c) for s in ids for c in W if (s, c) in r and (s, c) in real]
    ratio = np.array([r[k] / real[k] for k in keys])
    front = np.array([r[(s, "front")] / real[(s, "front")] for s in ids if (s, "front") in r and (s, "front") in real])
    scenes = {s: 100 * sum(W[c] * min(1.0, r[(s, c)] / real[(s, c)]) for c in W)
              for s in ids if all((s, c) in r and (s, c) in real for c in W)}
    percat[name] = scenes
    mb = probs = zipgb = "—"
    if not keys:
        L.append(f"| {name} | 0 | — | — | — | — | — | — | — | — |")
        continue
    if vdir is not None:
        files = [vdir / s / f"{c}.mp4" for s in ids for c in W if (vdir / s / f"{c}.mp4").exists()]
        if files:
            sizes = [f.stat().st_size for f in files]
            mb = f"{np.mean(sizes) / 1e6:.2f}"
            probs = str(sum(1 for f in files if check_mp4(f)[1]))
            zipgb = f"{np.mean(sizes) * 2400 / 1e9:.2f}"
    L.append(f"| {name} | {len(keys)} | {ratio.mean():.3f} | {front.mean():.3f} | {int((ratio >= 1).sum())} | "
             f"{np.mean(list(scenes.values())):.2f} | {np.mean([r[k] for k in keys]):.1f} | {mb} | {zipgb} | {probs} |")

L += ["", "Proxy score by category (k=1; 3 scenes each):", "",
      "| Category | " + " | ".join(percat) + " |", "|---|" + "---:|" * len(percat)]
for cat in sorted(set(cats.values())):
    row = []
    for name in percat:
        v = [percat[name][s] for s in ids if cats[s] == cat and s in percat[name]]
        row.append(f"{np.mean(v):.1f}" if v else "—")
    L.append(f"| {cat} | " + " | ".join(row) + " |")

# paths of the re-render must equal sub1's
sub = {json.loads(l)["scenario_id"]: json.loads(l)["future_trajectory"] for l in open(ROOT / "outputs/sub1_warp/trajectories.jsonl")}
tj = O / "crf18/trajectories.jsonl"
if tj.exists():
    new = {json.loads(l)["scenario_id"]: json.loads(l)["future_trajectory"] for l in open(tj)}
    diff = [s for s in new if not np.allclose(new[s], sub[s], atol=1e-3)]
    L += ["", f"Re-rendered paths equal sub1: {len(new) - len(diff)} of {len(new)}" + (f"; differ: {diff}" if diff else "")]
(O / "COMPARE.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
