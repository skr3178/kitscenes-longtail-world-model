"""Summarise outputs/esrgan_test ratings: raw Q-Align score and board estimate per variant and category.

Board estimate per video: min(100, 100 * raw / C), C = 62.2 (28 Nov fit); scene PQ = 0.5 front + 0.1 x 5 others.
Usage: python esrgan_summary.py [outputs/esrgan_test]
"""
import collections
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
C = 62.2
W = {"front": 0.5}
d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs/esrgan_test"
rat = json.loads((d / "ratings.json").read_text())
run = json.loads((d / "run.json").read_text())
types = {r["scenario_id"]: r["scenario_type"] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}

tab = collections.defaultdict(dict)          # variant -> (sid, cam) -> raw
for p, v in rat.items():
    p = Path(p)
    tab[p.parts[-3]][(p.parts[-2], p.stem)] = v["norm"]
size = collections.defaultdict(int)
for c in run["clips"]:
    size[c["variant"]] += c["bytes"]

print(f"{'variant':9s} {'raw all':>8s} {'raw front':>9s} {'board est':>9s} {'MB':>6s}  s/frame   per category (board est)")
for v in run["variants"]:
    t = tab[v]
    sids = sorted({s for s, _ in t})
    scene = {s: sum(W.get(cam, 0.1) * min(100, 100 * t[(s, cam)] / C) for (ss, cam) in t if ss == s) for s in sids}
    bycat = collections.defaultdict(list)
    for s in sids:
        bycat[types[s].split(" ", 1)[1]].append(scene[s])
    raw_all = sum(t.values()) / len(t)
    raw_front = sum(x for (s, cam), x in t.items() if cam == "front") / len(sids)
    cats = "  ".join(f"{k[:12]} {sum(x) / len(x):.1f}" for k, x in sorted(bycat.items()))
    print(f"{v:9s} {raw_all:8.1f} {raw_front:9.1f} {sum(scene.values()) / len(scene):9.2f} {size[v] / 1e6:6.1f}  "
          f"{run.get('sec_per_frame', {}).get(v, '-')!s:7s}  {cats}")
