"""Build hfjob/inputs/<run>/ for HF Jobs: start images (last past frame, 896x576 LANCZOS), poses (sub1 path), manifest.

Usage: python make_hfjob_inputs.py --run smoke --clips 0000005:front_left:0 0000005:rear:0 ... [--poses outputs/front400/poses]
       or --clips-file FILE (one sid:cam:seed a line)
"""
import argparse
import io
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--clips", nargs="*", default=[])
ap.add_argument("--clips-file")
ap.add_argument("--poses", type=Path, default=ROOT / "outputs/front400/poses")
a = ap.parse_args()
clips = a.clips + ([l.strip() for l in open(a.clips_file) if l.strip()] if a.clips_file else [])
want = defaultdict(set)
for c in clips:
    sid, cam, seed = c.split(":")
    want[sid].add(cam)
out = ROOT / "hfjob/inputs" / a.run
(out / "start").mkdir(parents=True, exist_ok=True)
pf = pq.ParquetFile(P)
instr = {}
for g in range(pf.num_row_groups):
    ids = pf.read_row_group(g, columns=["scenario_id"]).column("scenario_id").to_pylist()
    hit = [s for s in ids if s in want]
    if not hit:
        continue
    cams = sorted({c for s in hit for c in want[s]})
    t = pf.read_row_group(g, columns=["scenario_id", "driving_instruction"] + [f"frames_camera_{c}" for c in cams])
    for r in t.to_pylist():
        sid = r["scenario_id"]
        if sid not in want:
            continue
        instr[sid] = r["driving_instruction"]
        for cam in want[sid]:
            Image.open(io.BytesIO(r[f"frames_camera_{cam}"][-1]["bytes"])).convert("RGB").resize(
                (896, 576), Image.LANCZOS).save(out / "start" / f"{sid}_{cam}.png")
            (out / "poses" / sid).mkdir(parents=True, exist_ok=True)
            shutil.copy(a.poses / sid / f"{cam}.txt", out / "poses" / sid / f"{cam}.txt")
    print(f"row group {g}: {len(hit)} scenes", flush=True)
with open(out / "manifest.jsonl", "w") as f:
    for c in clips:
        sid, cam, seed = c.split(":")
        f.write(json.dumps({"sid": sid, "cam": cam, "seed": int(seed), "instruction": instr[sid]}) + "\n")
print(f"{len(clips)} clips -> {out}")
