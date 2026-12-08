"""Run the challenge page's own upload checks (validate_predictions_file, validate_videos_file, copied at run time
from challenge/space/src/utils.py) on a local submission folder, without gradio or network.

Usage: python official_validate.py OUTDIR   (expects OUTDIR/trajectories.jsonl and OUTDIR/videos.zip)
"""
import json, re, sys, zipfile
from pathlib import Path, PurePosixPath
import numpy as np

src = (Path(__file__).resolve().parents[1] / "challenge/space/src/utils.py").read_text()
ns = dict(json=json, zipfile=zipfile, Path=Path, PurePosixPath=PurePosixPath, np=np,
          EXPECTED_PREDICTION_RECORDS=400, ALLOWED_PREDICTION_FILE_SUFFIXES={".jsonl"}, ALLOWED_VIDEOS_FILE_SUFFIXES={".zip"},
          VIDEO_CAMERAS=("front", "front_left", "front_right", "rear", "rear_left", "rear_right"),
          MAX_VIDEO_UNCOMPRESSED_BYTES=50 * 1024 * 1024)
for name in ("validate_predictions_file", "validate_videos_file"):
    exec(re.search(rf"^def {name}\(.*?(?=^def )", src, re.S | re.M).group(0), ns)
d = Path(sys.argv[1])
for label, fn, f in (("trajectories.jsonl", "validate_predictions_file", "trajectories.jsonl"), ("videos.zip", "validate_videos_file", "videos.zip")):
    errs = ns[fn](str(d / f))
    print(f"{label}: {'OK' if not errs else f'{len(errs)} problem(s)'}")
    for e in errs[:6]:
        print("   -", e)
