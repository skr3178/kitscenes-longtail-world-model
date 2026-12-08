"""Local PQ rater: Q-Align (OneAlign) quality in video mode at 1 fps, as in WorldMark's qalign_batch.py.

Runs in .venv_rater. Rates every <root>/**/<cam>.mp4 and writes <out>.json {path: {"q": 1..5, "norm": 0..100}}.
norm = 100 * (q - 1) / 4 (the board then divides by real calibration videos; see calibrate in summarise).
Usage: python rate_videos.py OUT.json ROOT [ROOT ...]
"""
import json
import sys
import time
import os
from pathlib import Path

import av
import torch
from PIL import Image
from transformers import AutoModelForCausalLM

MODEL = os.environ.get("ONEALIGN_MODEL", str(Path(__file__).resolve().parents[1] / "models/one-align"))


def frames_1fps(path):
    c = av.open(str(path))
    s = c.streams.video[0]
    fps = float(s.average_rate or 5)
    frs = [f.to_image() for f in c.decode(video=0)]
    step = max(1, int(round(fps)))
    return frs[::step]


def main():
    out = Path(sys.argv[1])
    res = json.loads(out.read_text()) if out.exists() else {}
    paths = sorted(p for root in sys.argv[2:] for p in Path(root).rglob("*.mp4") if ".tmp" not in p.name)
    todo = [p for p in paths if str(p) not in res]
    print(f"{len(paths)} videos, {len(todo)} to rate", flush=True)
    m = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True, torch_dtype=torch.float16, device_map={"": 0})
    t0 = time.time()
    for k, p in enumerate(todo):
        q = float(m.score([frames_1fps(p)], task_="quality", input_="video"))
        res[str(p)] = {"q": q, "norm": 100 * (q - 1) / 4}
        if k % 20 == 0 or k == len(todo) - 1:
            out.write_text(json.dumps(res, indent=0))
            print(f"[{k + 1}/{len(todo)}] {time.time() - t0:.0f} s  {p}  q={q:.3f}", flush=True)
    out.write_text(json.dumps(res, indent=0))
    print("RATING DONE", flush=True)


if __name__ == "__main__":
    main()
