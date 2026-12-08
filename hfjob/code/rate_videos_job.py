"""Cloud copy of scripts/rate_videos.py (Q-Align OneAlign, video mode, 1 fps). Same scoring; model path from argv, optional shard.
Usage: python rate_videos_job.py MODEL OUT.json SHARD(i/n) ROOT [ROOT ...]   (run from the folder the clip paths are relative to)"""
import json
import sys
import time
from pathlib import Path

import av
import torch
from transformers import AutoModelForCausalLM


def frames_1fps(path):
    c = av.open(str(path))
    s = c.streams.video[0]
    fps = float(s.average_rate or 5)
    frs = [f.to_image() for f in c.decode(video=0)]
    step = max(1, int(round(fps)))
    c.close()
    return frs[::step]


def main():
    model, out = sys.argv[1], Path(sys.argv[2])
    i, n = map(int, sys.argv[3].split("/"))
    paths = sorted(p for root in sys.argv[4:] for p in Path(root).rglob("*.mp4") if ".tmp" not in p.name)
    res = json.loads(out.read_text()) if out.exists() else {}
    todo = [p for p in paths[i::n] if str(p) not in res]
    print(f"{len(paths)} videos, shard {i}/{n}: {len(todo)} to rate", flush=True)
    m = AutoModelForCausalLM.from_pretrained(model, trust_remote_code=True, torch_dtype=torch.float16, device_map={"": 0})
    t0 = time.time()
    for k, p in enumerate(todo):
        q = float(m.score([frames_1fps(p)], task_="quality", input_="video"))
        res[str(p)] = {"q": q, "norm": 100 * (q - 1) / 4}
        if k % 50 == 0 or k == len(todo) - 1:
            out.write_text(json.dumps(res, indent=0))
            print(f"[{k + 1}/{len(todo)}] {time.time() - t0:.0f} s  {p}  q={q:.3f}", flush=True)
    out.write_text(json.dumps(res, indent=0))
    print("RATING DONE", flush=True)


if __name__ == "__main__":
    main()
