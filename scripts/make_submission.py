"""Render all test scenarios and write trajectories.jsonl + videos.zip. Resumable.

Usage: python make_submission.py OUTDIR parquet [parquet ...] [--limit N]
"""
import argparse
import json
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))  # allows `python -I`
from ego_mask import masks
from planner import plan
from video_io import check_mp4, write_mp4
from warp_render import CAMS, Corridor, Renderer, decode_sources, headings, to_uint8

COLUMNS = ["scenario_id", "driving_instruction", "trajectory.past"] + [f"frames_camera_{c}" for c in CAMS]


def rows(files, shard=0, nshards=1):
    """Yield scene rows; with nshards > 1 only row groups g with g % nshards == shard (each process reads its own part)."""
    k = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            if k % nshards == shard:
                for batch in pf.read_row_group(g, columns=COLUMNS).to_batches(max_chunksize=2):
                    yield from batch.to_pylist()
            k += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir", type=Path)
    ap.add_argument("parquet", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ground", type=float, default=2.4)
    ap.add_argument("--wall", type=float, default=20.0)
    ap.add_argument("--crf", type=int, default=23)
    ap.add_argument("--ids", default="", help="file with scenario ids (first column); render only these")
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--shard", default="0/1", help="k/n: render only row groups g with g %% n == k (no zip; run a final pass to zip)")
    ap.add_argument("--firm", action="store_true", help="planner: firm first step (>= 0.55 m along the heading)")
    args = ap.parse_args()
    shard, nshards = map(int, args.shard.split("/"))
    only = {l.split()[0] for l in open(args.ids) if l.strip()} if args.ids else None

    vid = args.outdir / "videos"
    vid.mkdir(parents=True, exist_ok=True)
    rend = Renderer(masks=masks(), ground=args.ground, wall=args.wall)
    trajectories, done, t0 = {}, 0, time.time()
    encoder = ThreadPoolExecutor(6)
    for r in rows(args.parquet, shard, nshards):
        sid = r["scenario_id"]
        if only is not None and sid not in only:
            continue
        past = np.array(r["trajectory"]["past"], dtype=float)
        future = plan(past, r["driving_instruction"], firm=args.firm)
        trajectories[sid] = future
        done += 1
        targets = [vid / sid / f"{c}.mp4" for c in CAMS]
        if not all(p.exists() for p in targets):
            path = np.vstack([past, future])
            yaw = headings(path)
            yaw = yaw - yaw[len(past) - 1]            # the world frame is the ego frame at t0
            src = decode_sources(r)
            corridor = Corridor(path, args.wall, "cuda")
            jobs = []
            for cam, target in zip(CAMS, targets):
                frames = [to_uint8(rend.render(cam, src, path, yaw, path[len(past) + k], yaw[len(past) + k], corridor))
                          for k in range(len(future))]
                tmp = target.with_name(target.stem + ".tmp.mp4")
                jobs.append((encoder.submit(write_mp4, frames, tmp, args.crf), tmp, target))
            for job, tmp, target in jobs:
                job.result()
                tmp.rename(target)
        if done % 10 == 0 or done <= 3:
            print(f"{done} scenarios, {time.time() - t0:.0f} s elapsed, last {sid} '{r['driving_instruction']}'", flush=True)
        if args.limit and done >= args.limit:
            break

    if nshards > 1:
        print(f"shard {shard}/{nshards} done,", len(trajectories), "scenes", flush=True)
        return
    with open(args.outdir / "trajectories.jsonl", "w") as f:
        for sid in sorted(trajectories):
            f.write(json.dumps({"scenario_id": sid, "future_trajectory": np.round(trajectories[sid], 3).tolist()}) + "\n")

    files = [vid / sid / f"{c}.mp4" for sid in sorted(trajectories) for c in CAMS]
    if args.no_zip:
        print("done (no zip),", len(trajectories), "scenes", flush=True)
        return
    with ThreadPoolExecutor(12) as ex:
        bad = [(str(p), probs) for p, (_, probs) in zip(files, ex.map(check_mp4, files)) if probs]
    print("format check:", len(files), "videos,", len(bad), "bad", bad[:3])
    with zipfile.ZipFile(args.outdir / "videos.zip", "w", zipfile.ZIP_STORED) as z:
        for p in files:
            z.write(p, f"{p.parent.name}/{p.name}")
    print(f"videos.zip {(args.outdir / 'videos.zip').stat().st_size / 1e9:.2f} GB (limit 3), {len(trajectories)} trajectories")


if __name__ == "__main__":
    main()
