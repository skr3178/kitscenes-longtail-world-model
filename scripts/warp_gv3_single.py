"""Single-pass side cameras: our warp renderer (sub1 path, SS 2) -> realesr-general-x4v3 (gv3, 4x up, AREA back) in memory
-> optional unsharp -> ONE libx264 encode (preset/CRF chosen here). Today's gv3 sides are warp -> mp4 (CRF 23/18) -> decode
-> gv3 -> mp4 CRF 18 medium. Tests Tarot B8's encode settings (CRF 15 others / slow, sharpen 0.24) in our own code.

Usage: python warp_gv3_single.py --ids outputs/step2_min/ids.txt --out outputs/single --crf 15 --preset slow --sharp 0.24
Writes <out>/<sid>/<cam>.mp4 for the five side/rear cameras.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ego_mask import masks  # noqa: E402
from esrgan_test import enhance, load  # noqa: E402
from make_submission import rows  # noqa: E402
from planner import plan  # noqa: E402
from video_io import FPS, check_mp4  # noqa: E402
from warp_render import Corridor, Renderer, decode_sources, headings, to_uint8  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]


def encode(frames, path, crf, preset, gop=0):
    h, w = frames[0].shape[:2]
    # gop 5: one keyframe a second (frames 0, 5, 10, 15, 20), no B-frames; default x264 puts B-frames (highest QP) there
    g = ["-g", str(gop), "-keyint_min", str(gop), "-bf", "0", "-sc_threshold", "0"] if gop else []
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", preset, *g, "-r", str(FPS),
           "-movflags", "+faststart", str(path)]
    subprocess.run(cmd, input=b"".join(np.ascontiguousarray(f).tobytes() for f in frames), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--crf", type=int, default=15)
    ap.add_argument("--preset", default="slow")
    ap.add_argument("--sharp", type=float, default=0.0)
    ap.add_argument("--cams", nargs="+", default=SIDE)
    ap.add_argument("--ground", type=float, default=2.4)
    ap.add_argument("--wall", type=float, default=20.0)
    ap.add_argument("--up", default="gv3", choices=["gv3", "x4p", "none"])
    ap.add_argument("--gop", type=int, default=0)
    ap.add_argument("--wall-height", type=float, default=14.0, help="-10 = background at infinity (variant V1)")
    ap.add_argument("--speed", type=float, default=1.0, help="translation scale of the camera path (yaw stays at true time)")
    ap.add_argument("--speed-file", help="CSV sid,f: per-scene translation scale (overrides --speed)")
    ap.add_argument("--road-only", action="store_true", help="ground plane only within --wall metres of the path; rest at infinity")
    ap.add_argument("--clips-file", help="CSV sid,cam[,f]: render only these clips (per-clip translation scale); skips existing files")
    ap.add_argument("--pre", default="none", choices=["none", "auto", "auto_nlm"],
                    help="levels map BEFORE the upscaler (4 Dec: luma 1..99.5 %% stretch fixed from frame 0; auto_nlm adds a denoise)")
    a = ap.parse_args()
    only = {l.split()[0] for l in open(a.ids) if l.strip()}
    fmap = {}
    if a.speed_file:
        fmap = {l.split(",")[0]: float(l.split(",")[1]) for l in open(a.speed_file) if l.strip() and not l.startswith("sid")}
    clips = {}
    if a.clips_file:
        for l in open(a.clips_file):
            p_ = l.strip().split(",")
            if len(p_) >= 2 and not l.startswith("sid"):
                clips.setdefault(p_[0], {})[p_[1]] = float(p_[2]) if len(p_) > 2 and p_[2] else a.speed
        only = set(clips)
    rend = Renderer(masks=masks(), ground=a.ground, wall=a.wall, wall_height=a.wall_height, road_only=a.road_only)   # defaults 2.4 / 20 = make_submission (sub1)
    net = None if a.up == "none" else load(a.up)
    t0 = time.time()
    for r in rows([ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"]):
        sid = r["scenario_id"]
        cams = [c for c in clips[sid] if not (a.out / sid / f"{c}.mp4").exists()] if clips and sid in clips else a.cams
        if sid not in only or not cams or all((a.out / sid / f"{c}.mp4").exists() for c in cams):
            continue
        past = np.array(r["trajectory"]["past"], dtype=float)
        fut = plan(past, r["driving_instruction"], firm=True)        # sub1 / step2_min path
        path = np.vstack([past, fut])
        yaw = headings(path)
        yaw = yaw - yaw[len(past) - 1]
        src = decode_sources(r)
        corridor = Corridor(path, a.wall, "cuda")
        for cam in cams:
            f = clips[sid][cam] if clips else fmap.get(sid, a.speed)

            def pos(k):                                   # position at scaled time f * (k + 1) * 0.2 s along the planned path
                t = len(past) - 1 + f * (k + 1)
                i0 = int(np.floor(t))
                w = t - i0
                return path[i0] * (1 - w) + path[min(i0 + 1, len(path) - 1)] * w
            frames = [to_uint8(rend.render(cam, src, path, yaw, pos(k) if f != 1.0 else path[len(past) + k],
                                           yaw[len(past) + k], corridor)) for k in range(len(fut))]
            if a.pre != "none":                              # one fixed map per clip, taken from its first frame
                lo, hi = np.percentile(cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY), [1.0, 99.5])
                lut = np.clip((np.arange(256, dtype=np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
                frames = [lut[f] for f in frames]
                if a.pre == "auto_nlm":
                    frames = [cv2.fastNlMeansDenoisingColored(f, None, 5, 5, 7, 21) for f in frames]
            if net is not None:
                frames = enhance(net, [np.ascontiguousarray(f) for f in frames], False)
            if a.sharp > 0:
                frames = [cv2.addWeighted(f, 1 + a.sharp, cv2.GaussianBlur(f, (0, 0), 1.0), -a.sharp, 0) for f in frames]
            dst = a.out / sid / f"{cam}.mp4"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp.mp4")
            encode(frames, tmp, a.crf, a.preset, a.gop)
            tmp.rename(dst)
            _, probs = check_mp4(dst)
            if probs:
                print("PROBLEMS", dst, probs, flush=True)
        print(f"{sid} done, {time.time() - t0:.0f} s", flush=True)
    print("SINGLE DONE", flush=True)


if __name__ == "__main__":
    main()
