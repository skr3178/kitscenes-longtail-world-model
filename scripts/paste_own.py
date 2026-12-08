"""Paste the own-vehicle area (ego_mask polygons, soft edge) from the last real frame into every frame of generated clips.
Wan side/rear clips morph the ego car body (e.g. rear turns into a dashboard); the warp renderer already does this paste.

Usage: python paste_own.py --src outputs/sidewan/cam_gv3/gv3 --out outputs/sidewan/cam_gv3_paste --ids 0000005 ... [--cams ...]
Reads <src>/<sid>/<cam>.mp4, writes <out>/<sid>/<cam>.mp4 (CRF 18). CPU only.
"""
import argparse
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ego_mask import POLYGONS, masks  # noqa: E402
from video_io import OUT_H, OUT_W, write_mp4  # noqa: E402
from wan_scene import load_row  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"


def read_frames(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, OUT_H, OUT_W, 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--cams", nargs="+", default=[c for c in POLYGONS if c != "front"])
    a = ap.parse_args()
    mk = masks(scale=1, grow=4)
    alpha = {c: np.asarray(Image.fromarray((mk[c] * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)),
                           np.float32)[..., None] / 255 for c in a.cams}
    for sid in a.ids:
        row = load_row(str(PARQUET), sid, a.cams)
        for cam in a.cams:
            src = a.src / sid / f"{cam}.mp4"
            if not src.exists():
                print("missing", src, flush=True)
                continue
            still = np.asarray(Image.open(io.BytesIO(row[f"frames_camera_{cam}"][-1]["bytes"])).convert("RGB")
                               .resize((OUT_W, OUT_H), Image.LANCZOS), np.float32)
            frames = [(f * (1 - alpha[cam]) + still * alpha[cam]).round().clip(0, 255).astype(np.uint8)
                      for f in read_frames(src).astype(np.float32)]
            dst = a.out / sid / f"{cam}.mp4"
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp.mp4")
            write_mp4(frames, tmp, crf=18)
            tmp.rename(dst)
            print("pasted", dst, flush=True)
    print("PASTE DONE", flush=True)


if __name__ == "__main__":
    main()
