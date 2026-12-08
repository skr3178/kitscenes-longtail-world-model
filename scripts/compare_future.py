"""Generated clips vs the REAL FUTURE footage of one validation scene, all six cameras.

Stage refs: write reference clips (876x568, 5 fps) from the dataset:
    <out>/ref/real_future/<sid>/<cam>.mp4   25 real future frames (0.2-5.0 s)
    <out>/ref/hold/<sid>/<cam>.mp4          last past frame x 25
    <out>/ref/real_past/<sid>/<cam>.mp4     the 21 real past frames
Stage view: side-by-side of <gen>/<sid>/<cam>.mp4 (top) and real future (bottom):
    <out>/view/<sid>_all6_<tag>_vs_real_future.mp4 / .gif, plus a still sheet at 1.2 / 3.2 / 5.0 s.

Usage: python compare_future.py refs --sid 0000903 --past val.parquet --future val_future_part.parquet --out OUT
       python compare_future.py view --sid 0000903 --gen OUT/seed0 --out OUT [--tag wan]
"""
import argparse
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_io import OUT_H, OUT_W, write_mp4

CAMS = ("front_left", "front", "front_right", "rear_left", "rear", "rear_right")   # display order, 3 per row


def row_of(parquet, sid, cols):
    pf = pq.ParquetFile(parquet)
    for g in range(pf.num_row_groups):
        ids = pf.read_row_group(g, columns=["scenario_id"]).column("scenario_id").to_pylist()
        if sid in ids:
            return pf.read_row_group(g, columns=cols).slice(ids.index(sid), 1).to_pylist()[0]
    raise SystemExit(f"{sid} not in {parquet}")


def decode(items):
    return [np.asarray(Image.open(io.BytesIO(f["bytes"])).convert("RGB").resize((OUT_W, OUT_H), Image.LANCZOS)) for f in items]


def read_mp4(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, OUT_H, OUT_W, 3)


def refs(args):
    cols = [f"frames_camera_{c}" for c in CAMS]
    past = row_of(args.past, args.sid, cols)
    fut = row_of(args.future, args.sid, cols)
    for c in CAMS:
        p, f = decode(past[f"frames_camera_{c}"]), decode(fut[f"frames_camera_{c}"])
        assert len(f) == 25, len(f)
        write_mp4(f, args.out / "ref/real_future" / args.sid / f"{c}.mp4")
        write_mp4([p[-1]] * 25, args.out / "ref/hold" / args.sid / f"{c}.mp4")
        write_mp4(p, args.out / "ref/real_past" / args.sid / f"{c}.mp4")
        print(c, len(p), "past,", len(f), "future frames", flush=True)
    print("REFS DONE", flush=True)


def view(args):
    tw, th = 438, 284
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    gen = {c: read_mp4(Path(args.gen) / args.sid / f"{c}.mp4") for c in CAMS}
    real = {c: read_mp4(args.out / "ref/real_future" / args.sid / f"{c}.mp4") for c in CAMS}

    def tile(arr, text):
        im = Image.fromarray(arr).resize((tw, th), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, d.textlength(text, font=font) + 10, 22], fill=(0, 0, 0))
        d.text((5, 2), text, fill=(255, 255, 255), font=font)
        return im

    frames = []
    for k in range(25):
        canvas = Image.new("RGB", (3 * tw, 4 * th))
        for i, c in enumerate(CAMS):
            col, block = i % 3, i // 3
            canvas.paste(tile(gen[c][k], f"{c} | {args.tag} | {0.2 * (k + 1):.1f} s"), (col * tw, (2 * block) * th))
            canvas.paste(tile(real[c][k], f"{c} | REAL future"), (col * tw, (2 * block + 1) * th))
        frames.append(canvas)
    vdir = args.out / "view"
    vdir.mkdir(parents=True, exist_ok=True)
    stem = vdir / f"{args.sid}_all6_{args.tag}_vs_real_future"
    write_mp4([np.asarray(f) for f in frames], stem.with_suffix(".mp4"))
    small = [f.resize((3 * tw * 3 // 4, 4 * th * 3 // 4), Image.LANCZOS) for f in frames]
    small[0].save(stem.with_suffix(".gif"), save_all=True, append_images=small[1:], duration=200, loop=0)
    for k in (5, 15, 24):
        frames[k].save(vdir / f"{args.sid}_all6_{args.tag}_vs_real_t{0.2 * (k + 1):.1f}.jpg", quality=88)
    print("VIEW DONE", stem, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["refs", "view"])
    ap.add_argument("--sid", required=True)
    ap.add_argument("--past")
    ap.add_argument("--future")
    ap.add_argument("--gen")
    ap.add_argument("--tag", default="wan")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    refs(a) if a.stage == "refs" else view(a)
