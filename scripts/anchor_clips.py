"""Photometric anchoring (our own implementation of the idea in Tarot's path_to_100pq.md, F4/P1): warped clips drift in
colour/saturation away from the real t=0 frame (+11-18 % saturation over a clip). Pull every frame's per-channel Lab
mean/std back towards the last real frame of the same camera, then a light unsharp mask (acutance).

Usage: python anchor_clips.py --src DIR --out DIR --ids-file F [--cams ...] [--alpha 0.8] [--sharp 0.3]
Reads <src>/<sid>/<cam>.mp4, writes <out>/<sid>/<cam>.mp4 (CRF 18). CPU only.
"""
import argparse
import io
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_io import OUT_H, OUT_W, write_mp4  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"
CAMS = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]


def read_frames(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, OUT_H, OUT_W, 3)


def stats(lab):
    x = lab.reshape(-1, 3)
    return x.mean(0), x.std(0) + 1e-3


def anchor(frames, ref, alpha, sharp):
    rm, rs = stats(cv2.cvtColor(ref, cv2.COLOR_RGB2LAB).astype(np.float32))
    out = []
    for f in frames:
        lab = cv2.cvtColor(f, cv2.COLOR_RGB2LAB).astype(np.float32)
        m, s = stats(lab)
        tm, ts = m + alpha * (rm - m), s + alpha * (rs - s)      # partial pull: content changes over the clip
        lab = (lab - m) / s * ts + tm
        g = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        if sharp > 0:
            blur = cv2.GaussianBlur(g, (0, 0), 1.0)
            g = cv2.addWeighted(g, 1 + sharp, blur, -sharp, 0)
        out.append(g)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--cams", nargs="+", default=CAMS)
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--sharp", type=float, default=0.3)
    a = ap.parse_args()
    ids = {l.split()[0] for l in open(a.ids_file) if l.strip()}
    pf = pq.ParquetFile(P)
    for g in range(pf.num_row_groups):
        got = pf.read_row_group(g, columns=["scenario_id"]).column("scenario_id").to_pylist()
        if not ids & set(got):
            continue
        t = pf.read_row_group(g, columns=["scenario_id"] + [f"frames_camera_{c}" for c in a.cams])
        for r in t.to_pylist():
            sid = r["scenario_id"]
            if sid not in ids:
                continue
            for cam in a.cams:
                src = a.src / sid / f"{cam}.mp4"
                if not src.exists():
                    continue
                ref = np.asarray(Image.open(io.BytesIO(r[f"frames_camera_{cam}"][-1]["bytes"])).convert("RGB")
                                 .resize((OUT_W, OUT_H), Image.LANCZOS))
                dst = a.out / sid / f"{cam}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.stem + ".tmp.mp4")
                write_mp4(anchor(read_frames(src), ref, a.alpha, a.sharp), tmp, crf=18)
                tmp.rename(dst)
            print("anchored", sid, flush=True)
    print("ANCHOR DONE", flush=True)


if __name__ == "__main__":
    main()
