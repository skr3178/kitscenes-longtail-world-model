"""4 Dec: slow zoom-in on a static front clip (scene 0000082: the path is a stop, so the warp front is a held frame;
the organisers zero near-static videos). Frame 0 stays the original; frame i is zoomed by 1 + z*i/24 about the centre.
Usage: python front_zoom.py SRC.mp4 DST.mp4 Z_PERCENT [--crf 18]"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esrgan_test import read_mp4  # noqa: E402
from warp_gv3_single import encode  # noqa: E402
ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path); ap.add_argument("dst", type=Path); ap.add_argument("z", type=float)
ap.add_argument("--crf", type=int, default=18)
a = ap.parse_args()
fr = [np.ascontiguousarray(f) for f in read_mp4(a.src)]
f0, n = fr[0], len(fr)
h, w = f0.shape[:2]
out = []
for i in range(n):
    s = 1 + a.z / 100 * i / (n - 1)
    M = np.array([[s, 0, (1 - s) * w / 2], [0, s, (1 - s) * h / 2]], np.float32)
    out.append(f0 if i == 0 else cv2.warpAffine(f0, M, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT))
a.dst.parent.mkdir(parents=True, exist_ok=True)
tmp = a.dst.with_name(a.dst.stem + ".tmp.mp4")
encode(out, tmp, a.crf, "medium"); tmp.rename(a.dst)
print(a.dst, n, "frames", (w, h))
