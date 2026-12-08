"""4 Dec: single-encode variants of the 0000055 rear_right clip straight from the original 3504x2272 past frames
(no gv3, one encode). Static unless the name says zoom. Writes outputs/sub3/snow055/<variant>/0000055/rear_right.mp4."""
import sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hold_enh import clahe, unsharp, gamma, satcon  # noqa: E402
from levels_clips import lut_auto  # noqa: E402
from warp_gv3_single import encode  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
SID, CAM = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("0000055", "rear_right")
OUT = ROOT / "outputs/sub3/snow055"
F = np.load(OUT / "src" / f"{SID}_{CAM}.npz")["frames"]
W, H = 876, 568
K = {"lz": Image.LANCZOS, "bc": Image.BICUBIC, "ar": Image.BOX}


def view(fi=-1, z=1.0, cx=0.5, cy=0.5, k="lz"):
    f = F[fi]; h, w = f.shape[:2]
    cw, chh = w / z, h / z
    x0 = min(max(cx * w - cw / 2, 0), w - cw); y0 = min(max(cy * h - chh / 2, 0), h - chh)
    return np.asarray(Image.fromarray(f).resize((W, H), K[k], box=(x0, y0, x0 + cw, y0 + chh)))


def lv(x, m):
    if m == "none": return x
    if m.startswith("auto"): return lut_auto(x, float(m[4:]) / 100)[x]
    if m.startswith("clahe"): return clahe(x, 2.0, float(m[5:]) / 100)
    if m.startswith("sh"): return unsharp(x, float(m[2:]) / 100)
    if m.startswith("gam"): return gamma(x, float(m[3:]) / 100)
    if m.startswith("sat"): return satcon(x, float(m[3:]) / 100, 1.0)
    if m == "auto30sh20": return unsharp(lut_auto(x, 0.3)[x], 0.2)
    raise ValueError(m)


def put(name, frames, crf):
    dst = OUT / name / SID / f"{CAM}.mp4"
    if dst.exists(): return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4"); encode(frames, tmp, crf, "medium"); tmp.rename(dst)


V = []
for k in K:
    for crf in (18, 12, 8): V.append((f"A_{k}_crf{crf}", dict(k=k), "none", crf))
for m in ("auto15", "auto30", "auto50", "clahe25", "clahe50", "sh20", "sh40", "gam90", "gam110", "sat115"):
    V.append((f"B_{m}", {}, m, 12))
for z, cx, cy in ((1.15, .5, .5), (1.3, .5, .5), (1.6, .5, .5), (2.0, .5, .5), (1.3, .5, .65), (1.6, .5, .65), (2.0, .5, .65), (2.0, .3, .65), (2.0, .7, .65)):
    for m in ("none", "auto30"): V.append((f"C_z{int(z * 100)}_x{int(cx * 100)}_y{int(cy * 100)}_{m}", dict(z=z, cx=cx, cy=cy), m, 12))
for fi in (-3, -6, -11, -16, -21): V.append((f"D_f{-fi}", dict(fi=fi), "none", 12))
for name, kw, m, crf in V:
    put(name, [lv(view(**kw), m)] * 25, crf)
for z0 in (1.0, 1.3):
    put(f"E_zoom{int(z0 * 100)}", [view(z=z0 * (1 + 0.06 * i / 24)) for i in range(25)], 12)
print("SNOW055 VARIANTS", len(V) + 2)
