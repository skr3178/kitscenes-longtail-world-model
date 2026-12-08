"""Photometric clean-up on finished clips (CPU): one fixed map per clip, taken from its first frame, applied to all 25
frames (no flicker, optical flow unchanged). Modes: auto = luma percentile stretch 1..99.5 (hold_enh.py g_auto),
auto_soft = the same at half strength, clahe = CLAHE on L at 0.5 mix (per frame, fixed settings).
Usage: python levels_clips.py --src outputs/s24/inf --out outputs/s24/inf_auto --mode auto [--ids F] [--cams ...]"""
import argparse, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esrgan_test import read_mp4  # noqa: E402
from hold_enh import clahe, dehaze, satcon, unsharp, gamma, nlm  # noqa: E402
from warp_gv3_single import encode  # noqa: E402


def lut_auto(first, strength=1.0, lo=1.0, hi=99.5):
    a, b = np.percentile(cv2.cvtColor(first, cv2.COLOR_RGB2GRAY), [lo, hi])
    a, b = a * strength, 255 - (255 - b) * strength
    return np.clip((np.arange(256, dtype=np.float32) - a) * 255.0 / max(b - a, 1), 0, 255).astype(np.uint8)


def one(args):
    src, dst, mode, crf = args
    if dst.exists():
        return 0
    fr = [np.ascontiguousarray(f) for f in read_mp4(src)]
    if mode in ("auto", "auto_soft"):
        lut = lut_auto(fr[0], 1.0 if mode == "auto" else 0.5)
        fr = [lut[f] for f in fr]
    elif mode == "clahe":
        fr = [clahe(f) for f in fr]
    elif mode == "clahe100":
        fr = [clahe(f, 2.0, 1.0) for f in fr]
    elif mode == "auto_clahe":
        lut = lut_auto(fr[0])
        fr = [clahe(lut[f]) for f in fr]
    elif mode == "soft_clahe":
        lut = lut_auto(fr[0], 0.5)
        fr = [clahe(lut[f]) for f in fr]
    elif mode == "auto_wide":
        lut = lut_auto(fr[0], 1.0, 0.2, 99.9)
        fr = [lut[f] for f in fr]
    elif mode == "clahe3":
        fr = [clahe(f, 3.0, 0.7) for f in fr]
    elif mode == "auto2":
        lut = lut_auto(fr[0], 1.0, 2.0, 98.0)
        fr = [lut[f] for f in fr]
    elif mode == "auto_sat":
        lut = lut_auto(fr[0])
        fr = [satcon(lut[f], 1.2, 1.0) for f in fr]
    elif mode == "auto_sh":
        lut = lut_auto(fr[0])
        fr = [unsharp(lut[f], 0.3) for f in fr]
    elif mode == "gam_auto":
        lut = lut_auto(gamma(fr[0], 0.9))
        fr = [lut[gamma(f, 0.9)] for f in fr]
    elif mode == "clahe_sat":
        fr = [satcon(clahe(f), 1.2, 1.04) for f in fr]
    elif mode == "dehaze_auto":
        d0 = dehaze(fr[0]); lut = lut_auto(d0)
        fr = [lut[dehaze(f)] for f in fr]
    elif mode == "nlm":
        fr = [nlm(f) for f in fr]
    elif mode == "nlm_soft":
        fr = [nlm(f) for f in fr]; lut = lut_auto(fr[0], 0.5)
        fr = [lut[f] for f in fr]
    elif mode == "nlm_clahe":
        fr = [clahe(nlm(f)) for f in fr]
    elif mode == "blur":
        fr = [cv2.GaussianBlur(f, (0, 0), 0.8) for f in fr]
    elif mode == "soft25":
        lut = lut_auto(fr[0], 0.25)
        fr = [lut[f] for f in fr]
    elif mode == "sat":
        fr = [satcon(f) for f in fr]
    elif mode == "dehaze":
        fr = [dehaze(f) for f in fr]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.mp4")
    encode(fr, tmp, crf, "medium")
    tmp.rename(dst)
    return 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", default="auto")
    ap.add_argument("--ids")
    ap.add_argument("--cams", nargs="+")
    ap.add_argument("--clips-file", help="CSV sid,cam[,...]: only these clips")
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()
    only = set(open(a.ids).read().split()) if a.ids else None
    clips = {tuple(l.strip().split(",")[:2]) for l in open(a.clips_file) if l.strip()} if a.clips_file else None
    jobs = [(p, a.out / p.parent.name / p.name, a.mode, a.crf) for p in sorted(a.src.glob("*/*.mp4"))
            if ".tmp" not in p.name and (only is None or p.parent.name in only) and (a.cams is None or p.stem in a.cams)
            and (clips is None or (p.parent.name, p.stem) in clips)]
    with ThreadPoolExecutor(8) as ex:
        n = sum(ex.map(one, jobs))
    print(f"LEVELS DONE {n} of {len(jobs)} clips ({a.mode})")


if __name__ == "__main__":
    main()
