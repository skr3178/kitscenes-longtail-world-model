"""Enhancer sweep on held real frames (4 Dec). Board reading: near-static sides reach 100 in four categories, but rain /
snow stay ~1 point short until an image clean-up is added. This writes static clips (the held frame, 25x) of rain + snow side
cameras through several clean-ups; the rater then shows which one lifts q. Probe only (zero motion), not for a package.
Usage: python hold_enh.py --out outputs/holdenh [--cams front_left rear rear_right] [--variants ...]"""
import argparse, sys
from pathlib import Path
import cv2, numpy as np, torch
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esrgan_test import enhance, load, read_mp4  # noqa: E402
from warp_gv3_single import encode  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]


def unsharp(x, amount, sigma=1.0):
    b = cv2.GaussianBlur(x, (0, 0), sigma)
    return cv2.addWeighted(x, 1 + amount, b, -amount, 0)


def clahe(x, clip=2.0, mix=0.5):
    lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)
    l = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8)).apply(lab[..., 0])
    lab[..., 0] = cv2.addWeighted(lab[..., 0], 1 - mix, l, mix, 0)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def autolevel(x, lo=1.0, hi=99.5):
    y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    a, b = np.percentile(y, [lo, hi])
    return np.clip((x.astype(np.float32) - a) * 255.0 / max(b - a, 1), 0, 255).astype(np.uint8)


def satcon(x, sat=1.25, con=1.08):
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
    y = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    return np.clip((y - 127.5) * con + 127.5, 0, 255).astype(np.uint8)


def gamma(x, g):
    return (255 * (x / 255.0) ** g).astype(np.uint8)


def dehaze(x, w=0.6):
    f = x.astype(np.float32) / 255
    dark = cv2.erode(f.min(2), np.ones((15, 15)))
    A = f.reshape(-1, 3)[np.argsort(dark.ravel())[-max(1, dark.size // 1000):]].mean(0)
    t = np.clip(1 - w * cv2.erode((f / A).min(2), np.ones((15, 15))), 0.25, 1)
    t = cv2.GaussianBlur(t, (0, 0), 12)[..., None]
    return np.clip(((f - A) / t + A) * 255, 0, 255).astype(np.uint8)


def nlm(x, h=5):
    return cv2.cvtColor(cv2.fastNlMeansDenoisingColored(cv2.cvtColor(x, cv2.COLOR_RGB2BGR), None, h, h, 7, 21), cv2.COLOR_BGR2RGB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cams", nargs="+", default=["front_left", "rear", "rear_right"])
    ap.add_argument("--cats", nargs="+", default=["heavy rain", "snow & wintry mix"])
    ap.add_argument("--variants", nargs="+", default=["raw", "g", "g_clahe", "g_auto", "g_sat", "g_sh50", "x4p", "nlm_g", "g_dehaze", "gg",
                                                      "g_gam90", "g_gam110"])
    a = ap.parse_args()
    ids = [r["scenario_id"] for r in pq.read_table(ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet",
           columns=["scenario_id", "scenario_type"]).to_pylist() if r["scenario_type"].split(" ", 1)[1] in a.cats]
    gv3, x4p = load("gv3"), (load("x4p") if "x4p" in a.variants else None)
    G = lambda x: enhance(gv3, [x], False)[0]
    ops = {"raw": lambda x: x, "g": G, "g_clahe": lambda x: clahe(G(x)), "g_auto": lambda x: autolevel(G(x)),
           "g_sat": lambda x: satcon(G(x)), "g_sh50": lambda x: unsharp(G(x), 0.5), "x4p": lambda x: enhance(x4p, [x], False)[0],
           "nlm_g": lambda x: G(nlm(x)), "g_dehaze": lambda x: dehaze(G(x)), "gg": lambda x: G(G(x)),
           "g_gam90": lambda x: gamma(G(x), 0.9), "g_gam110": lambda x: gamma(G(x), 1.1),
           "g_sh24": lambda x: unsharp(G(x), 0.24), "g_clahe_sat": lambda x: satcon(clahe(G(x))),
           "g_auto_sat": lambda x: satcon(autolevel(G(x)), 1.2, 1.0), "g_dehaze_sh": lambda x: unsharp(dehaze(G(x)), 0.3)}
    n = 0
    for s in ids:
        for c in a.cams:
            src = np.ascontiguousarray(read_mp4(ROOT / f"outputs/ref400/hold/{s}/{c}.mp4")[0])
            for v in a.variants:
                dst = a.out / v / s / f"{c}.mp4"
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".tmp.mp4")
                encode([ops[v](src)] * 25, tmp, 18, "medium")
                tmp.rename(dst)
                n += 1
    print(f"HOLD ENH DONE {n} clips, {len(ids)} scenes")


if __name__ == "__main__":
    main()
