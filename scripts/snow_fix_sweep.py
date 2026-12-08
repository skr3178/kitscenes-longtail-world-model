"""4 Dec: wide clean-up sweep on the held frame of the two snow rear_right clips still under the bar (0000055, 0000138;
fogged lens). Static probe clips (25x the frame) -> outputs/snowfix/<variant>/<sid>/rear_right.mp4; rate, then build the winner
with motion. Usage: python snow_fix_sweep.py [--round 1]"""
import argparse, sys, itertools
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esrgan_test import enhance, load, read_mp4  # noqa: E402
from warp_gv3_single import encode  # noqa: E402
from hold_enh import unsharp, clahe, autolevel, satcon, gamma, dehaze, nlm  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
CLIPS = [("0000055", "rear_right"), ("0000138", "rear_right")]
ap = argparse.ArgumentParser(); ap.add_argument("--out", type=Path, default=ROOT / "outputs/snowfix"); a = ap.parse_args()
gv3 = load("gv3"); x4p = load("x4p")
G = lambda x: enhance(gv3, [np.ascontiguousarray(x)], False)[0]
X4 = lambda x: enhance(x4p, [np.ascontiguousarray(x)], False)[0]


def chlevel(x, lo=1.0, hi=99.5):
    out = np.empty_like(x)
    for c in range(3):
        p, q = np.percentile(x[..., c], [lo, hi])
        out[..., c] = np.clip((x[..., c].astype(np.float32) - p) * 255.0 / max(q - p, 1), 0, 255)
    return out


def bilat(x, d=7, sc=30, ss=5):
    return cv2.bilateralFilter(x, d, sc, ss)


V = {}
V["g"] = lambda x: G(x)
for lo, hi in itertools.product([0.5, 1, 2, 5], [99.9, 99.5, 98, 95]):
    V[f"g_al{lo}_{hi}"] = lambda x, lo=lo, hi=hi: autolevel(G(x), lo, hi)
for cl, mx in itertools.product([2, 3, 4, 6], [0.5, 1.0]):
    V[f"g_al_cl{cl}m{mx}"] = lambda x, cl=cl, mx=mx: clahe(autolevel(G(x)), cl, mx)
    V[f"g_cl{cl}m{mx}"] = lambda x, cl=cl, mx=mx: clahe(G(x), cl, mx)
for w in [0.4, 0.6, 0.8, 0.95]:
    V[f"g_dh{w}"] = lambda x, w=w: dehaze(G(x), w)
    V[f"g_dh{w}_al"] = lambda x, w=w: autolevel(dehaze(G(x), w))
    V[f"dh{w}_g_al"] = lambda x, w=w: autolevel(G(dehaze(x, w)))
for s, c in itertools.product([1.2, 1.5, 2.0], [1.0, 1.1]):
    V[f"g_al_sat{s}c{c}"] = lambda x, s=s, c=c: satcon(autolevel(G(x)), s, c)
for am, sg in itertools.product([0.3, 0.6, 1.0], [1, 3, 10, 30]):
    V[f"g_al_us{am}s{sg}"] = lambda x, am=am, sg=sg: unsharp(autolevel(G(x)), am, sg)
for g_ in [0.7, 0.8, 0.9, 1.1, 1.2, 1.4]:
    V[f"g_al_gam{g_}"] = lambda x, g_=g_: gamma(autolevel(G(x)), g_)
V["g_chl"] = lambda x: chlevel(G(x)); V["g_chl2_98"] = lambda x: chlevel(G(x), 2, 98)
V["g_chl_cl2"] = lambda x: clahe(chlevel(G(x)), 2, 0.5)
V["al_g"] = lambda x: G(autolevel(x)); V["al_g_al"] = lambda x: autolevel(G(autolevel(x)))
V["al_cl_g"] = lambda x: G(clahe(autolevel(x), 2, 0.5)); V["al_gg"] = lambda x: G(G(autolevel(x)))
V["chl_g"] = lambda x: G(chlevel(x)); V["al2_98_g"] = lambda x: G(autolevel(x, 2, 98))
V["al_nlm_g"] = lambda x: G(nlm(autolevel(x), 5)); V["al_nlm8_g"] = lambda x: G(nlm(autolevel(x), 8))
for h in [3, 5, 8]:
    V[f"g_al_nlm{h}"] = lambda x, h=h: nlm(autolevel(G(x)), h)
V["g_al_bil"] = lambda x: bilat(autolevel(G(x))); V["al_bil_g"] = lambda x: G(bilat(autolevel(x)))
V["al_x4"] = lambda x: X4(autolevel(x)); V["x4_al"] = lambda x: autolevel(X4(x)); V["al_x4_g"] = lambda x: G(X4(autolevel(x)))
V["raw_al"] = lambda x: autolevel(x); V["raw_al_us"] = lambda x: unsharp(autolevel(x), 0.5, 1.0)
n = 0
for s, c in CLIPS:
    src = np.ascontiguousarray(read_mp4(ROOT / f"outputs/ref400/hold/{s}/{c}.mp4")[0])
    for v, f in V.items():
        dst = a.out / v / s / f"{c}.mp4"
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp.mp4")
        img = f(src)
        assert img.shape == src.shape, (v, img.shape)
        encode([img] * 25, tmp, 18, "medium"); tmp.rename(dst); n += 1
print(f"SNOWFIX DONE {n} clips, {len(V)} variants")
