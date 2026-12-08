"""4 Dec: levels (optionally + NLM denoise) BEFORE gv3 on the raw Wan front clips, for fronts near the bar.
Every raw candidate of a scene (local 5B seed 0, HF 5B seeds, A14B seeds) -> outputs/sub3/front_pa_<src>/<sid>/front.mp4 (auto)
and front_pan_<src> (auto_nlm). Usage: python front_pre.py --max-ratio 104"""
import argparse, csv, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from esrgan_test import enhance, load, read_mp4  # noqa: E402
from warp_gv3_single import encode  # noqa: E402
ROOT = Path(__file__).resolve().parents[1]
RAW = {"l0": "outputs/front400/cam/seed0", "h0": "outputs/hfrun_fronts1/seed0", "h1": "outputs/hfrun_fronts1/seed1",
       "a0": "outputs/hfrun_a14b_all/seed0", "a1": "outputs/hfrun_a14b_all/seed1", "b0": "outputs/hfrun_a14b_f2/seed0",
       "b1": "outputs/hfrun_a14b_f2/seed1", "t0": "outputs/hfrun_a14b_test/seed0"}
ap = argparse.ArgumentParser(); ap.add_argument("--max-ratio", type=float, default=104); a = ap.parse_args()
sids = [r["sid"] for r in csv.DictReader(open(ROOT / "outputs/sub3/choice.csv")) if r["cam"] == "front" and float(r["ratio"]) < a.max_ratio
        and not r["variant"].startswith("fw")]
net = load("gv3"); n = 0
for s in sids:
    for tag, d in RAW.items():
        src = ROOT / d / s / "front.mp4"
        if not src.exists():
            continue
        fr = None
        for pre in ("pa", "pan"):
            dst = ROOT / f"outputs/sub3/front_{pre}_{tag}/{s}/front.mp4"
            if dst.exists():
                continue
            fr = fr if fr is not None else [np.ascontiguousarray(f) for f in read_mp4(src)]
            lo, hi = np.percentile(cv2.cvtColor(fr[0], cv2.COLOR_RGB2GRAY), [1.0, 99.5])
            lut = np.clip((np.arange(256, dtype=np.float32) - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
            x = [lut[f] for f in fr]
            if pre == "pan":
                x = [cv2.fastNlMeansDenoisingColored(f, None, 5, 5, 7, 21) for f in x]
            out = enhance(net, [np.ascontiguousarray(f) for f in x], False)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp.mp4"); encode(out, tmp, 18, "medium"); tmp.rename(dst); n += 1
print(f"FRONT PRE DONE {n} clips, {len(sids)} scenes", flush=True)
