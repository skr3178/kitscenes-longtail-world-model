"""Difix (difix_ref, one step) clean-up of side-camera warp clips, reference = real last frame; optional gv3 afterwards.
Loads the model once. --rated-only processes frames 0, 5, 10, 15, 20 only (the frames the rater reads): a fast PQ sample,
NOT for a submission (the other frames stay as in the input).

Usage: python difix_sides.py --ids F --src outputs/sub2/sides --out outputs/s24/difix [--gv3] [--rated-only] [--cams ...]
"""
import argparse
import sys
import time
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image

P = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P / "third_party/Difix3D/src"))
sys.path.insert(0, str(P / "scripts"))
sys.path[:0] = [str(P / "scripts/difix_compat"), str(P / "scripts/difix_compat/pylib")]
from pipeline_difix import DifixPipeline  # noqa: E402
import difix_unet  # noqa: E402
import difix_vae  # noqa: E402
from esrgan_test import enhance, load  # noqa: E402
from warp_gv3_single import encode  # noqa: E402

SIDE = ["front_left", "front_right", "rear", "rear_left", "rear_right"]
W, H = 1024, 576


def frames(path):
    c = av.open(str(path))
    out = [f.to_image() for f in c.decode(video=0)]
    c.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=P / "outputs/ref400/hold")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cams", nargs="+", default=SIDE)
    ap.add_argument("--gv3", action="store_true")
    ap.add_argument("--rated-only", action="store_true")
    ap.add_argument("--gop", type=int, default=0)
    ap.add_argument("--timestep", type=int, default=199)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--clips-file", help="CSV sid,cam[,...]: only these clips")
    a = ap.parse_args()
    ids = [l.split()[0] for l in open(a.ids) if l.strip()]
    clips = {tuple(l.strip().split(",")[:2]) for l in open(a.clips_file) if l.strip()} if a.clips_file else None
    m = str(P / "models/difix_ref")
    from diffusers import DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    pipe = DifixPipeline(
        vae=difix_vae.AutoencoderKL.from_pretrained(m, subfolder="vae"),
        unet=difix_unet.UNet2DConditionModel.from_pretrained(m, subfolder="unet"),
        text_encoder=CLIPTextModel.from_pretrained(m, subfolder="text_encoder"),
        tokenizer=CLIPTokenizer.from_pretrained(m, subfolder="tokenizer"),
        scheduler=DDPMScheduler.from_pretrained(m, subfolder="scheduler"),
        safety_checker=None, feature_extractor=None, image_encoder=None, requires_safety_checker=False)
    pipe.to("cuda", torch.float16) if a.fp16 else pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    net = load("gv3") if a.gv3 else None
    t0, n = time.time(), 0
    for sid in ids:
        for cam in a.cams:
            dst = a.out / sid / f"{cam}.mp4"
            if dst.exists() or (clips is not None and (sid, cam) not in clips):
                continue
            src = frames(a.src / sid / f"{cam}.mp4")
            ref = frames(a.ref / sid / f"{cam}.mp4")[0].resize((W, H), Image.BICUBIC)
            w0, h0 = src[0].size
            out = []
            for k, im in enumerate(src):
                if a.rated_only and k % 5:
                    out.append(np.asarray(im.convert("RGB")))
                    continue
                with torch.no_grad():
                    r = pipe("remove degradation", image=im.resize((W, H), Image.BICUBIC), ref_image=ref,
                             num_inference_steps=1, timesteps=[a.timestep], guidance_scale=0.0).images[0]
                out.append(np.asarray(r.resize((w0, h0), Image.LANCZOS).convert("RGB")))
                n += 1
            if net is not None:
                out = enhance(net, out, False)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.stem + ".tmp.mp4")
            encode(out, tmp, 18, "medium", a.gop)
            tmp.rename(dst)
        print(f"{sid} done, {time.time() - t0:.0f} s, {(time.time() - t0) / max(n, 1):.2f} s/difix frame", flush=True)
    print("DIFIX SIDES DONE", flush=True)


if __name__ == "__main__":
    main()
