"""Difix (difix_ref) cleanup of depth-render videos, one scene, all six cameras.

Usage: python difix_test.py SCENE IN_ROOT REF_ROOT OUT_ROOT
  IN_ROOT/<scene>/<cam>.mp4  : renders to clean (e.g. outputs/depth_cmp/depth_D10/videos)
  REF_ROOT/<scene>/<cam>.mp4 : frame 0 = real last frame, used as Difix reference (outputs/depth_cmp/hold/videos)
  OUT_ROOT/<scene>/<cam>.mp4 : cleaned video, same size and fps as the input
"""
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
# Patched copies of the model's own unet/vae code for diffusers 0.43, plus a private peft (not in .venv)
sys.path[:0] = [str(P / "scripts/difix_compat"), str(P / "scripts/difix_compat/pylib")]
from pipeline_difix import DifixPipeline  # noqa: E402
from video_io import write_mp4  # noqa: E402
import difix_unet  # noqa: E402
import difix_vae  # noqa: E402

CAMS = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]
W, H = 1024, 576  # Difix native resolution


def frames(path):
    c = av.open(str(path))
    out = [f.to_image() for f in c.decode(video=0)]
    c.close()
    return out


def main():
    scene, in_root, ref_root, out_root = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
    t0 = time.time()
    m = str(P / "models/difix_ref")
    unet, iu = difix_unet.UNet2DConditionModel.from_pretrained(m, subfolder="unet", output_loading_info=True)
    vae, iv = difix_vae.AutoencoderKL.from_pretrained(m, subfolder="vae", output_loading_info=True)
    for name, info in (("unet", iu), ("vae", iv)):
        bad = {k: v for k, v in info.items() if v}
        print(f"{name} loading info: {bad or 'all weights matched'}", flush=True)
        if info.get("missing_keys") or info.get("unexpected_keys"):
            sys.exit(f"{name}: weight mismatch, stopping")
    from diffusers import DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer
    pipe = DifixPipeline(
        vae=vae, unet=unet,
        text_encoder=CLIPTextModel.from_pretrained(m, subfolder="text_encoder"),
        tokenizer=CLIPTokenizer.from_pretrained(m, subfolder="tokenizer"),
        scheduler=DDPMScheduler.from_pretrained(m, subfolder="scheduler"),
        safety_checker=None, feature_extractor=None, image_encoder=None, requires_safety_checker=False)
    pipe.to("cuda")
    pipe.set_progress_bar_config(disable=True)
    print(f"loaded in {time.time() - t0:.1f} s", flush=True)
    for cam in CAMS:
        src = frames(in_root / scene / f"{cam}.mp4")
        ref = frames(ref_root / scene / f"{cam}.mp4")[0].resize((W, H), Image.BICUBIC)
        w0, h0 = src[0].size
        t1 = time.time()
        out = []
        for im in src:
            with torch.no_grad():
                r = pipe("remove degradation", image=im.resize((W, H), Image.BICUBIC), ref_image=ref,
                         num_inference_steps=1, timesteps=[199], guidance_scale=0.0).images[0]
            out.append(np.asarray(r.resize((w0, h0), Image.BICUBIC).convert("RGB")))
        dst = out_root / scene / f"{cam}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        write_mp4(out, dst)
        print(f"{cam}: {len(out)} frames, {(time.time() - t1) / len(out):.2f} s/frame -> {dst}", flush=True)
    print(f"DIFIX DONE {time.time() - t0:.0f} s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


if __name__ == "__main__":
    main()
