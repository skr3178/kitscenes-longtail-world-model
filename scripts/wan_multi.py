"""Wan2.2-TI2V-5B image-to-video for many scenes with the pipeline loaded once: plain (30 steps) or FastWan (3-step DMD).

Same recipe as wan_scene.py (896x576, last past frame as the first-frame condition, prompt, 121 frames -> 25 kept,
876x568 @ 5 fps). Modes:
  plain : models/Wan2.2-TI2V-5B-Diffusers, default scheduler, --steps 30, --guidance 5.0
  fast  : same pipeline with the transformer from models/FastWan2.2-TI2V-5B; DMD sampling as in FastVideo
          (predict the clean latent, re-noise to the next level): sigmas 1.0, 0.757, 0.522 -> 0, no guidance (1.0).
Writes <out>/<sid>/<camera>.mp4 and <out>/run.json. Skips clips that already exist.

Usage: python wan_multi.py --parquet P --sids 0000106 0000147 ... --mode fast [--cameras front] --out DIR
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from bench_wan import CONFIGS, GEN_H, GEN_W, NEG, ROOT
from video_io import OUT_H, OUT_W, check_mp4, write_mp4
from wan_scene import load_row

CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
DMD_SIGMAS = [1.0, 0.757, 0.522]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--sids", nargs="+", required=True)
    ap.add_argument("--mode", choices=["plain", "fast"], required=True)
    ap.add_argument("--cameras", nargs="+", default=["front"], choices=CAMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default=f"{GEN_W}x{GEN_H}", help="generation WxH, multiples of 32 (default 896x576)")
    ap.add_argument("--prompt-extra", default="", help="appended to the prompt, e.g. quality words")
    a = ap.parse_args()
    gw, gh = map(int, a.size.lower().split("x"))
    steps = a.steps or (30 if a.mode == "plain" else len(DMD_SIGMAS))
    guidance = a.guidance if a.guidance is not None else (5.0 if a.mode == "plain" else 1.0)

    from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler, WanImageToVideoPipeline, WanTransformer3DModel

    base = ROOT / "models/Wan2.2-TI2V-5B-Diffusers"
    vae = AutoencoderKLWan.from_pretrained(base, subfolder="vae", torch_dtype=torch.float32)
    kw = {}
    if a.mode == "fast":
        kw["transformer"] = WanTransformer3DModel.from_pretrained(ROOT / "models/FastWan2.2-TI2V-5B", subfolder="transformer",
                                                                  torch_dtype=torch.bfloat16)

        class DMDScheduler(FlowMatchEulerDiscreteScheduler):
            def set_timesteps(self, num_inference_steps=None, device=None, **_):
                super().set_timesteps(sigmas=DMD_SIGMAS, device=device)

        kw["scheduler"] = DMDScheduler(shift=1.0, stochastic_sampling=True)
    pipe = WanImageToVideoPipeline.from_pretrained(base, vae=vae, torch_dtype=torch.bfloat16, **kw)
    pipe.enable_model_cpu_offload()
    cfg = CONFIGS["full121"]
    out = Path(a.out)
    log = {"size": a.size, "prompt_extra": a.prompt_extra, "mode": a.mode, "steps": steps, "guidance": guidance, "seed": a.seed, "clips": []}
    for sid in a.sids:
        row = load_row(a.parquet, sid, a.cameras)
        for cam in a.cameras:
            target = out / sid / f"{cam}.mp4"
            if target.exists():
                print("exists", target, flush=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            img = Image.open(io.BytesIO(row[f"frames_camera_{cam}"][-1]["bytes"])).convert("RGB")
            prompt = (f"Realistic dashcam footage from the {cam.replace('_', ' ')} camera of a car driving on a public road. "
                      f"Driving instruction: {row['driving_instruction']}. Smooth natural ego motion, sharp details, real-world video."
                      + (" " + a.prompt_extra if a.prompt_extra else ""))
            torch.manual_seed(a.seed)          # re-noising in DMD mode draws from the global generator
            t0 = time.perf_counter()
            frames = pipe(
                image=img.resize((gw, gh), Image.LANCZOS), prompt=prompt, negative_prompt=NEG,
                height=gh, width=gw, num_frames=cfg["num_frames"], guidance_scale=guidance,
                num_inference_steps=steps, generator=torch.Generator("cpu").manual_seed(a.seed), output_type="np",
            ).frames[0]
            frames = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
            picked = [np.asarray(Image.fromarray(frames[i]).resize((OUT_W, OUT_H), Image.LANCZOS)) for i in cfg["pick"]]
            tmp = target.with_name(target.stem + ".tmp.mp4")
            write_mp4(picked, tmp)
            tmp.rename(target)
            _, problems = check_mp4(target)
            dt = time.perf_counter() - t0
            log["clips"].append({"sid": sid, "camera": cam, "seconds": round(dt, 1), "format_problems": problems})
            print(f"{a.mode} {sid} {cam}: {dt:.0f} s, problems {problems}", flush=True)
            (out / "run.json").write_text(json.dumps(log, indent=1))
    print("WAN MULTI DONE", flush=True)


if __name__ == "__main__":
    main()
