"""Wan2.2-TI2V-5B image-to-video for one scene: any cameras, any seeds, pipeline loaded once.

Same recipe as bench_wan.py (896x576, last past frame as the first-frame condition, 25 frames kept, 876x568 @ 5 fps).
Writes <out>/seed<k>/<scenario_id>/<camera>.mp4 and <out>/run.json. Skips clips that already exist.

Usage: python wan_scene.py --parquet P --sid 0000903 [--cameras front rear ...] [--seeds 0 1 2] [--config full121]
                           [--steps 30] [--out outputs/wan_scene]
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from bench_wan import CONFIGS, GEN_H, GEN_W, NEG, ROOT
from video_io import OUT_H, OUT_W, check_mp4, write_mp4

CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")


def load_row(parquet, sid, cameras):
    pf = pq.ParquetFile(parquet)
    for g in range(pf.num_row_groups):
        ids = pf.read_row_group(g, columns=["scenario_id"]).column("scenario_id").to_pylist()
        if sid in ids:
            cols = ["scenario_id", "driving_instruction"] + [f"frames_camera_{c}" for c in cameras]
            return pf.read_row_group(g, columns=cols).slice(ids.index(sid), 1).to_pylist()[0]
    raise SystemExit(f"scenario {sid} not in {parquet}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/Wan2.2-TI2V-5B-Diffusers"))
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--sid", required=True)
    ap.add_argument("--cameras", nargs="+", default=list(CAMS), choices=CAMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--config", default="full121", choices=list(CONFIGS))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--out", default=str(ROOT / "outputs/wan_scene"))
    args = ap.parse_args()

    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    row = load_row(args.parquet, args.sid, args.cameras)
    instruction = row["driving_instruction"]
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    cfg = CONFIGS[args.config]
    out = Path(args.out)
    log = {"scenario": args.sid, "instruction": instruction, "config": args.config, "steps": args.steps,
           "guidance": args.guidance, "clips": []}
    for seed in args.seeds:
        for cam in args.cameras:
            target = out / f"seed{seed}" / args.sid / f"{cam}.mp4"
            if target.exists():
                print("exists", target, flush=True)
                continue
            img = Image.open(io.BytesIO(row[f"frames_camera_{cam}"][-1]["bytes"])).convert("RGB")
            prompt = (f"Realistic dashcam footage from the {cam.replace('_', ' ')} camera of a car driving on a public road. "
                      f"Driving instruction: {instruction}. Smooth natural ego motion, sharp details, real-world video.")
            t0 = time.perf_counter()
            frames = pipe(
                image=img.resize((GEN_W, GEN_H), Image.LANCZOS), prompt=prompt, negative_prompt=NEG,
                height=GEN_H, width=GEN_W, num_frames=cfg["num_frames"], guidance_scale=args.guidance,
                num_inference_steps=args.steps, generator=torch.Generator("cpu").manual_seed(seed), output_type="np",
            ).frames[0]
            frames = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
            picked = [np.asarray(Image.fromarray(frames[i]).resize((OUT_W, OUT_H), Image.LANCZOS)) for i in cfg["pick"]]
            tmp = target.with_name(target.stem + ".tmp.mp4")
            write_mp4(picked, tmp)
            tmp.rename(target)
            _, problems = check_mp4(target)
            dt = time.perf_counter() - t0
            log["clips"].append({"seed": seed, "camera": cam, "seconds": round(dt, 1), "video": str(target),
                                 "format_problems": problems, "bytes": target.stat().st_size})
            print(f"seed {seed} {cam}: {dt:.0f} s, problems {problems}", flush=True)
            (out / "run.json").write_text(json.dumps(log, indent=1))
    print("WAN SCENE DONE", flush=True)


if __name__ == "__main__":
    main()
