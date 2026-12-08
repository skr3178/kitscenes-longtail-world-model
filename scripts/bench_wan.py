"""Benchmark Wan2.2-TI2V-5B image-to-video on this GPU for the KITScenes World Modeling challenge.

For each config: condition on the last past frame of one camera, generate, pick 25 frames covering
0.2-5.0 s, resize to 876x568, write H.264 @ 5 fps, validate, and record timing + peak GPU memory.

Configs (generation at 896x576 = multiple of 32, closest to the 876x568 aspect ratio):
  short29 : 29 frames at the model's native 24 fps -> keep the last 25 (cheap; motion ~5x too slow)
  full121 : 121 frames = 5.0 s at 24 fps -> subsample frames round(4.8*k), k=1..25 (t = 0.2..5.0 s)

Usage: .venv/bin/python scripts/bench_wan.py [--configs short29 full121] [--steps 50]
"""
import argparse
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from video_io import OUT_H, OUT_W, check_mp4, write_mp4

ROOT = Path(__file__).resolve().parents[1]
GEN_W, GEN_H = 896, 576
CONFIGS = {
    "short29": dict(num_frames=29, pick=list(range(4, 29))),
    "full121": dict(num_frames=121, pick=[round(4.8 * k) for k in range(1, 26)]),
}
# Wan's default negative prompt (from the official repo)
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
       "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


def load_scenario(parquet, row, camera):
    col = f"frames_camera_{camera}"
    pf, first = pq.ParquetFile(parquet), 0          # read only the row group holding `row` (test split is 34 GB)
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        if row < first + n:
            break
        first += n
    r = pf.read_row_group(g, columns=["scenario_id", "driving_instruction", col]).slice(row - first, 1).to_pylist()[0]
    img = Image.open(io.BytesIO(r[col][-1]["bytes"])).convert("RGB")
    return r["scenario_id"], r["driving_instruction"], img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models/Wan2.2-TI2V-5B-Diffusers"))
    ap.add_argument("--parquet", default=str(ROOT / "data/KITScenes-LongTail/data/train_few_shot-00001-of-00002.parquet"))
    ap.add_argument("--row", type=int, default=0)
    ap.add_argument("--camera", default="front")
    ap.add_argument("--configs", nargs="+", default=["short29", "full121"], choices=list(CONFIGS))
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--out", default=str(ROOT / "outputs/bench"))
    args = ap.parse_args()

    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline

    sid, instruction, img = load_scenario(args.parquet, args.row, args.camera)
    cam_name = args.camera.replace("_", " ")
    prompt = (f"Realistic dashcam footage from the {cam_name} camera of a car driving on a public road. "
              f"Driving instruction: {instruction}. Smooth natural ego motion, sharp details, real-world video.")
    print(f"scenario {sid} | camera {args.camera} | input {img.size} | instruction: {instruction}")

    t0 = time.perf_counter()
    vae = AutoencoderKLWan.from_pretrained(args.model, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanImageToVideoPipeline.from_pretrained(args.model, vae=vae, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload()
    load_s = time.perf_counter() - t0
    print(f"pipeline loaded in {load_s:.1f} s (model CPU offload on)")

    cond = img.resize((GEN_W, GEN_H), Image.LANCZOS)
    results = {"scenario": sid, "camera": args.camera, "gpu": torch.cuda.get_device_name(0),
               "gen_size": [GEN_W, GEN_H], "steps": args.steps, "guidance": args.guidance,
               "load_s": round(load_s, 1), "configs": {}}

    for name in args.configs:
        cfg = CONFIGS[name]
        stamps = []

        def on_step(_pipe, i, t, kw):
            torch.cuda.synchronize()
            stamps.append(time.perf_counter())
            return kw

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        frames = pipe(
            image=cond, prompt=prompt, negative_prompt=NEG, height=GEN_H, width=GEN_W,
            num_frames=cfg["num_frames"], guidance_scale=args.guidance, num_inference_steps=args.steps,
            generator=torch.Generator("cpu").manual_seed(0), callback_on_step_end=on_step, output_type="np",
        ).frames[0]
        torch.cuda.synchronize()
        t_end = time.perf_counter()

        step_s = statistics.median(np.diff(stamps)) if len(stamps) > 2 else float("nan")
        pre_s = stamps[0] - t_start - step_s           # prompt/image encoding + offload moves
        decode_s = t_end - stamps[-1]                  # VAE decode + postprocess
        total_s = t_end - t_start
        peak_alloc = torch.cuda.max_memory_allocated() / 2**30
        peak_res = torch.cuda.max_memory_reserved() / 2**30

        frames = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
        picked = [np.asarray(Image.fromarray(frames[i]).resize((OUT_W, OUT_H), Image.LANCZOS)) for i in cfg["pick"]]
        mp4 = write_mp4(picked, Path(args.out) / name / sid / f"{args.camera}.mp4")
        info, problems = check_mp4(mp4)

        def clip_s(n_steps):
            return pre_s + decode_s + n_steps * step_s

        r = {
            "generated_frames": int(frames.shape[0]), "total_s": round(total_s, 1), "per_step_s": round(step_s, 3),
            "encode_s": round(pre_s, 1), "decode_s": round(decode_s, 1),
            "peak_alloc_gib": round(peak_alloc, 2), "peak_reserved_gib": round(peak_res, 2),
            "video": str(mp4), "format_problems": problems, "probe": info,
            "projected_clip_s": {s: round(clip_s(s), 1) for s in (50, 30, 20)},
            "projected_hours_400_clips": {s: round(400 * clip_s(s) / 3600, 1) for s in (50, 30, 20)},
            "projected_hours_2400_clips": {s: round(2400 * clip_s(s) / 3600, 1) for s in (50, 30, 20)},
        }
        results["configs"][name] = r
        print(json.dumps({name: r}, indent=1))

    out_json = Path(args.out) / "bench_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"results -> {out_json}")


if __name__ == "__main__":
    main()
