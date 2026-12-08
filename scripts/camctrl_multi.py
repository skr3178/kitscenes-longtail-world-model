"""Camera-path Wan2.2 for MANY scenes, model loaded once (copy of camctrl_scene.py + --sids, --size, --prompt-extra, skip existing).

Poses: <poses>/<sid>/<cam>.txt (make_camera_poses.py --traj-jsonl). Output <out>/seed<k>/<sid>/<cam>.mp4.

Same recipe as wan_scene.py where it applies: last past frame as start image, 896x576, 121 frames at 24 fps,
30 steps, guidance 5.0, seed 0, same prompt and negative prompt; keep frames round(4.8k), k=1..25, 876x568 @ 5 fps.
Camera path: <poses>/<cam>.txt from make_camera_poses.py. TeaCache off (comparability).

Usage: python camctrl_scene.py --parquet VAL.parquet --sid 0000903 --poses DIR --cameras front rear_left --out DIR
"""
import argparse
import io
import json
import sys
import time
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(os.environ.get("KITSCENES_ROOT", Path(__file__).resolve().parents[1]))
VXF = ROOT / "third_party/VideoX-Fun"
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(1, str(VXF))
sys.path.insert(2, str(ROOT / "scripts/camctrl_compat/pylib"))  # func_timeout, librosa, lazy_loader (not in .venv)

from diffusers import FlowMatchEulerDiscreteScheduler  # noqa: E402
from videox_fun.data import process_pose_file  # noqa: E402
from videox_fun.models import (AutoencoderKLWan3_8, AutoTokenizer, Wan2_2Transformer3DModel,  # noqa: E402
                               WanT5EncoderModel)
from videox_fun.pipeline import Wan2_2FunControlPipeline  # noqa: E402
from videox_fun.utils import apply_gpu_memory_mode, filter_kwargs, get_image_to_video_latent  # noqa: E402

from bench_wan import NEG  # noqa: E402
from video_io import OUT_H, OUT_W, check_mp4, write_mp4  # noqa: E402
from warp_render import SRC_H, SRC_W  # noqa: E402
from wan_scene import load_row  # noqa: E402

MODEL = ROOT / "models/Wan2.2-Fun-5B-Control-Camera"
GEN_W, GEN_H, N_FRAMES = 896, 576, 121
PICK = [round(4.8 * k) for k in range(1, 26)]


def build(dtype=torch.bfloat16):
    cfg = OmegaConf.load(VXF / "config/wan2.2/wan_civitai_5b.yaml")
    tk = cfg["transformer_additional_kwargs"]
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        str(MODEL / tk.get("transformer_low_noise_model_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(tk), torch_dtype=dtype)
    vae = AutoencoderKLWan3_8.from_pretrained(str(MODEL / cfg["vae_kwargs"]["vae_subpath"]),
                                              additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(dtype)
    tok = AutoTokenizer.from_pretrained(str(MODEL / cfg["text_encoder_kwargs"]["tokenizer_subpath"]))
    te = WanT5EncoderModel.from_pretrained(str(MODEL / cfg["text_encoder_kwargs"]["text_encoder_subpath"]),
                                           additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
                                           low_cpu_mem_usage=True, torch_dtype=dtype).eval()
    sched = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,
                                                            OmegaConf.to_container(cfg["scheduler_kwargs"])))
    pipe = Wan2_2FunControlPipeline(transformer=transformer, transformer_2=None, vae=vae, tokenizer=tok,
                                    text_encoder=te, scheduler=sched)
    apply_gpu_memory_mode(pipe, "model_cpu_offload", torch.device("cuda"), dtype)
    return pipe, vae, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--sids", nargs="+", required=True)
    ap.add_argument("--poses", required=True)
    ap.add_argument("--cameras", nargs="+", default=["front"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", default="896x576")
    ap.add_argument("--prompt-extra", default="")
    ap.add_argument("--teacache", type=float, default=0.0, help="TeaCache threshold (0 = off; VideoX-Fun example uses 0.10)")
    ap.add_argument("--pause-file", default="", help="stop cleanly before the next clip when this file exists")
    a = ap.parse_args()
    gw, gh = map(int, a.size.lower().split("x"))
    out = Path(a.out)
    t0 = time.time()
    pipe, vae, cfg = build()
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    if a.teacache > 0:
        from videox_fun.models.cache_utils import get_teacache_coefficients
        pipe.transformer.enable_teacache(get_teacache_coefficients(str(MODEL)), a.steps, a.teacache,
                                         num_skip_start_steps=5, offload=False)
        print(f"TeaCache on, threshold {a.teacache}, first 5 steps uncached", flush=True)
    log = {"teacache": a.teacache, "steps": a.steps, "guidance": a.guidance, "seed": a.seed, "size": a.size, "prompt_extra": a.prompt_extra,
           "poses": a.poses, "clips": []}
    for sid, cam in [(s, c) for s in a.sids for c in a.cameras]:
        if a.pause_file and Path(a.pause_file).exists():
            print(f"PAUSE file {a.pause_file} found: stopping before {sid} {cam}", flush=True)
            break
        row = load_row(a.parquet, sid, [cam])
        instr = row["driving_instruction"]
        dst = out / f"seed{a.seed}" / sid / f"{cam}.mp4"
        if dst.exists():
            print("exists", dst, flush=True)
            continue
        start = out / "start" / f"{sid}_{cam}.png"
        start.parent.mkdir(parents=True, exist_ok=True)
        Image.open(io.BytesIO(row[f"frames_camera_{cam}"][-1]["bytes"])).convert("RGB").resize(
            (gw, gh), Image.LANCZOS).save(start)
        prompt = (f"Realistic dashcam footage from the {cam.replace('_', ' ')} camera of a car driving on a public road. "
                  f"Driving instruction: {instr}. Smooth natural ego motion, sharp details, real-world video."
                  + (" " + a.prompt_extra if a.prompt_extra else ""))
        t1 = time.time()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            video, mask, _ = get_image_to_video_latent(str(start), None, video_length=N_FRAMES,
                                                       sample_size=[gh, gw])
            camv = process_pose_file(str(Path(a.poses) / sid / f"{cam}.txt"), gw, gh,
                                     original_pose_width=SRC_W, original_pose_height=SRC_H)
            camv = camv[:N_FRAMES].permute([3, 0, 1, 2]).unsqueeze(0)
            sample = pipe(prompt, num_frames=N_FRAMES, negative_prompt=NEG, height=gh, width=gw,
                          generator=torch.Generator(device="cuda").manual_seed(a.seed),
                          guidance_scale=a.guidance, num_inference_steps=a.steps,
                          video=video, mask_video=mask, control_video=None, control_camera_video=camv,
                          ref_image=None, boundary=cfg["transformer_additional_kwargs"].get("boundary", 0.875),
                          shift=5).videos  # [1, C, F, H, W] in 0..1
        v = sample[0].permute(1, 2, 3, 0).float().clamp(0, 1).numpy()
        frames = [np.asarray(Image.fromarray((v[i] * 255).round().astype(np.uint8)).resize((OUT_W, OUT_H), Image.LANCZOS))
                  for i in PICK]
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.mp4")
        write_mp4(frames, tmp)
        tmp.rename(dst)
        probs = check_mp4(dst)
        sec = time.time() - t1
        log["clips"].append({"sid": sid, "camera": cam, "seconds": round(sec, 1), "video": str(dst), "frames_generated": int(v.shape[0]),
                             "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "format_problems": probs})
        print(f"{sid} {cam}: {sec:.0f} s, {v.shape[0]} frames generated, peak {log['clips'][-1]['peak_gpu_gib']} GiB, "
              f"format {probs or 'OK'} -> {dst}", flush=True)
        (out / "run.json").write_text(json.dumps(log, indent=1))
    print(f"CAMCTRL DONE {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
