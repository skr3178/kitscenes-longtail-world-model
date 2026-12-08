"""Camera-path Wan2.2 (Wan2.2-Fun-5B-Control-Camera) on Hugging Face Jobs: same recipe as scripts/camctrl_multi.py,
driven by a manifest instead of the 34 GB test parquet.

Manifest (JSONL, one clip a line): {"sid", "cam", "seed", "instruction"}; start image <inputs>/start/<sid>_<cam>.png
(last past frame, already 896x576 LANCZOS, as camctrl_multi writes it); poses <inputs>/poses/<sid>/<cam>.txt.
Output <out>/seed<k>/<sid>/<cam>.mp4 + <out>/run.json; uploaded to the job repo every --upload-every clips and at the end.

--arch a14b: Wan2.2-Fun-A14B-Control-Camera (two experts, Wan2.1 VAE, 81 frames at 16 fps; poses resampled from 24 fps).

Usage (inside the job): python camctrl_job.py --vxf VideoX-Fun --model MODEL --inputs inputs --manifest M --out OUT
       [--shard i/n] [--steps 20] [--memory-mode model_full_load] [--repo user/name --repo-prefix outputs/run]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(2, str(HERE / "pylib"))  # func_timeout, librosa, lazy_loader

NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，"
       "残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")
SRC_W, SRC_H = 3504, 2272
GEN_W, GEN_H = 896, 576
# 5B: 121 frames at 24 fps; A14B: 81 frames at 16 fps. Both cover 5 s; output = 25 frames at 5 fps (t = 0.2..5.0 s).
ARCH = {"5b": {"cfg": "config/wan2.2/wan_civitai_5b.yaml", "frames": 121, "fps": 24},
        "a14b": {"cfg": "config/wan2.2/wan_civitai_i2v.yaml", "frames": 81, "fps": 16}}


def resample_poses(src, dst, fps):
    """Pose files are written at 24 fps (header + 121 lines). Linear interpolation of the 18 numbers to `fps`."""
    lines = open(src).read().splitlines()
    rows = np.array([[float(x) for x in l.split()] for l in lines[1:] if l.strip()])
    if fps == 24:
        return src
    n = int(round((len(rows) - 1) * fps / 24)) + 1
    t = np.arange(n) * 24 / fps
    out = np.stack([np.interp(t, np.arange(len(rows)), rows[:, c]) for c in range(rows.shape[1])], 1)
    out[:, 0] = np.arange(n)
    Path(dst).write_text(lines[0] + "\n" + "\n".join(" ".join(f"{x:.9g}" for x in r) for r in out) + "\n")
    return dst


def build(vxf, model, mode, arch="5b", dtype=torch.bfloat16):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from videox_fun.models import (AutoencoderKLWan, AutoencoderKLWan3_8, AutoTokenizer, Wan2_2Transformer3DModel,
                                   WanT5EncoderModel)
    from videox_fun.pipeline import Wan2_2FunControlPipeline
    from videox_fun.utils import apply_gpu_memory_mode, filter_kwargs
    cfg = OmegaConf.load(Path(vxf) / ARCH[arch]["cfg"])
    tk = cfg["transformer_additional_kwargs"]
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        str(model / tk.get("transformer_low_noise_model_subpath", "transformer")),
        transformer_additional_kwargs=OmegaConf.to_container(tk), low_cpu_mem_usage=True, torch_dtype=dtype)
    transformer_2 = None
    if tk.get("transformer_combination_type", "single") == "moe":          # A14B: high-noise expert
        transformer_2 = Wan2_2Transformer3DModel.from_pretrained(
            str(model / tk.get("transformer_high_noise_model_subpath", "transformer")),
            transformer_additional_kwargs=OmegaConf.to_container(tk), low_cpu_mem_usage=True, torch_dtype=dtype)
    VAE = {"AutoencoderKLWan": AutoencoderKLWan, "AutoencoderKLWan3_8": AutoencoderKLWan3_8}[
        cfg["vae_kwargs"].get("vae_type", "AutoencoderKLWan")]
    vae = VAE.from_pretrained(str(model / cfg["vae_kwargs"]["vae_subpath"]),
                                              additional_kwargs=OmegaConf.to_container(cfg["vae_kwargs"])).to(dtype)
    tok = AutoTokenizer.from_pretrained(str(model / cfg["text_encoder_kwargs"]["tokenizer_subpath"]))
    te = WanT5EncoderModel.from_pretrained(str(model / cfg["text_encoder_kwargs"]["text_encoder_subpath"]),
                                           additional_kwargs=OmegaConf.to_container(cfg["text_encoder_kwargs"]),
                                           low_cpu_mem_usage=True, torch_dtype=dtype).eval()
    sched = FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler,
                                                            OmegaConf.to_container(cfg["scheduler_kwargs"])))
    pipe = Wan2_2FunControlPipeline(transformer=transformer, transformer_2=transformer_2, vae=vae, tokenizer=tok,
                                    text_encoder=te, scheduler=sched)
    apply_gpu_memory_mode(pipe, mode, torch.device("cuda"), dtype)
    return pipe, cfg


def upload(out, repo, prefix):
    if not repo:
        return
    from huggingface_hub import HfApi
    HfApi().upload_folder(folder_path=str(out), repo_id=repo, repo_type="dataset", path_in_repo=prefix,
                          allow_patterns=["*.mp4", "*.json"], ignore_patterns=["*.tmp.mp4"],
                          commit_message=f"{prefix}: {sum(1 for _ in Path(out).rglob('*.mp4'))} clips")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vxf", required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--inputs", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--arch", default="5b", choices=list(ARCH))
    ap.add_argument("--memory-mode", default="model_full_load")
    ap.add_argument("--repo", default="")
    ap.add_argument("--repo-prefix", default="outputs/run")
    ap.add_argument("--upload-every", type=int, default=10)
    a = ap.parse_args()
    sys.path.insert(1, a.vxf)
    from videox_fun.data import process_pose_file
    from videox_fun.utils import get_image_to_video_latent
    from video_io import OUT_H, OUT_W, check_mp4, write_mp4

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "_poses").mkdir(exist_ok=True)
    i, n = map(int, a.shard.split("/"))
    jobs = [json.loads(l) for l in open(a.manifest) if l.strip()][i::n]
    print(f"{len(jobs)} clips in shard {a.shard}; GPU {torch.cuda.get_device_name()}", flush=True)
    t0 = time.time()
    pipe, cfg = build(a.vxf, a.model, a.memory_mode, a.arch)
    nf, fps = ARCH[a.arch]["frames"], ARCH[a.arch]["fps"]
    pick = [round(k * fps / 5) for k in range(1, 26)]
    shift = float(cfg["scheduler_kwargs"].get("shift", 5.0))
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    log = {"arch": a.arch, "steps": a.steps, "guidance": a.guidance, "memory_mode": a.memory_mode, "gpu": torch.cuda.get_device_name(),
           "shard": a.shard, "clips": []}
    done = 0
    for j in jobs:
        sid, cam, seed = j["sid"], j["cam"], int(j.get("seed", 0))
        dst = a.out / f"seed{seed}" / sid / f"{cam}.mp4"
        if dst.exists():
            continue
        prompt = (f"Realistic dashcam footage from the {cam.replace('_', ' ')} camera of a car driving on a public road. "
                  f"Driving instruction: {j['instruction']}. Smooth natural ego motion, sharp details, real-world video.")
        t1 = time.time()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            video, mask, _ = get_image_to_video_latent(str(a.inputs / "start" / f"{sid}_{cam}.png"), None,
                                                       video_length=nf, sample_size=[GEN_H, GEN_W])
            pf = resample_poses(a.inputs / "poses" / sid / f"{cam}.txt", a.out / "_poses" / f"{sid}_{cam}.txt", fps)
            camv = process_pose_file(str(pf), GEN_W, GEN_H,
                                     original_pose_width=SRC_W, original_pose_height=SRC_H)
            camv = camv[:nf].permute([3, 0, 1, 2]).unsqueeze(0)
            sample = pipe(prompt, num_frames=nf, negative_prompt=NEG, height=GEN_H, width=GEN_W,
                          generator=torch.Generator(device="cuda").manual_seed(seed),
                          guidance_scale=a.guidance, num_inference_steps=a.steps,
                          video=video, mask_video=mask, control_video=None, control_camera_video=camv,
                          ref_image=None, boundary=cfg["transformer_additional_kwargs"].get("boundary", 0.875),
                          shift=shift).videos
        v = sample[0].permute(1, 2, 3, 0).float().clamp(0, 1).numpy()
        frames = [np.asarray(Image.fromarray((v[k] * 255).round().astype(np.uint8)).resize((OUT_W, OUT_H), Image.LANCZOS))
                  for k in pick]
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.mp4")
        write_mp4(frames, tmp)
        tmp.rename(dst)
        _, probs = check_mp4(dst)
        sec = time.time() - t1
        log["clips"].append({"sid": sid, "camera": cam, "seed": seed, "seconds": round(sec, 1),
                             "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1), "problems": probs})
        print(f"{sid} {cam} seed{seed}: {sec:.0f} s, peak {log['clips'][-1]['peak_gpu_gib']} GiB, problems {probs}", flush=True)
        (a.out / "run.json").write_text(json.dumps(log, indent=1))
        done += 1
        if done % a.upload_every == 0:
            upload(a.out, a.repo, a.repo_prefix)
    upload(a.out, a.repo, a.repo_prefix)
    print(f"JOB DONE {len(log['clips'])} clips, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
