# Reproducing the first-place entry (lf020)

There are three levels, from a few minutes on a CPU to a full regeneration on GPUs. Levels 1 and 2 reproduce lf020
exactly. Level 3 reproduces the method; the clips come out similar, not byte-identical (see the end of this file).

The submitted files are on Hugging Face:
[`sangramrout/kitscenes-longtail-lf020`](https://huggingface.co/datasets/sangramrout/kitscenes-longtail-lf020)
(`videos.zip` with all 2,400 clips, `trajectories.jsonl`, `choice.csv`).

| Level | What it shows | Needs | Time |
|---|---|---|---|
| 1. Paths | The planner regenerates lf020's 400 test paths exactly, and its MMS on the reference split | CPU, dataset | minutes |
| 2. Choice | The final selection rule picks exactly lf020's 2,400 clips from the released ratings | CPU, dataset | minutes |
| 3. Clips | Render, rate and choose new clips with the same pipeline | 24 GB GPU (+ optional cloud H200) | ~30+ GPU hours |

## Setup

Tested on Linux, Python 3.11, one 24 GB NVIDIA GPU (CUDA 12.8). All commands run from the repository root.

1. **Environments.** `pip install -r requirements.txt` (or `scripts/setup_env.sh`, which uses `uv`). The rater needs an
   older `transformers` in its own environment `.venv_rater`: `pip install -r requirements-rater.txt`.
2. **Data.** [KIT-MRT/KITScenes-LongTail](https://huggingface.co/datasets/KIT-MRT/KITScenes-LongTail) (gated,
   CC BY-NC 4.0) into `data/KITScenes-LongTail/`. Levels 1 and 2 need only `data/test-*.parquet` and
   `data/val-*.parquet`. `scripts/download_all.sh` and `scripts/download_rest.sh` fetch everything (set `BULK_DIR` for the
   ~190 GB raw splits).
3. **Challenge code.** `git clone https://huggingface.co/spaces/KIT-MRT/KITScenes-LongTail-Challenge challenge/space`
   (the official MMS code and upload checks are read from it).
4. **Models** (level 3), into `models/`:
   [Wan2.2-Fun-5B-Control-Camera](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control-Camera),
   [Wan2.2-Fun-A14B-Control-Camera](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-Control-Camera) (hardest fronts, run on
   cloud H200s), [OneAlign](https://huggingface.co/q-future/one-align) (`models/one-align`, or set `ONEALIGN_MODEL`),
   [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) weights `realesr-general-x4v3.pth` and `RealESRGAN_x4plus.pth` in
   `models/realesrgan`.
5. **VideoX-Fun** (camera-control pipeline):
   `git clone https://github.com/aigc-apps/VideoX-Fun third_party/VideoX-Fun`, plus `pip install func_timeout librosa lazy_loader`.
6. **Hugging Face Jobs** (optional): `export HF_TOKEN=...` and `export JOB_REPO=<your-user>/<dataset-repo>`.

## Level 1: paths (exact)

```
python scripts/check_paths.py
```
```
400 scenes, reference 400 paths; largest difference 0.0000 m
```
This runs the submitted planner (`scripts/planner.py`, firm first step) on the 400 test scenes and compares with
lf020's `trajectories.jsonl` (`results/sub1_warp/trajectories.jsonl`, identical to the file on Hugging Face). The test
board scored these paths MMS 4.78.

MMS on the scenes that have reference paths (validation split plus the train-split paths, fetched without images by
`scripts/fetch_train_paths.py`):
```
python scripts/eval_planner.py data/KITScenes-LongTail/data/val-00000-of-00001.parquet data/train_paths/train_paths.parquet
```
```
dropped 1 scene(s) with a short expert path
599 scenes
cv       MMS 4.201  ...
ours     MMS 4.512  ...
ours_firm MMS 4.991  ...
expert   MMS 8.748  ...
```

## Level 2: the final choice (exact)

```
scripts/replay_choice.sh
```
```
... scenes with 4/3/2/1/0 wall-40 side cams: [337, 48, 12, 3, 0] | rear moving 348
  per-scene model (worst-case k): scenes below 100: 0, lowest 101.25, ...
2400 clips chosen; 0 differ from lf020's choice.csv
```
`results/` holds the local OneAlign ratings of every candidate clip (about 3 MB of JSON) and the earlier choice lists
the final rule builds on. The script copies them into `outputs/`, recreates the candidate folder names
(`results/sub3_families.txt`) and runs the final chooser, `scripts/sub4h_choose2.py --lo 101 --ms 1.5 --fronts-same
--pa-only`. The rule: every clip at least 1 % above the per-category quality bar, every scene at least 1.5 % above it,
and among those the variant that moves with the path (wall-40 warp) wherever possible.

To check the clips themselves, download `videos.zip` from Hugging Face and rate any of them with the same rater:
`python scripts/rate_videos.py ratings.json <folder with clips>` (in `.venv_rater`).

## Level 3: making the clips

`choice.csv` names, for every clip, the folder it came from (`outputs/<family>/<sid>/<cam>.mp4`). Each family comes from
the scripts below. The `.sh` files are the run scripts used during the competition (dated, with the GPU scheduling of our
machine); the `.py` files they call hold the method.

| Clips in lf020 | Family (`outputs/…`) | How it was made |
|---|---|---|
| 1,141 side/rear | `sub2/sides` | Warp of the last real frame along the planned path, background as a wall 40 m away, then Real-ESRGAN `general-x4v3` and one CRF 18 encode: `warp_gv3_single.py --wall 40` (run: `sub2_sides.sh`) |
| 367 side/rear | `sub3/base_<map>` | A tone map on the `sub2/sides` clip: `levels_clips.py --mode <map>` (auto levels, CLAHE, sharpen, dehaze, ...; run: `sub4_mv.sh maps`) |
| 359 side/rear | `sub3/mv_pa*`, `sub3/mv_pan*` | Wall-40 warp re-rendered with levels (`pa`) or levels + denoise (`pan`) before the upscaler, optionally + a map (runs: `sub4_mv.sh pre`, `sub4_mv3.sh`, `sub4_mv4.sh`) |
| 95 side/rear | `sub3/inf*`, `sub3/x_*` | Background at infinity instead of the wall, + maps (runs: `s24_inf.sh`, `sub3_stage1.sh`, `sub3_levels_loop.sh`, `sub3_stage2.sh`, `sub3_stage4.sh`, `sub3_stage5.sh`) |
| 35 side/rear | `sub3/road10*` | Only a 10 m road band around the path moves, + maps (runs: `s24_round2.sh`, `sub3_stage2.sh`) |
| 3 side/rear | `sub3/inf00*` | Camera translation frozen, yaw only (`sub3_stage3.sh`) |
| 366 front | `sub3/front_plain`, `front_auto`, `front_clahe`, ... | The best rated Wan2.2-Fun front per scene (`front_best2.py`), + maps. Fronts come from `front400_run.sh` (5B, seed 0, local), `hf_fronts1_launch.sh` (5B, seed 1, cloud) and `hf_a14b_*_launch.sh` (A14B, cloud) |
| 32 front | `sub3/front_pa_*` | The same raw Wan clip with levels before the upscaler (`front_pre.py`) |
| 2 front | `sub3/fw_inf_auto`, `sub3/fwz` | For two scenes where the planned path is a stop: the front made by warp, and a slow zoom (`front_zoom.py`), because near-static videos are set to PQ 0 |

Order of a full run:

1. Paths: `make_submission.py` (also renders a first warp package), or `planner.py` directly.
2. Fronts: `make_camera_poses.py` → `camctrl_multi.py` (or the cloud job `hfjob/code/camctrl_job.py` via the launch
   scripts) → Real-ESRGAN (`warp_gv3_single.py` handles warps; `wan_gv3_now.sh`, `hf_process.sh` upscale Wan clips).
3. Side and rear cameras: `warp_gv3_single.py` in the families above; `levels_clips.py` for the maps.
4. Reference clips for the quality bar: `make_ref400.py` (real past footage and held last frame per camera).
5. Rating: `rate_videos.py` (local) or `hf_rate.sh` (cloud); `sub3_round.sh` merges a round.
6. Motion check: `emc_v2.py`, `emc_v2_flowstat.py`, `emc_v2_tiers.py`, `emc_v2_realcal.py` (estimates of the hidden EMC).
7. Choice: `sub3_choose2.py` (tiered), `sub4h_choose.py`, then the final `sub4h_choose2.py` (as in level 2).
8. Package: `pack_sub3.py` (writes `videos.zip`, checks format and that the paths equal the planner's);
   `official_validate.py` runs the challenge page's own upload checks.

Compute: about 30+ GPU hours on one 24 GB GPU, plus about $80 of Hugging Face Jobs (H200) for the second front seed, the
A14B fronts and cloud rating.

## What will differ, and why

- **Not byte-identical clips.** Video diffusion on GPUs is not bit-exact across runs, GPUs and library versions, even
  with the same seed. Expect the same look and similar ratings, not the same bytes. The submitted clips themselves are
  on Hugging Face.
- **The choice depends on the ratings.** Level 2 is exact because it uses our ratings. With newly rendered clips, the
  ratings and so some picks will differ; the rule stays the same.
- **History, not a clean pipeline.** The run scripts reflect a competition that changed rules as we learned (five
  submissions in four days); some families exist because a clip was just below the bar. The comments at the top of each run
  script give its date and purpose; the report explains the reasoning.
- **Not included:** the dataset and models (download them; licences above), copies of third-party packages we patched
  locally for VideoX-Fun and Difix (install them from pip instead; Difix was tested but is not in lf020), and the hidden
  test board, which only the organisers can run.
