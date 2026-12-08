"""Warp + LaMa hole filling: same renderer and path as step2_min V1 (make_submission defaults + --firm, CRF 18), but pixels
that no source frame sees are inpainted with big-lama (models/lama/big-lama.pt, TorchScript from simple-lama-inpainting
v0.1.0) instead of stretching the nearest image border. Tarot Club (99.82 on the board) uses LaMa this way.

Hole mask = share of the pixel left unfilled after all sources (Renderer's `left`) > --thr, dilated 5 px, soft-blended.
Writes <out>/videos/<sid>/<cam>.mp4 and <out>/run.json (hole share per camera, LaMa time). Skips finished scenes.

Usage: python warp_lama_test.py --ids outputs/step2_min/ids.txt --out outputs/warp_lama [--cams ...] [--limit-frames N]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ego_mask import masks  # noqa: E402
from make_submission import rows  # noqa: E402
from planner import plan  # noqa: E402
from video_io import OUT_H, OUT_W, check_mp4, write_mp4  # noqa: E402
from warp_render import _NEIGHBOURS, CAMS, SS, Corridor, Renderer, decode_sources, headings, to_uint8  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class HoleRenderer(Renderer):
    @torch.no_grad()
    def render(self, cam, sources, past_pos, past_yaw, pos, yaw, corridor, now=20):
        """As Renderer.render, plus self.hole = (OUT_H, OUT_W) share of each pixel no source frame saw."""
        pts = self._surface_points(cam, pos, yaw, corridor)
        older = sorted({j for _, j in sources if j < now}, reverse=True)
        order = [(cam, now)] + [(c, now) for c in _NEIGHBOURS[cam]]
        order += [(c, j) for j in older for c in (cam,) + _NEIGHBOURS[cam]]
        out = torch.zeros(3, pts.shape[0], device=self.device)
        left = torch.ones(pts.shape[0], device=self.device)
        for key in order:
            if key not in sources:
                continue
            c, j = key
            col, a = self._sample(pts, c, sources[key], self.masks[c], past_pos[j], past_yaw[j], feather=96.0)
            overlap = (left < 0.5) & (a > 0.5)
            if int(overlap.sum()) > 2000:
                have = out[:, overlap].sum(1) / (1 - left[overlap]).sum()
                gain = (have / col[:, overlap].mean(1).clamp_min(1e-3)).clamp(0.6, 1.6)
                col = (col * gain[:, None]).clamp(0, 1)
            take = left * a
            out += col * take
            left -= take
            if float(left.max()) < 1e-3:
                break
        if float(left.max()) >= 1e-3:
            col, _ = self._sample(pts, cam, sources[(cam, now)], self.masks[cam], past_pos[now], past_yaw[now], 1.0)
            out += col * left
        img = F.avg_pool2d(out.reshape(1, 3, OUT_H * SS, OUT_W * SS), SS)[0]
        hole = F.avg_pool2d(left.reshape(1, 1, OUT_H * SS, OUT_W * SS), SS)[0, 0]
        own = F.interpolate(self.masks[cam], size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)[0]
        still = F.interpolate(sources[(cam, now)].float(), size=(OUT_H, OUT_W), mode="area")[0]
        self.hole = hole * (1 - own[0])                  # the own-car area is pasted from the still, never a hole
        return (img * (1 - own) + still * own).clamp(0, 1)


class Lama:
    def __init__(self, device="cuda"):
        self.m = torch.jit.load(str(ROOT / "models/lama/big-lama.pt"), map_location=device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, img, hole, thr):
        """img 3xHxW float 0..1 (cuda), hole HxW 0..1 -> 3xHxW with holes filled and a soft seam."""
        m = (hole > thr).float()[None, None]
        if float(m.sum()) < 50:
            return img, 0.0
        md = F.max_pool2d(m, 5, 1, 2)                                       # dilate 5 px
        h, w = img.shape[1:]
        ph, pw = (8 - h % 8) % 8, (8 - w % 8) % 8
        x = F.pad(img[None], (0, pw, 0, ph), mode="reflect")
        mm = F.pad(md, (0, pw, 0, ph), mode="reflect")
        y = self.m(x, mm)[:, :, :h, :w].clamp(0, 1)
        alpha = torch.maximum(F.avg_pool2d(md, 5, 1, 2), m)                 # soft edge outside, 1 inside the hole
        return (alpha * y + (1 - alpha) * img[None])[0], float(m.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cams", nargs="+", default=list(CAMS))
    ap.add_argument("--thr", type=float, default=0.3)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--ground", type=float, default=2.4)
    ap.add_argument("--wall", type=float, default=20.0)
    ap.add_argument("--limit-frames", type=int, default=0, help="debug: render only the first N frames")
    a = ap.parse_args()
    only = {l.split()[0] for l in open(a.ids) if l.strip()}
    rend = HoleRenderer(masks=masks(), ground=a.ground, wall=a.wall)
    lama = Lama()
    log = {"thr": a.thr, "crf": a.crf, "clips": []}
    t_all = time.time()
    for r in rows([ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet"]):
        sid = r["scenario_id"]
        if sid not in only:
            continue
        targets = {c: a.out / "videos" / sid / f"{c}.mp4" for c in a.cams}
        if all(p.exists() for p in targets.values()):
            continue
        past = np.array(r["trajectory"]["past"], dtype=float)
        future = plan(past, r["driving_instruction"], firm=True)          # = sub1 / step2_min V1 path
        path = np.vstack([past, future])
        yaw = headings(path)
        yaw = yaw - yaw[len(past) - 1]
        src = decode_sources(r)
        corridor = Corridor(path, a.wall, "cuda")
        n = a.limit_frames or len(future)
        for cam, target in targets.items():
            frames, shares, t_lama = [], [], 0.0
            for k in range(n):
                img = rend.render(cam, src, path, yaw, path[len(past) + k], yaw[len(past) + k], corridor)
                t0 = time.perf_counter()
                img, share = lama(img, rend.hole, a.thr)
                torch.cuda.synchronize()
                t_lama += time.perf_counter() - t0
                shares.append(share)
                frames.append(to_uint8(img))
            tmp = target.with_name(target.stem + ".tmp.mp4")
            write_mp4(frames, tmp, crf=a.crf)
            tmp.rename(target)
            _, probs = check_mp4(target)
            log["clips"].append({"sid": sid, "cam": cam, "hole_mean": round(float(np.mean(shares)), 4),
                                 "hole_max": round(float(np.max(shares)), 4), "lama_s": round(t_lama, 2), "problems": probs})
        print(f"{sid} done, {time.time() - t_all:.0f} s, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB, "
              f"hole share front {log['clips'][-len(targets)]['hole_mean']:.3f}", flush=True)
        (a.out / "run.json").write_text(json.dumps(log, indent=1))
    print("WARP LAMA DONE", flush=True)


if __name__ == "__main__":
    main()
