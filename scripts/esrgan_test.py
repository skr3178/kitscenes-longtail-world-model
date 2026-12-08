"""Real-ESRGAN pass on warped clips: does super-resolution lift the Q-Align quality rating?

Architectures written out here (same layout and weight names as basicsr), so no new packages are needed.
Variants (output always 876x568, re-encoded at --crf like the upload):
  base      : copy of the input clip
  x4p       : RealESRGAN_x4plus on 876x568 -> 3504x2272 -> area downscale
  x4p_half  : area downscale x2 -> x4plus -> 1752x1136 -> area downscale
  gv3       : realesr-general-x4v3 on 876x568 -> area downscale
Writes <out>/<variant>/<sid>/<cam>.mp4 and <out>/run.json (timing + sizes).

Usage: python esrgan_test.py --src outputs/sub1_warp/videos --out outputs/esrgan_test --ids 0000012 0000034 ...
       [--variants base x4p x4p_half gv3] [--cams front ...] [--crf 23]
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from video_io import OUT_H, OUT_W, check_mp4, write_mp4

ROOT = Path(__file__).resolve().parents[1]
CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")


# ---------------------------------------------------------------- RRDBNet (RealESRGAN_x4plus)
class RDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = RDB(nf, gc), RDB(nf, gc), RDB(nf, gc)

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, nf=64, nb=23, gc=32):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(nf, gc) for _ in range(nb)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


# ---------------------------------------------------------------- SRVGGNetCompact (realesr-general-x4v3)
class SRVGG(nn.Module):
    def __init__(self, nf=64, nconv=32, up=4):
        super().__init__()
        body = [nn.Conv2d(3, nf, 3, 1, 1), nn.PReLU(num_parameters=nf)]
        for _ in range(nconv):
            body += [nn.Conv2d(nf, nf, 3, 1, 1), nn.PReLU(num_parameters=nf)]
        body += [nn.Conv2d(nf, 3 * up * up, 3, 1, 1)]
        self.body = nn.ModuleList(body)
        self.upsampler = nn.PixelShuffle(up)
        self.up = up

    def forward(self, x):
        out = x
        for m in self.body:
            out = m(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.up, mode="nearest")


def load(name):
    d = ROOT / "models/realesrgan"
    if name == "x4p":
        net, sd = RRDBNet(), torch.load(d / "RealESRGAN_x4plus.pth", map_location="cpu", weights_only=True)
    else:
        net, sd = SRVGG(), torch.load(d / "realesr-general-x4v3.pth", map_location="cpu", weights_only=True)
    sd = sd.get("params_ema", sd.get("params", sd))
    net.load_state_dict(sd, strict=True)
    return net.eval().half().cuda()


def read_mp4(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, OUT_H, OUT_W, 3)


@torch.no_grad()
def enhance(net, frames, pre_half):
    out = []
    for f in frames:
        x = torch.from_numpy(f).cuda().permute(2, 0, 1)[None].half() / 255
        if pre_half:
            x = F.interpolate(x, size=(OUT_H // 2, OUT_W // 2), mode="area")
        y = net(x).clamp_(0, 1)
        y = F.interpolate(y.float(), size=(OUT_H, OUT_W), mode="area")
        out.append((y[0].permute(1, 2, 0) * 255).round().byte().cpu().numpy())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["base", "x4p", "x4p_half", "gv3"])
    ap.add_argument("--cams", nargs="+", default=list(CAMS))
    ap.add_argument("--crf", type=int, default=23)
    a = ap.parse_args()
    nets = {}
    log = {"variants": a.variants, "ids": a.ids, "crf": a.crf, "clips": []}
    for v in a.variants:
        if v != "base":
            key = "x4p" if v.startswith("x4p") else "gv3"
            nets.setdefault(key, load(key))
        frame_s = []
        for sid in a.ids:
            for cam in a.cams:
                src = a.src / sid / f"{cam}.mp4"
                dst = a.out / v / sid / f"{cam}.mp4"
                dst.parent.mkdir(parents=True, exist_ok=True)
                if dst.exists():          # resumable: finished clips are skipped (writes go via .tmp.mp4)
                    continue
                if v == "base":
                    shutil.copy2(src, dst)
                else:
                    frames = read_mp4(src)
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    outf = enhance(nets["x4p" if v.startswith("x4p") else "gv3"], frames, v == "x4p_half")
                    torch.cuda.synchronize(); frame_s.append((time.perf_counter() - t0) / len(frames))
                    tmp = dst.with_name(dst.stem + ".tmp.mp4")
                    write_mp4(outf, tmp, crf=a.crf)
                    tmp.rename(dst)
                _, problems = check_mp4(dst)
                log["clips"].append({"variant": v, "sid": sid, "cam": cam, "bytes": dst.stat().st_size, "problems": problems})
        if frame_s:
            log.setdefault("sec_per_frame", {})[v] = round(float(np.median(frame_s)), 3)
        print(v, "done", log.get("sec_per_frame", {}).get(v), "s/frame", flush=True)
        (a.out / "run.json").write_text(json.dumps(log, indent=1))
    print("ESRGAN TEST DONE", flush=True)


if __name__ == "__main__":
    main()
