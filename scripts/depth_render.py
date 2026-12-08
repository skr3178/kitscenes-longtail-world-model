"""Depth-based renderer: metric depth per source frame -> 3D points -> splat into future camera poses.

Layers, each one only fills pixels the earlier layers left empty:
  A  the target camera's own frame at t0
  B  the other five cameras at t0 (brightness matched to A where they overlap)
  C  all cameras 1..4 s earlier (fills what the car drives past or what was hidden)
  D  soft fill from the surrounding pixels for anything still empty
Motion limit: the camera moves s' = D * (1 - exp(-s / D)) metres along the path instead of s.
World frame = ego frame at t0 (x forward, y left, z up), as in warp_render.py.
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from warp_render import CAMS, OUT_H, OUT_W, SRC_H, SRC_W, _yaw_matrix, calib

ROOT = Path(__file__).resolve().parents[1]
DA3_SRC = ROOT / "third_party" / "depth-anything-3" / "src"
DA3_WEIGHTS = ROOT / "models" / "DA3METRIC-LARGE"
SKY_DEPTH = 2000.0
MAX_DEPTH = 300.0

_model = None


def depth_model():
    global _model
    if _model is None:
        import types
        sys.path.insert(0, str(DA3_SRC))
        # The export helpers (GLB/video/Gaussian writers) pull in moviepy 1.x, open3d etc.; we never export.
        stub = types.ModuleType("depth_anything_3.utils.export")
        stub.export = lambda *a, **k: None
        sys.modules["depth_anything_3.utils.export"] = stub
        from depth_anything_3.api import DepthAnything3
        _model = DepthAnything3.from_pretrained(str(DA3_WEIGHTS)).to("cuda").eval()
    return _model


def metric_depth(images_uint8, process_res=504):
    """images: list of HxWx3 uint8 (full 3504x2272). Returns list of (depth_m, sky) at processing resolution."""
    pred = depth_model().inference(list(images_uint8), process_res=process_res, export_dir=None)
    out = []
    for i in range(len(images_uint8)):
        d = pred.depth[i].astype(np.float32)
        h, w = d.shape
        fx = 1843.0 * (w / SRC_W)                      # mean focal length of the six cameras, at this resolution
        d = d * fx / 300.0                             # model card: metric = focal * output / 300
        sky = pred.sky[i] > 0.5 if pred.sky is not None else np.zeros_like(d, bool)
        out.append((d, sky))
    return out


def _edges(depth, rel=0.5):
    """True where depth jumps between neighbours (flying pixels between foreground and background)."""
    d = depth[None, None]
    mx = F.max_pool2d(d, 3, 1, 1)
    mn = -F.max_pool2d(-d, 3, 1, 1)
    return ((mx - mn) / mn.clamp_min(1e-3) > rel)[0, 0]


def to_points(cam, image, depth, sky, own_mask, pos, yaw, grid_w):
    """image 1x3xHxW float (any res), depth/sky at processing res -> world points (N,3) and colours (N,3)."""
    dev = image.device
    grid_h = round(grid_w * SRC_H / SRC_W)
    col = F.interpolate(image.float(), size=(grid_h, grid_w), mode="area")[0].reshape(3, -1).T
    dep = torch.from_numpy(depth).to(dev)
    edge = _edges(dep)
    dep = F.interpolate(dep[None, None], size=(grid_h, grid_w), mode="bilinear", align_corners=False)[0, 0]
    edge = F.interpolate(edge[None, None].float(), size=(grid_h, grid_w), mode="nearest")[0, 0] > 0
    sk = F.interpolate(torch.from_numpy(sky).to(dev)[None, None].float(), size=(grid_h, grid_w), mode="nearest")[0, 0] > 0
    own = F.interpolate(own_mask, size=(grid_h, grid_w), mode="nearest")[0, 0] > 0.5
    dep = torch.where(sk | (dep > MAX_DEPTH), torch.full_like(dep, SKY_DEPTH), dep)
    keep = (~own & ~(edge & ~sk)).reshape(-1)

    fx, cx, cy, R, t = calib(cam, dev)
    v, u = torch.meshgrid(torch.arange(grid_h, device=dev, dtype=torch.float32),
                          torch.arange(grid_w, device=dev, dtype=torch.float32), indexing="ij")
    us = (u + 0.5) * (SRC_W / grid_w) - 0.5
    vs = (v + 0.5) * (SRC_H / grid_h) - 0.5
    d = dep
    pc = torch.stack([(us - cx) / fx * d, (vs - cy) / fx * d, d], -1).reshape(-1, 3)
    ego = (pc - t) @ R                                  # camera -> ego
    Y = _yaw_matrix(yaw, dev)
    world = ego @ Y.T + torch.tensor([float(pos[0]), float(pos[1]), 0.0], dtype=torch.float32, device=dev)
    return world[keep], col[keep]


def splat(points, colours, cam, pos, yaw, h, w, footprint=2):
    """Z-buffered point splat. Returns image (3,h,w), weight (h,w) and depth (h,w)."""
    dev = points.device
    fx, cx, cy, R, t = calib(cam, dev)
    Y = _yaw_matrix(yaw, dev)
    ego = (points - torch.tensor([float(pos[0]), float(pos[1]), 0.0], dtype=torch.float32, device=dev)) @ Y
    pc = ego @ R.T + t
    z = pc[:, 2]
    ok = z > 0.5
    s = w / SRC_W
    u = (fx * pc[:, 0] / z.clamp_min(0.5) + cx + 0.5) * s - 0.5
    v = (fx * pc[:, 1] / z.clamp_min(0.5) + cy + 0.5) * s - 0.5
    zbuf = torch.full((h * w,), float("inf"), device=dev)
    keys = []
    for du in range(footprint):
        for dv in range(footprint):
            ui = torch.floor(u).long() + du
            vi = torch.floor(v).long() + dv
            m = ok & (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
            idx = vi[m] * w + ui[m]
            zbuf.scatter_reduce_(0, idx, z[m], reduce="amin")
            keys.append((m, idx))
    img = torch.zeros(3, h * w, device=dev)
    wt = torch.zeros(h * w, device=dev)
    for m, idx in keys:
        zm = z[m]
        win = zm <= zbuf[idx] * 1.02 + 0.05
        img.index_add_(1, idx[win], colours[m][win].T)
        wt.index_add_(0, idx[win], torch.ones_like(zm[win]))
    img = img / wt.clamp_min(1)
    zbuf[wt == 0] = float("inf")
    return img.reshape(3, h, w), wt.reshape(h, w), zbuf.reshape(h, w)


def _close_holes(img, wt, iters=2):
    """Fill pinholes (1-2 px) from covered neighbours."""
    have = (wt > 0).float()[None, None]
    im = img[None] * have
    for _ in range(iters):
        num = F.avg_pool2d(im, 3, 1, 1)
        den = F.avg_pool2d(have, 3, 1, 1)
        fill = (den > 0.34) & (have == 0)
        im = torch.where(fill, num / den.clamp_min(1e-6), im)
        have = torch.where(fill, torch.ones_like(have), have)
    return im[0], have[0, 0]


def _push_pull(img, have):
    """Soft fill of large holes from coarser levels of an image pyramid."""
    levels = [(img * have, have)]
    while min(levels[-1][1].shape[-2:]) > 4:
        i, h = levels[-1]
        levels.append((F.avg_pool2d(i[None], 2)[0], F.avg_pool2d(h[None, None], 2)[0, 0]))
    i, h = levels[-1]
    mean = (img * have).sum((1, 2)) / have.sum().clamp_min(1)
    fill = torch.where(h > 0, i / h.clamp_min(1e-6), mean[:, None, None])   # never black where nothing is near
    for i, h in reversed(levels[:-1]):
        up = F.interpolate(fill[None], size=h.shape, mode="bilinear", align_corners=False)[0]
        cur = i / h.clamp_min(1e-6)
        a = (h * 4).clamp(0, 1)
        fill = cur * a + up * (1 - a)
    return fill


def _match(base, have_base, layer, have_layer):
    """Per-channel gain so `layer` matches `base` where both are covered."""
    both = (have_base > 0) & (have_layer > 0)
    if int(both.sum()) < 2000:
        return layer
    g = base[:, both].mean(1) / layer[:, both].mean(1).clamp_min(1e-3)
    return (layer * g.clamp(0.6, 1.6)[:, None, None]).clamp(0, 1)


class DepthScene:
    """All source points of one scenario, grouped by layer."""

    def __init__(self, sources, past_pos, past_yaw, masks, now=20, grid_now=1168, grid_old=584, older=(15, 10, 5)):
        keys_now = [(c, now) for c in CAMS]
        keys_old = [(c, j) for j in older for c in CAMS if (c, j) in sources]
        keys = keys_now + keys_old
        imgs = [(sources[k][0].float() * 255).byte().permute(1, 2, 0).cpu().numpy() for k in keys]
        depths = metric_depth(imgs)
        self.now = {}
        self.old = []
        for k, (d, sky) in zip(keys, depths):
            c, j = k
            own = torch.from_numpy(np.asarray(masks[c], np.float32)).cuda()[None, None]
            pts = to_points(c, sources[k], d, sky, own, past_pos[j], past_yaw[j],
                            grid_now if j == now else grid_old)
            (self.now.__setitem__(c, pts) if j == now else self.old.append(pts))
        self.old = (torch.cat([p for p, _ in self.old]), torch.cat([c for _, c in self.old])) if self.old else None
        self.depth_t0 = {c: d for (c, j), (d, _) in zip(keys, depths) if j == now}

    @torch.no_grad()
    def render(self, cam, pos, yaw, still, own_mask, ss=1):
        h, w = OUT_H * ss, OUT_W * ss
        img, wt, _ = splat(*self.now[cam], cam, pos, yaw, h, w)
        img, have = _close_holes(img, wt)
        others = [self.now[c] for c in CAMS if c != cam]
        b_img, b_wt, _ = splat(torch.cat([p for p, _ in others]), torch.cat([c for _, c in others]), cam, pos, yaw, h, w)
        b_img, b_have = _close_holes(b_img, b_wt)
        b_img = _match(img, have, b_img, b_have)
        take = (have == 0) & (b_have > 0)
        img = torch.where(take, b_img, img)
        have = torch.maximum(have, take.float())
        if self.old is not None and float((have == 0).float().mean()) > 0.001:
            c_img, c_wt, _ = splat(*self.old, cam, pos, yaw, h, w)
            c_img, c_have = _close_holes(c_img, c_wt)
            c_img = _match(img, have, c_img, c_have)
            take = (have == 0) & (c_have > 0)
            img = torch.where(take, c_img, img)
            have = torch.maximum(have, take.float())
        holes = float((have == 0).float().mean())
        if holes > 0:
            img = torch.where(have > 0, img, _push_pull(img, have))
        if ss > 1:
            img = F.avg_pool2d(img[None], ss)[0]
        own = F.interpolate(own_mask, size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)[0]
        return (img * (1 - own) + still * own).clamp(0, 1), holes


def limited(path_xy, n_past, D):
    """Index-free motion limit: distance along the future path is compressed to D*(1-exp(-s/D))."""
    fut = path_xy[n_past - 1:]
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(fut, axis=0), axis=1))]
    s_new = seg if not D else D * (1 - np.exp(-seg / D))
    x = np.interp(s_new, seg, fut[:, 0]) if seg[-1] > 1e-6 else fut[:, 0]
    y = np.interp(s_new, seg, fut[:, 1]) if seg[-1] > 1e-6 else fut[:, 1]
    return np.stack([x, y], 1)[1:], s_new[1:]
