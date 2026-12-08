"""Warp renderer: move the cameras along a path over a ground-plane + side-walls proxy of the scene.

No generative model. World frame = ego frame at t=0 (x forward, y left, z up). Every output pixel is traced
to the proxy surface and coloured from the first source frame (any camera, t=0 or earlier) that sees that point.
"""
import io
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
SRC_W, SRC_H = 3504, 2272
OUT_W, OUT_H = 876, 568
SS = 2                      # supersampling factor of the render before area downsampling
PAST_IDX = (20, 15, 10, 5, 0)   # indices into the 21 past frames (20 = t0, 5 Hz)

# Pinhole parameters published in the dataset card: (fx, cx, cy, R world->cam, t)
_CAL = {
    "front": (1841.0, 1765.0, 1139.0, [[0.01709344, -0.99983669, 0.00586657], [0.00538969, -0.0057752, -0.9999688],
              [0.99983937, 0.01712452, 0.00529009]], [-0.0183397, -0.18646863, -0.20817565]),
    "front_left": (1844.0, 1764.0, 1131.0, [[0.87490947, -0.48422726, 0.00757555], [0.00382071, -0.00874058, -0.9999545],
                   [0.48427144, 0.87489861, -0.00579713]], [-0.00990917, -0.18619818, -0.19092926]),
    "front_right": (1845.0, 1749.0, 1138.0, [[-0.851906736, -0.523693303, 0.000485398655], [0.00104631263, -0.00262893385, -0.999995998],
                    [0.523692486, -0.851902824, 0.00278755405]], [-0.00863543, -0.18592461, -0.22478478]),
    "rear": (1845.0, 1765.0, 1135.0, [[-0.0232531565, 0.999699927, -0.00770433147], [-0.000934666883, -0.00772815425, -0.999969706],
             [-0.999729168, -0.0232452442, 0.00111409296]], [0.01893959, -0.18635925, -0.20259226]),
    "rear_left": (1843.0, 1769.0, 1136.0, [[0.85288016, 0.52210461, 0.00148434], [0.00680007, -0.00826537, -0.99994272],
                  [-0.52206244, 0.85284141, -0.01059972]], [0.00806251, -0.18614501, -0.18860823]),
    "rear_right": (1847.0, 1756.0, 1148.0, [[-0.881148667, 0.472814031, 0.00489123238], [-0.00420872288, 0.00250132715, -0.999988016],
                   [-0.472820592, -0.881158694, -0.000214095393]], [0.01272224, -0.18561945, -0.22249366]),
}

# Which cameras to borrow from, nearest viewing direction first.
_NEIGHBOURS = {
    "front": ("front_left", "front_right", "rear_left", "rear_right", "rear"),
    "front_left": ("front", "rear_left", "front_right", "rear", "rear_right"),
    "front_right": ("front", "rear_right", "front_left", "rear", "rear_left"),
    "rear": ("rear_left", "rear_right", "front_left", "front_right", "front"),
    "rear_left": ("rear", "front_left", "front", "rear_right", "front_right"),
    "rear_right": ("rear", "front_right", "front", "rear_left", "front_left"),
}


def calib(cam, device):
    fx, cx, cy, R, t = _CAL[cam]
    return fx, cx, cy, torch.tensor(R, dtype=torch.float32, device=device), torch.tensor(t, dtype=torch.float32, device=device)


def headings(xy, min_move=0.4):
    """Heading (rad) of a 5 Hz path at every sample, from central differences; held where the car barely moves."""
    n = len(xy)
    yaw = np.full(n, np.nan)
    for i in range(n):
        a, b = max(i - 2, 0), min(i + 2, n - 1)
        d = xy[b] - xy[a]
        if np.hypot(*d) >= min_move:
            yaw[i] = np.arctan2(d[1], d[0])
    if np.all(np.isnan(yaw)):
        return np.zeros(n)
    idx = np.where(~np.isnan(yaw))[0]
    return np.interp(np.arange(n), idx, np.unwrap(yaw[idx]))


def decode_sources(row, past_idx=PAST_IDX, device="cuda"):
    """{(cam, past_index): 1x3xHxW half-float tensor in [0,1]} for the requested past frames."""
    def one(key):
        cam, j = key
        im = Image.open(io.BytesIO(row["frames_camera_" + cam][j]["bytes"])).convert("RGB")
        assert im.size == (SRC_W, SRC_H), im.size
        return key, np.asarray(im)

    keys = [(c, j) for c in CAMS for j in past_idx]
    with ThreadPoolExecutor(8) as ex:
        arrs = list(ex.map(one, keys))
    return {k: torch.from_numpy(a.copy()).to(device).permute(2, 0, 1)[None].half() / 255.0 for k, a in arrs}


class Corridor:
    """Distance-to-path field. Walls stand `wall` metres from the driven (and planned) path."""

    def __init__(self, path_xy, wall, device, res=0.25, extend=150.0):
        p = np.asarray(path_xy, dtype=np.float64)
        keep = [0]
        for i in range(1, len(p)):
            if np.linalg.norm(p[i] - p[keep[-1]]) > 0.5:
                keep.append(i)
        p = p[keep]
        if len(p) < 2:
            p = np.array([[-1.0, 0.0], [1.0, 0.0]])
        head, tail = p[0] - p[1], p[-1] - p[-2]
        p = np.vstack([p[0] + extend * head / np.linalg.norm(head), p, p[-1] + extend * tail / np.linalg.norm(tail)])
        lo, hi = p[1:-1].min(0) - 110.0, p[1:-1].max(0) + 110.0
        nx, ny = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1
        xs = torch.linspace(float(lo[0]), float(lo[0] + (nx - 1) * res), nx, device=device)
        ys = torch.linspace(float(lo[1]), float(lo[1] + (ny - 1) * res), ny, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pts = torch.tensor(p, dtype=torch.float32, device=device)
        best = torch.full((ny, nx), 1e9, device=device)
        for a, b in zip(pts[:-1], pts[1:]):
            ab = b - a
            u = (((gx - a[0]) * ab[0] + (gy - a[1]) * ab[1]) / (ab @ ab)).clamp(0, 1)
            best = torch.minimum(best, torch.hypot(gx - a[0] - u * ab[0], gy - a[1] - u * ab[1]))
        self.field = best[None, None]
        self.lo = torch.tensor(lo, dtype=torch.float32, device=device)
        self.span = torch.tensor([(nx - 1) * res, (ny - 1) * res], dtype=torch.float32, device=device)
        self.wall = wall

    def dist(self, xy):
        g = (xy - self.lo) / self.span * 2 - 1
        outside = (g.abs() > 1).any(-1)
        d = F.grid_sample(self.field, g[None, None], mode="bilinear", align_corners=True)[0, 0, 0]
        return torch.where(outside, torch.full_like(d, 1e4), d)

    def trace(self, origin, dirs, max_range=100.0, steps=28):
        """Ray length (in units of |dirs|) at which each ray leaves the corridor."""
        horiz = dirs[:, :2].norm(dim=1).clamp_min(1e-6)
        s = torch.zeros_like(horiz)
        for _ in range(steps):
            d = self.dist(origin[:2] + s[:, None] * dirs[:, :2])
            gap = self.wall - d
            s = torch.where((gap > 0.05) & (s * horiz < max_range), s + gap.clamp_min(0.1) / horiz, s)
        return torch.where(s * horiz >= max_range, torch.full_like(s, 1e4), s)


def _yaw_matrix(yaw, device):
    c, s = np.cos(yaw), np.sin(yaw)
    return torch.tensor([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=torch.float32, device=device)


class Renderer:
    def __init__(self, masks=None, ground=1.9, wall=12.0, wall_height=14.0, device="cuda", road_only=False):
        self.road_only = road_only    # e8, 4 Dec: ground plane only inside the corridor (road band), all else at infinity
        """masks: {cam: HxW bool array, True = own vehicle} at any resolution with the camera's aspect ratio."""
        self.device, self.ground, self.wall, self.wall_height = device, ground, wall, wall_height
        w, h = OUT_W * SS, OUT_H * SS
        self.masks = {}
        for cam in CAMS:
            m = masks[cam] if masks else np.zeros((h, w), bool)
            self.masks[cam] = torch.from_numpy(np.asarray(m, np.float32)).to(device)[None, None]
        v, u = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                              torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
        # supersampled pixel centres expressed in source-image pixel coordinates
        self.u = ((u + 0.5) * (SRC_W / w) - 0.5).reshape(-1)
        self.v = ((v + 0.5) * (SRC_H / h) - 0.5).reshape(-1)

    def _surface_points(self, cam, pos, yaw, corridor):
        fx, cx, cy, R, t = calib(cam, self.device)
        d_cam = torch.stack([(self.u - cx) / fx, (self.v - cy) / fx, torch.ones_like(self.u)], 1)
        Y = _yaw_matrix(yaw, self.device)
        dirs = d_cam @ R @ Y.T                        # camera -> ego -> world
        origin = Y @ (-(R.T @ t)) + torch.tensor([pos[0], pos[1], 0.0], dtype=torch.float32, device=self.device)
        s = corridor.trace(origin, dirs)
        too_high = origin[2] + s * dirs[:, 2] > self.wall_height
        s = torch.where(too_high, torch.full_like(s, 1e4), s)
        down = dirs[:, 2] < -1e-5
        s_ground = torch.where(down, (-self.ground - origin[2]) / dirs[:, 2].clamp_max(-1e-5), torch.full_like(s, 1e4))
        if self.road_only:
            s = torch.where(s_ground < corridor.trace(origin, dirs), s_ground, torch.full_like(s, 1e4))
        else:
            s = torch.minimum(s, s_ground)
        return origin + s[:, None] * dirs

    def _sample(self, points, cam, src, mask, pos, yaw, feather):
        fx, cx, cy, R, t = calib(cam, self.device)
        Y = _yaw_matrix(yaw, self.device)
        ego = (points - torch.tensor([pos[0], pos[1], 0.0], dtype=torch.float32, device=self.device)) @ Y
        pc = ego @ R.T + t
        z = pc[:, 2]
        front = z > 0.3
        u = fx * pc[:, 0] / z.clamp_min(0.3) + cx
        v = fx * pc[:, 1] / z.clamp_min(0.3) + cy
        edge = torch.minimum(torch.minimum(u, SRC_W - 1 - u), torch.minimum(v, SRC_H - 1 - v))
        alpha = (edge / feather).clamp(0, 1) * front
        grid = torch.stack([(u + 0.5) / SRC_W * 2 - 1, (v + 0.5) / SRC_H * 2 - 1], 1)[None, None]
        alpha = alpha * (F.grid_sample(mask, grid, align_corners=False)[0, 0, 0] < 0.01)
        col = F.grid_sample(src, grid.half(), mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0]
        return col.float(), alpha

    @torch.no_grad()
    def render(self, cam, sources, past_pos, past_yaw, pos, yaw, corridor, now=20):
        """One 3x568x876 frame of `cam` as seen from pose (pos, yaw). Only sources with index <= now are used."""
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
            overlap = (left < 0.5) & (a > 0.5)          # already filled and also seen by this source
            if int(overlap.sum()) > 2000:               # match exposure / white balance before borrowing
                have = out[:, overlap].sum(1) / (1 - left[overlap]).sum()
                gain = (have / col[:, overlap].mean(1).clamp_min(1e-3)).clamp(0.6, 1.6)
                col = (col * gain[:, None]).clamp(0, 1)
            take = left * a
            out += col * take
            left -= take
            if float(left.max()) < 1e-3:
                break
        if float(left.max()) >= 1e-3:   # nothing sees it: clamp the nearest border of the same camera at `now`
            col, _ = self._sample(pts, cam, sources[(cam, now)], self.masks[cam], past_pos[now], past_yaw[now], 1.0)
            out += col * left
        img = out.reshape(1, 3, OUT_H * SS, OUT_W * SS)
        img = F.avg_pool2d(img, SS)[0]
        own = F.interpolate(self.masks[cam], size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)[0]
        still = F.interpolate(sources[(cam, now)].float(), size=(OUT_H, OUT_W), mode="area")[0]
        return (img * (1 - own) + still * own).clamp(0, 1)


def to_uint8(img):
    return (img * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
