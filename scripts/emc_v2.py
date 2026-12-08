"""EMC estimator v2 (CPU only): direct photometric search instead of optical flow.

The board's code is private. Its description (challenge/space/src/about.py, "Ego-motion coherence"): recover ego-motion
from the videos; yaw from the front and rear cameras (must agree), speed from the four side cameras; split planned and
recovered path into 0-3 s and 3-5 s; one steering and one acceleration class per segment with the published e2e
heuristics; a class matches only if the segment mean speeds pass (min + 0.5) / (max + 0.5) >= 0.5; 4 classes a scene;
normalised by real reference videos, clamped at 1.0.

Why v2: scripts/emc_local.py (30 Nov) used OpenCV DIS flow, which loses 100+ px side-camera motion (recovered 0.1-1.8 m/s
for 8-31 m/s) and often failed on the front camera's yaw. Here each frame pair is solved by a 1-D search:
  yaw   (front, rear): far-field points near the focus of expansion; the next frame is sampled where a pure rotation
                       by the candidate yaw puts them; best zero-mean normalised correlation wins.
  speed (4 sides):     ground-plane points (height H below the ego origin); the next frame is sampled where the
                       candidate forward step (and the yaw found above) puts them; same score.
Both are coarse-to-fine over blur levels, so large motion is found at the coarse level.

Usage:
  emc_v2.py score --videos DIR [--cam-dir front=DIR2 ...] --traj FILE [--ids a b | --ids-file F] [--H 1.9]
                  [--jobs 8] [--json out.json] [--tag name]
     DIR holds <sid>/<cam>.mp4 (or DIR/videos/<sid>/<cam>.mp4). --cam-dir replaces single cameras (hybrid entries).
  emc_v2.py fit --videos DIR --traj FILE      # ground height that makes recovered speed match the given (real) path
"""
import argparse
import json
import os
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from ego_mask import masks as ego_masks  # noqa: E402  (PIL only)

CAMS = ("front", "front_left", "front_right", "rear", "rear_left", "rear_right")
SIDE = ("front_left", "front_right", "rear_left", "rear_right")
SRC_W, OUT_W, OUT_H = 3504, 876, 568
SCALE = SRC_W / OUT_W
# calibration: single source of truth is warp_render._CAL (read as text, so torch is not imported here)
_CAL = eval(re.search(r"^_CAL = (\{.*?^\})", (HERE / "warp_render.py").read_text(), re.S | re.M).group(1))

# official class heuristics, verbatim from the e2e page
_src = (ROOT / "challenge/space/src/e2e/about.py").read_text()
_ns = {"np": np}
for _name in ("classify_overall_acceleration", "classify_steering_by_lateral_offset"):
    exec(re.search(rf"^def {_name}\(.*?(?=^def |\Z)", _src, re.S | re.M).group(0), _ns)
classify_acc, classify_steer = _ns["classify_overall_acceleration"], _ns["classify_steering_by_lateral_offset"]
SEGMENTS = ((0, 15), (14, 25))  # frames 0.2-3.0 s and 3.0-5.0 s


def segment_classes(xy):
    out = []
    for a, b in SEGMENTS:
        s = xy[a:b]
        speed = np.linalg.norm(np.diff(s, axis=0), axis=1).mean() / 0.2
        steer = classify_steer(s[:, 0], s[:, 1]) if np.linalg.norm(s[1] - s[0]) > 1e-6 else "steer straight"
        out.append(dict(steer=steer, acc=classify_acc(s[:, 0], s[:, 1]), speed=float(speed)))
    return out


def match(planned, recovered, yaw_ok=(True, True)):
    n, det = 0, []
    for p, r, yo in zip(segment_classes(planned), segment_classes(recovered), yaw_ok):
        ok_speed = (min(p["speed"], r["speed"]) + 0.5) / (max(p["speed"], r["speed"]) + 0.5) >= 0.5
        m_s, m_a = ok_speed and p["steer"] == r["steer"], ok_speed and p["acc"] == r["acc"]
        n += m_s + m_a
        det.append(dict(planned=p, recovered=r, speed_ok=bool(ok_speed), steer_ok=bool(m_s), acc_ok=bool(m_a),
                        yaw_agree=bool(yo)))
    return int(n), det


# ---------------------------------------------------------------------------------------------------------------
class Cam:
    def __init__(self, name, mask, H, step=3):
        fx, cx, cy, R, t = _CAL[name]
        self.name, self.fx, self.cx, self.cy = name, fx, cx, cy
        self.R, self.t = np.array(R, float), np.array(t, float)
        self.C = -self.R.T @ self.t
        self.mask = mask
        v, u = np.mgrid[step // 2:OUT_H:step, step // 2:OUT_W:step]
        keep = ~mask[v, u]
        u, v = u[keep].astype(np.float64), v[keep].astype(np.float64)
        us, vs = (u + 0.5) * SCALE - 0.5, (v + 0.5) * SCALE - 0.5
        d = np.stack([(us - cx) / fx, (vs - cy) / fx, np.ones_like(us)], 1) @ self.R
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        fwd = 1.0 if name.startswith("front") else -1.0
        axis = self.R[2]                                   # optical axis in the ego frame
        elev = np.degrees(np.arcsin(d[:, 2]))
        # far field: around the horizon and above, near the travel direction (front/rear only use this)
        az_travel = np.degrees(np.arctan2(d[:, 1], d[:, 0] * fwd))   # angle from +x (front) or -x (rear)
        far = (elev > -1.0) & (elev < 22.0) & (np.abs(az_travel) < 28.0)
        self.far_uv = np.stack([u[far], v[far]], 1).astype(np.float32)
        self.far_P = self.C[None] + 1000.0 * d[far]
        # ground plane
        down = d[:, 2] < -0.05
        s = np.where(down, (-H - self.C[2]) / np.minimum(d[:, 2], -1e-6), np.inf)
        P = self.C[None] + s[:, None] * d
        dist = np.hypot(P[:, 0], P[:, 1])
        g = down & (dist > 3.0) & (dist < 20.0)
        self.g_uv = np.stack([u[g], v[g]], 1).astype(np.float32)
        self.g_P = P[g]
        self.axis = axis

    def project(self, P):
        pc = P @ self.R.T + self.t
        z = pc[:, 2]
        zz = np.maximum(z, 1e-3)
        us, vs = self.fx * pc[:, 0] / zz + self.cx, self.fx * pc[:, 1] / zz + self.cy
        return ((us + 0.5) / SCALE - 0.5).astype(np.float32), ((vs + 0.5) / SCALE - 0.5).astype(np.float32), z


def move(P, dist, yaw):
    """Ego-frame coordinates at k+1 of static points P given at k, after a forward step `dist` and a left yaw `yaw`."""
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.array([dist * np.cos(yaw / 2), dist * np.sin(yaw / 2), 0.0])
    Q = P - T
    return np.stack([c * Q[:, 0] + s * Q[:, 1], -s * Q[:, 0] + c * Q[:, 1], Q[:, 2]], 1)


def zncc(a, b, ok, min_n):
    if ok.sum() < min_n:
        return -1.0
    a, b = a[ok], b[ok]
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 1e-6 else -1.0


def sample(img, u, v, scale=1.0):
    if scale != 1.0:
        u, v = (u + 0.5) * scale - 0.5, (v + 0.5) * scale - 0.5
    return cv2.remap(img, np.ascontiguousarray(u, np.float32).reshape(-1, 1), np.ascontiguousarray(v, np.float32).reshape(-1, 1),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel()


def refine_peak(xs, ys):
    i = int(np.argmax(ys))
    if 0 < i < len(xs) - 1:
        y0, y1, y2 = ys[i - 1], ys[i], ys[i + 1]
        den = y0 - 2 * y1 + y2
        if den < -1e-9:
            return float(xs[i] + 0.5 * (y0 - y2) / den * (xs[1] - xs[0])), float(y1)
    return float(xs[i]), float(ys[i])


# (blur px at full size, image scale, search step, half-range of the refinement; None = full range)
YAW_LEVELS = ((8.0, 0.25, 0.012, None), (3.0, 0.5, 0.003, 0.018), (1.5, 1.0, 0.0006, 0.004))
YAW_RANGE = (-0.20, 0.20)
DIST_LEVELS = ((8.0, 0.25, 0.25, None), (4.0, 0.5, 0.06, 0.4), (1.5, 1.0, 0.012, 0.09))
DIST_RANGE = (-1.0, 8.5)
WIN = 4            # frames on each side used to find content that is fixed on the lens
STATIC_K = 1.0     # a pixel is "fixed" if |temporal median| > STATIC_K * temporal spread
STATIC_FRAC = 0.6  # a step is "standing still" if this share of the textured points is fixed


class Clip:
    """Band-passed frame stacks of one camera at each search level, plus per-step masks of fixed content."""

    def __init__(self, frames, levels):
        self.A, self.M, self.scale = [], [], []
        for sig, scale, _step, _half in levels:
            st = []
            for f in frames:
                g = f.astype(np.float32)
                if scale != 1.0:
                    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                s_ = sig * scale
                st.append(cv2.GaussianBlur(g, (0, 0), s_) - cv2.GaussianBlur(g, (0, 0), s_ * 5))
            A = np.stack(st)
            if scale < 1.0 or not self.M:
                M = np.empty((len(A) - 1,) + A.shape[1:], bool)
                for k in range(len(A) - 1):
                    w = A[max(0, k - WIN + 1):k + WIN + 1]
                    med = np.median(w, axis=0)
                    spread = np.sqrt(((w - med) ** 2).mean(axis=0)) + 0.5
                    M[k] = np.abs(med) > STATIC_K * spread
            else:   # full size: reuse the half-size mask
                M = np.stack([cv2.resize(m.astype(np.uint8), (A.shape[2], A.shape[1]), interpolation=cv2.INTER_NEAREST) > 0
                              for m in self.M[-1]])
            self.A.append(A); self.M.append(M); self.scale.append(scale)


R_STILL = 0.04     # frame-to-frame change (share of image energy) below which a camera is standing still


def search(cam, uv, P, clip, k, levels, full_range, fixed, which, min_frac=0.25, mask_fixed=False):
    """Coarse-to-fine 1-D search for step k -> k+1. which='yaw' (fixed = dist) or 'dist' (fixed = yaw).
    mask_fixed: leave out points whose content does not change over time (lens drops, and lane lines or kerbs that
    run along the travel direction and so look the same at every speed).
    Returns (value, score, change_ratio, fixed_share)."""
    centre, best, change, fshare = None, -1.0, 1.0, 0.0
    for li, (sig, scale, step, half) in enumerate(levels):
        A, M = clip.A[li], clip.M[li]
        a_vals = sample(A[k], uv[:, 0], uv[:, 1], scale)
        src_ok = np.ones(len(uv), bool)
        if mask_fixed or li == 0:
            us, vs = (uv[:, 0] + 0.5) * scale - 0.5, (uv[:, 1] + 0.5) * scale - 0.5
            ui = np.clip(np.round(us).astype(int), 0, A.shape[2] - 1)
            vi = np.clip(np.round(vs).astype(int), 0, A.shape[1] - 1)
            fixed_px = M[k][vi, ui]
            if li == 0:
                b_same = sample(A[k + 1], uv[:, 0], uv[:, 1], scale)
                change = float(((b_same - a_vals) ** 2).mean() / ((a_vals ** 2).mean() + (b_same ** 2).mean() + 1e-6))
                fshare = float(fixed_px.mean())
                if mask_fixed and change < R_STILL:
                    return 0.0, 1.0, change, fshare
            if mask_fixed and (~fixed_px).sum() >= 400:
                src_ok = ~fixed_px
        min_n = max(120, int(min_frac * src_ok.sum()))
        lo, hi = (full_range if half is None else (centre - half, centre + half))
        xs = np.arange(lo, hi + 1e-9, step)
        ys = np.empty(len(xs))
        for i, x in enumerate(xs):
            d_, y_ = (fixed, x) if which == "yaw" else (x, fixed)
            u2, v2, z = cam.project(move(P, d_, y_))
            ok = src_ok & (z > 0.1) & (u2 >= 1) & (u2 <= OUT_W - 2) & (v2 >= 1) & (v2 <= OUT_H - 2)
            if ok.sum() < min_n:
                ys[i] = -1.0
                continue
            ui2, vi2 = np.clip(np.round(u2).astype(int), 0, OUT_W - 1), np.clip(np.round(v2).astype(int), 0, OUT_H - 1)
            ok &= ~cam.mask[vi2, ui2]
            ys[i] = zncc(a_vals, sample(A[k + 1], u2, v2, scale), ok, min_n)
        centre, best = refine_peak(xs, ys)
    return centre, best, change, fshare


def read_gray(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf", f"scale={OUT_W}:{OUT_H}:flags=area",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, OUT_H, OUT_W)


def smooth(x, med=5, avg=3):
    x = np.asarray(x, float)
    n = len(x)
    if np.isnan(x).all():
        return np.zeros(n)
    idx = np.where(~np.isnan(x))[0]
    x = np.interp(np.arange(n), idx, x[idx])
    if med > 1:
        h = med // 2
        x = np.array([np.median(x[max(0, i - h):i + h + 1]) for i in range(n)])
    if avg > 1:
        h = avg // 2
        x = np.array([x[max(0, i - h):i + h + 1].mean() for i in range(n)])
    return x


_CAMS = {}


def get_cams(H):
    if H not in _CAMS:
        m = ego_masks(scale=1, grow=6)
        _CAMS[H] = {c: Cam(c, m[c], H) for c in CAMS}
    return _CAMS[H]


def cost_curve(cam, uv, P, img_a, img_b, scale, cands, yaw, src_ok=None, min_frac=0.12):
    """Match score for each candidate forward step: frame k sampled at the points, frame k+1 where they move to."""
    a_vals = sample(img_a, uv[:, 0], uv[:, 1], scale)
    if src_ok is None:
        src_ok = np.ones(len(uv), bool)
    min_n = max(120, int(min_frac * src_ok.sum()))
    ys = np.full(len(cands), -1.0)
    for i, x in enumerate(cands):
        u2, v2, z = cam.project(move(P, x, yaw))
        ok = src_ok & (z > 0.1) & (u2 >= 1) & (u2 <= OUT_W - 2) & (v2 >= 1) & (v2 <= OUT_H - 2)
        if ok.sum() < min_n:
            continue
        ui2, vi2 = np.clip(np.round(u2).astype(int), 0, OUT_W - 1), np.clip(np.round(v2).astype(int), 0, OUT_H - 1)
        ok &= ~cam.mask[vi2, ui2]
        ys[i] = zncc(a_vals, sample(img_b, u2, v2, scale), ok, min_n)
    return ys


def median_sets(k, n_frames=25, m=4):
    """Two disjoint sets of neighbouring frames (not k, k+1): one to clean frame k, one to clean frame k+1."""
    past = [j for j in range(k - 1, k - 1 - m, -1) if j >= 0]
    fut = [j for j in range(k + 2, k + 2 + m) if j < n_frames]
    if len(past) >= 3 and len(fut) >= 3:
        return past, fut
    if len(past) < 3:
        return list(range(k + 2, k + 2 + m)), list(range(k + 2 + m, k + 2 + 2 * m))
    return list(range(k - 1 - m, k - 1 - 2 * m, -1)), list(range(k - 1, k - 1 - m, -1))


D_STEP = 1.0 / 12
D_GRID = np.arange(-0.5, 8.5 + 1e-9, D_STEP)
D_LOW = np.abs(D_GRID) <= 0.75     # where the "nearly standing" branch may vote
RAW_MIN = 0.45                     # ... and only with a match this good (lens drops give 0.2-0.3)
SMOOTH_PEN = 1.0                   # Viterbi penalty per metre of step-to-step change
MAX_JUMP = 0.5                     # largest allowed change of the forward step between frames (m)


def side_scores(cam, clip, li, k, cands, yaw, low=None, zero_gate=1.0):
    """Sum of the two evidence branches for one side camera, one step, at search level li.
    Branch 1 (any speed): both frames cleaned of content that stays fixed in the image, then matched.
    Branch 2 (|step| <= 0.75 m): plain match, counted only by how much it stands out within that range, so a flat
    ridge from lane lines or lens drops gives no vote; votes for "not moving" are scaled by zero_gate."""
    A, M, scale = clip.A[li], clip.M[li], clip.scale[li]
    sa, sb = median_sets(k)
    key = (li, tuple(sa), tuple(sb))
    if key not in clip.cache:
        clip.cache[key] = (np.median(A[sa], axis=0), np.median(A[sb], axis=0))
    ma, mb = clip.cache[key]
    uv, P = cam.g_uv, cam.g_P
    y_med = cost_curve(cam, uv, P, A[k] - ma, A[k + 1] - mb, scale, cands, yaw)
    out = np.maximum(y_med, 0.0)
    if low is None:
        low = np.abs(cands) <= 0.75
    if low.any():
        us, vs = (uv[:, 0] + 0.5) * scale - 0.5, (uv[:, 1] + 0.5) * scale - 0.5
        fixed_px = M[k][np.clip(np.round(vs).astype(int), 0, A.shape[1] - 1), np.clip(np.round(us).astype(int), 0, A.shape[2] - 1)]
        src_ok = ~fixed_px if (~fixed_px).sum() >= 400 else None
        lo_c = np.arange(-0.75, 0.7501, D_STEP)                       # fixed reference range for the baseline
        y_ref = cost_curve(cam, uv, P, A[k], A[k + 1], scale, lo_c, yaw, src_ok)
        base = np.min(y_ref[y_ref > -1]) if (y_ref > -1).any() else 1.0
        y_raw = y_ref if (len(cands[low]) == len(lo_c) and np.allclose(cands[low], lo_c)) else \
            cost_curve(cam, uv, P, A[k], A[k + 1], scale, cands[low], yaw, src_ok)
        vote = np.where(y_raw >= RAW_MIN, np.maximum(y_raw - base - 0.1, 0.0) * 2.0, 0.0)
        i_pk = int(np.argmax(y_ref))
        if i_pk <= 1 or i_pk >= len(lo_c) - 2:      # still rising at the edge of the range: the true step lies outside it
            vote = np.zeros_like(vote)
        vote = np.where(np.abs(cands[low]) < 0.06, vote * zero_gate, vote)
        out[low] += vote
    return out


def fixed_share(cam, clip, k):
    """Share of the textured ground points whose content stays put over time (coarse level)."""
    A, M, scale = clip.A[0], clip.M[0], clip.scale[0]
    uv = cam.g_uv
    a_vals = sample(A[k], uv[:, 0], uv[:, 1], scale)
    us, vs = (uv[:, 0] + 0.5) * scale - 0.5, (uv[:, 1] + 0.5) * scale - 0.5
    fx = M[k][np.clip(np.round(vs).astype(int), 0, A.shape[1] - 1), np.clip(np.round(us).astype(int), 0, A.shape[2] - 1)]
    strong = np.abs(a_vals) > 0.5 * np.sqrt((a_vals ** 2).mean() + 1e-9)
    return float(fx[strong].mean()) if strong.sum() > 50 else 1.0


def viterbi(S):
    n, m = S.shape
    w = int(round(MAX_JUMP / D_STEP))
    best = S[0].copy()
    back = np.zeros((n, m), int)
    offs = np.arange(-w, w + 1)
    pen = SMOOTH_PEN * np.abs(offs) * D_STEP
    for k in range(1, n):
        cand = np.full((len(offs), m), -1e9)
        for oi, o in enumerate(offs):
            src = np.arange(m) - o
            ok = (src >= 0) & (src < m)
            cand[oi, ok] = best[src[ok]] - pen[oi]
        oi_best = cand.argmax(axis=0)
        back[k] = np.arange(m) - offs[oi_best]
        best = cand.max(axis=0) + S[k]
    path = np.zeros(n, int)
    path[-1] = int(best.argmax())
    for k in range(n - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return path


def recover(paths, H=1.9, min_score=0.15):
    """paths: {cam: mp4}. Returns recovered 25-point path and diagnostics."""
    cams = get_cams(H)
    frames = {c: read_gray(paths[c]) for c in CAMS}
    for c in CAMS:
        if len(frames[c]) != 25:
            raise ValueError(f"{paths[c]}: {len(frames[c])} frames")
    n = 24
    clips = {c: Clip(frames[c], YAW_LEVELS if c in ("front", "rear") else DIST_LEVELS[:2]) for c in CAMS}
    for c in SIDE:
        clips[c].cache = {}
    # --- yaw from the front and rear cameras
    yaw = {c: np.full(n, np.nan) for c in ("front", "rear")}
    yaw_sc = {c: np.zeros(n) for c in ("front", "rear")}
    for k in range(n):
        for c in ("front", "rear"):
            cam = cams[c]
            val, sc, _ch, _fs = search(cam, cam.far_uv, cam.far_P, clips[c], k, YAW_LEVELS, YAW_RANGE, 0.0, "yaw")
            yaw_sc[c][k] = sc
            if sc >= min_score:
                yaw[c][k] = val
    wts = np.stack([np.maximum(yaw_sc[c] - 0.4, 0.01) ** 2 * ~np.isnan(yaw[c]) for c in ("front", "rear")])
    vals = np.stack([np.nan_to_num(yaw[c]) for c in ("front", "rear")])
    yaw_mean = np.where(wts.sum(0) > 0, (wts * vals).sum(0) / np.maximum(wts.sum(0), 1e-12), np.nan)
    yaw_use = smooth(yaw_mean, med=3, avg=1)
    # --- forward step from the four side cameras: summed match curves, then one smooth path through them
    S = np.zeros((n, len(D_GRID)))
    per_cam_peak = {c: np.zeros(n) for c in SIDE}
    gate = np.ones(n)
    for k in range(n):
        fs = np.median([fixed_share(cams[c], clips[c], k) for c in SIDE])
        gate[k] = 1.0 if fs >= 0.70 else 0.25          # standing still needs most of the texture to stay put
        for c in SIDE:
            sc = side_scores(cams[c], clips[c], 0, k, D_GRID, float(yaw_use[k]), D_LOW, gate[k])
            S[k] += sc
            per_cam_peak[c][k] = D_GRID[int(sc.argmax())] if sc.max() > 0.1 else np.nan
    path = viterbi(S)
    d_coarse = D_GRID[path]
    d_fine, d_conf = np.zeros(n), np.zeros(n)
    for k in range(n):
        cands = d_coarse[k] + np.arange(-0.12, 0.1201, 0.02)
        tot = np.zeros(len(cands))
        for c in SIDE:
            tot += side_scores(cams[c], clips[c], 1, k, cands, float(yaw_use[k]), None, gate[k])
        d_fine[k], d_conf[k] = refine_peak(cands, tot) if tot.max() > 0.05 else (d_coarse[k], 0.0)
    d_s = np.maximum(smooth(d_fine, med=3, avg=3), 0.0)
    y_s = smooth(yaw_mean, med=3, avg=3)
    head = np.concatenate([[0.0], np.cumsum(y_s)])
    mid = 0.5 * (head[:-1] + head[1:])
    xy = np.vstack([[0.0, 0.0], np.cumsum(np.stack([np.cos(mid), np.sin(mid)], 1) * d_s[:, None], axis=0)])
    # front/rear agreement per segment: total heading change within 2 deg + 25 %
    agree = []
    for a, b in ((0, 14), (14, 24)):
        f, r = np.nansum(yaw["front"][a:b]), np.nansum(yaw["rear"][a:b])
        agree.append(bool(abs(f - r) <= np.radians(2.0) + 0.25 * max(abs(f), abs(r))))
    diag = dict(yaw_front=yaw["front"].tolist(), yaw_rear=yaw["rear"].tolist(), yaw_score_front=yaw_sc["front"].tolist(),
                yaw_score_rear=yaw_sc["rear"].tolist(), dist={c: per_cam_peak[c].tolist() for c in SIDE},
                dist_coarse=d_coarse.tolist(), dist_conf=d_conf.tolist(), evidence=S[np.arange(n), path].tolist(),
                dist_used=d_s.tolist(), yaw_used=y_s.tolist(), yaw_agree=agree, gate=gate.tolist())
    return xy, diag


def load_traj(path):
    return {json.loads(l)["scenario_id"]: np.array(json.loads(l)["future_trajectory"], float) for l in open(path)}


def scene_paths(args, sid):
    base = Path(args.videos)
    if (base / "videos").is_dir():
        base = base / "videos"
    p = {c: base / sid / f"{c}.mp4" for c in CAMS}
    for spec in args.cam_dir or []:
        c, d = spec.split("=", 1)
        p[c] = Path(d) / sid / f"{c}.mp4"
    return p


def _one(job):
    sid, paths, planned, H = job
    cv2.setNumThreads(1)
    try:
        if not all(Path(p).exists() for p in paths.values()):
            return sid, dict(matches=0, error="missing camera")
        rec, diag = recover(paths, H)
        n, det = match(planned, rec, diag["yaw_agree"])
        return sid, dict(matches=n, detail=det, recovered=np.round(rec, 3).tolist(), diag=diag)
    except Exception as e:  # keep the batch alive
        return sid, dict(matches=0, error=repr(e))


def nan_json(o):
    if isinstance(o, float) and (o != o):
        return None
    if isinstance(o, dict):
        return {k: nan_json(v) for k, v in o.items()}
    if isinstance(o, list):
        return [nan_json(v) for v in o]
    return o


def score(args):
    traj = load_traj(args.traj)
    if args.ids_file:
        ids = [l.split()[0] for l in open(args.ids_file) if l.strip()]
    else:
        base = Path(args.videos) / "videos" if (Path(args.videos) / "videos").is_dir() else Path(args.videos)
        ids = args.ids or sorted(p.name for p in base.iterdir() if p.is_dir() and p.name in traj)
    jobs = [(sid, scene_paths(args, sid), traj[sid], args.H) for sid in ids if sid in traj]
    res, total, strict = {}, 0, 0
    with Pool(args.jobs) as pool:
        for sid, r in pool.imap(_one, jobs):
            res[sid] = r
            total += r["matches"]
            if "error" in r:
                print(sid, "ERROR", r["error"], flush=True)
                continue
            det, dg = r["detail"], r["diag"]
            strict += sum((s["steer_ok"] and s["yaw_agree"]) + s["acc_ok"] for s in det)
            planned = traj[sid]
            hp = np.degrees(np.arctan2(*(planned[-1] - planned[-2])[::-1]) - np.arctan2(*(planned[1] - planned[0])[::-1]))
            hf, hr = np.degrees(np.nansum(dg["yaw_front"])), np.degrees(np.nansum(dg["yaw_rear"]))
            print(f"{sid} {r['matches']}/4 | " + " ; ".join(
                f"v {s['planned']['speed']:4.1f}/{s['recovered']['speed']:4.1f}{'' if s['speed_ok'] else ' SPEED✗'} "
                f"{s['planned']['steer'][6:]}/{s['recovered']['steer'][6:]}{'' if s['steer_ok'] else ' ✗'} "
                f"{s['planned']['acc'][:12]}/{s['recovered']['acc'][:12]}{'' if s['acc_ok'] else ' ✗'}" for s in det)
                + f" | heading plan {hp:6.1f} front {hf:6.1f} rear {hr:6.1f}", flush=True)
    nsc = len(jobs)
    raw = total / (4 * nsc) if nsc else 0.0
    print(f"[{args.tag}] raw EMC {raw:.3f} (strict yaw agreement {strict / (4 * nsc) if nsc else 0:.3f}) over {nsc} scenes, H = {args.H} m")
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(nan_json(dict(tag=args.tag, raw=raw, strict=strict / (4 * nsc) if nsc else 0,
                                                             H=args.H, scenes=res)), indent=1))


def fit(args):
    traj = load_traj(args.traj)
    base = Path(args.videos) / "videos" if (Path(args.videos) / "videos").is_dir() else Path(args.videos)
    ids = args.ids or sorted(p.name for p in base.iterdir() if p.is_dir() and p.name in traj)
    jobs = [(sid, scene_paths(args, sid), traj[sid], 1.0) for sid in ids]
    ratios = []
    with Pool(args.jobs) as pool:
        for sid, r in pool.imap(_one, jobs):
            if "error" in r:
                print(sid, "ERROR", r["error"]); continue
            sp_p = np.linalg.norm(np.diff(traj[sid], axis=0), axis=1).sum()
            sp_r = float(np.sum(r["diag"]["dist_used"]))
            if sp_p > 5 and sp_r > 0.2:
                ratios.append(sp_p / sp_r)
            print(sid, f"path {sp_p:6.1f} m, recovered at H=1: {sp_r:6.2f} m -> H {sp_p / max(sp_r, 1e-3):.2f}", flush=True)
    if ratios:
        print(f"H median {np.median(ratios):.2f} m (quartiles {np.percentile(ratios, 25):.2f}-{np.percentile(ratios, 75):.2f}, n={len(ratios)})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("score", "fit"):
        a = sp.add_parser(name)
        a.add_argument("--videos", required=True)
        a.add_argument("--cam-dir", action="append")
        a.add_argument("--traj", required=True)
        a.add_argument("--ids", nargs="+")
        a.add_argument("--ids-file")
        a.add_argument("--H", type=float, default=1.9)
        a.add_argument("--jobs", type=int, default=8)
        a.add_argument("--json")
        a.add_argument("--tag", default="")
    args = ap.parse_args()
    {"score": score, "fit": fit}[args.cmd](args)
