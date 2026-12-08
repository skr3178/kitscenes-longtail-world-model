"""Local approximation of the board's ego-motion coherence (EMC).

Official description (challenge/space/src/about.py, "Ego-motion coherence"): optical flow -> yaw from the front and rear
cameras (must agree), speed from the four side cameras -> recovered ego path; both the planned and the recovered path
are split into 0-3 s and 3-5 s, each segment gets a steering and an acceleration class with the published e2e
heuristics (copied verbatim at run time from challenge/space/src/e2e/about.py); a class matches only if the segment
mean speeds pass (min + 0.5) / (max + 0.5) >= 0.5. 4 classes a scene. Board normalises by real reference videos.

Our guesses (organisers' code is private): OpenCV DIS flow at 876x568; yaw from a vertical strip around the focus of
expansion of the front/rear camera (translation flow is ~0 there whatever the depth); speed from ground-plane pixels
of the side cameras after removing the yaw flow; ground height H below the ego origin (fit it on real footage with
`fit`); segments = frames 0-14 and 14-24 on both 25-point paths (0.2-3.0 s, 3.0-5.0 s).

Usage:
  python emc_local.py prep-real VAL_PARQUET VAL_FUTURE_PARQUET OUTDIR   # real future footage + expert paths as a "submission"
  python emc_local.py score SUBDIR [--traj FILE] [--ids a b] [--H 2.0] [--json out.json]
  python emc_local.py fit SUBDIR                                       # ground height that makes real speeds match
"""
import argparse
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from ego_mask import masks as ego_masks
from warp_render import _CAL, CAMS, OUT_H, OUT_W, SRC_H, SRC_W

SCALE = SRC_W / OUT_W          # 4.0
SIDE = ("front_left", "front_right", "rear_left", "rear_right")
STEP = 4                       # pixel grid step used for fitting

# --- the official class heuristics, taken verbatim from the e2e page -------------------------------------------
_src = (HERE.parent / "challenge/space/src/e2e/about.py").read_text()
_ns = {"np": np}
for _name in ("classify_overall_acceleration", "classify_steering_by_lateral_offset"):
    exec(re.search(rf"^def {_name}\(.*?(?=^def |\Z)", _src, re.S | re.M).group(0), _ns)
classify_acc, classify_steer = _ns["classify_overall_acceleration"], _ns["classify_steering_by_lateral_offset"]
SEGMENTS = ((0, 15), (14, 25))   # frame index ranges: 0.2-3.0 s and 3.0-5.0 s


def segment_classes(xy):
    out = []
    for a, b in SEGMENTS:
        s = xy[a:b]
        speed = np.linalg.norm(np.diff(s, axis=0), axis=1).mean() / 0.2
        steer = classify_steer(s[:, 0], s[:, 1]) if np.linalg.norm(s[1] - s[0]) > 1e-6 else "steer straight"
        out.append(dict(steer=steer, acc=classify_acc(s[:, 0], s[:, 1]), speed=float(speed)))
    return out


def match(planned, recovered):
    """Number of matching classes (0-4) and per-segment detail."""
    n, det = 0, []
    for p, r in zip(segment_classes(planned), segment_classes(recovered)):
        ok_speed = (min(p["speed"], r["speed"]) + 0.5) / (max(p["speed"], r["speed"]) + 0.5) >= 0.5
        m_s, m_a = ok_speed and p["steer"] == r["steer"], ok_speed and p["acc"] == r["acc"]
        n += m_s + m_a
        det.append(dict(planned=p, recovered=r, speed_ok=bool(ok_speed), steer_ok=bool(m_s), acc_ok=bool(m_a)))
    return n, det


# --- camera geometry at output resolution ----------------------------------------------------------------------
class Cam:
    def __init__(self, name, mask):
        fx, cx, cy, R, t = _CAL[name]
        self.fx, self.cx, self.cy, self.R, self.t = fx, cx, cy, np.array(R), np.array(t)
        self.C = -self.R.T @ self.t                                   # camera centre in the ego frame
        v, u = np.mgrid[STEP // 2:OUT_H:STEP, STEP // 2:OUT_W:STEP]
        keep = ~mask[v, u]
        self.u, self.v = u[keep].astype(float), v[keep].astype(float)
        us, vs = (self.u + 0.5) * SCALE - 0.5, (self.v + 0.5) * SCALE - 0.5
        d_cam = np.stack([(us - cx) / fx, (vs - cy) / fx, np.ones_like(us)], 1)
        self.d = d_cam @ self.R                                       # = (R^T d_cam^T)^T, ego-frame ray directions
        self.d /= np.linalg.norm(self.d, axis=1, keepdims=True)
        foe = self.project(self.C[None] + np.array([[100.0 if name.startswith("front") else -100.0, 0, 0]]))
        self.foe_u = float(foe[0, 0])

    def project(self, P):
        pc = P @ self.R.T + self.t
        z = np.maximum(pc[:, 2], 1e-3)
        us, vs = self.fx * pc[:, 0] / z + self.cx, self.fx * pc[:, 1] / z + self.cy
        return np.stack([(us + 0.5) / SCALE - 0.5, (vs + 0.5) / SCALE - 0.5], 1)

    def rot_basis(self, P, delta=0.01):
        """Image flow per radian of ego yaw (left positive) for ego-frame points P."""
        c, s = np.cos(delta), np.sin(delta)
        Rz_inv = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])        # points rotate by -delta when the ego turns +delta
        return (self.project(P @ Rz_inv.T) - self.project(P)) / delta

    def setup(self, H):
        far = self.C[None] + 1000.0 * self.d
        self.g_rot = self.rot_basis(far)
        strip = (np.abs(self.u - self.foe_u) < 50) & (self.d[:, 2] > -0.15)
        self.strip = strip & (np.abs(self.g_rot[:, 0]) > 1e-3)
        down = self.d[:, 2] < -0.08
        s = np.where(down, (-H - self.C[2]) / np.minimum(self.d[:, 2], -1e-6), np.inf)
        P = self.C[None] + s[:, None] * self.d
        dist = np.hypot(P[:, 0], P[:, 1])
        self.ground = down & (dist > 2.5) & (dist < 25.0)
        Pg = P[self.ground]
        self.g_fwd = self.project(Pg - np.array([1.0, 0, 0])) - self.project(Pg)   # flow per metre forward
        self.g_rot_ground = self.rot_basis(Pg)


def wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, cw[-1] / 2)])


def read_gray(path):
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, OUT_H, OUT_W)


_DIS = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)


def flows(frames):
    return [_DIS.calc(frames[k], frames[k + 1], None) for k in range(len(frames) - 1)]


def recover(scene_dir, cams):
    """Recovered 25-point path (frame 0 at the origin, heading +x) and per-step diagnostics."""
    F = {c: flows(read_gray(scene_dir / f"{c}.mp4")) for c in CAMS}
    n = len(F["front"])
    yaw_f, yaw_r, dist = np.zeros(n), np.zeros(n), np.zeros(n)
    per_cam = {c: np.zeros(n) for c in SIDE}
    for k in range(n):
        for name, arr in (("front", yaw_f), ("rear", yaw_r)):
            cam = cams[name]
            fl = F[name][k][cam.v.astype(int), cam.u.astype(int)][cam.strip]
            g = cam.g_rot[cam.strip]
            arr[k] = wmedian(fl[:, 0] / g[:, 0], np.abs(g[:, 0]))
        delta = 0.5 * (yaw_f[k] + yaw_r[k])
        for name in SIDE:
            cam = cams[name]
            idx = cam.ground
            fl = F[name][k][cam.v[idx].astype(int), cam.u[idx].astype(int)] - delta * cam.g_rot_ground
            g = cam.g_fwd
            gg = (g * g).sum(1)
            ok = gg > 0.25
            per_cam[name][k] = wmedian((fl[ok] * g[ok]).sum(1) / gg[ok], gg[ok]) if ok.sum() > 20 else np.nan
        dist[k] = np.nanmedian([per_cam[c][k] for c in SIDE])
    yaw = 0.5 * (yaw_f + yaw_r)
    head = np.concatenate([[0.0], np.cumsum(yaw)])
    mid = 0.5 * (head[:-1] + head[1:])
    steps = np.stack([np.cos(mid), np.sin(mid)], 1) * np.nan_to_num(dist)[:, None]
    xy = np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)])
    return xy, dict(yaw_front=yaw_f.tolist(), yaw_rear=yaw_r.tolist(), dist=dist.tolist(),
                    per_cam={c: per_cam[c].tolist() for c in SIDE})


def load_traj(path):
    return {json.loads(l)["scenario_id"]: np.array(json.loads(l)["future_trajectory"], float) for l in open(path)}


def make_cams(H):
    m = ego_masks(scale=1, grow=6)
    cams = {c: Cam(c, m[c]) for c in CAMS}
    for c in cams.values():
        c.setup(H)
    return cams


def score(args):
    sub = Path(args.sub)
    traj = load_traj(args.traj or sub / "trajectories.jsonl")
    ids = args.ids or sorted(p.name for p in (sub / "videos").iterdir() if p.is_dir() and p.name in traj)
    cams = make_cams(args.H)
    total, res = 0, {}
    for sid in ids:
        d = sub / "videos" / sid
        if not all((d / f"{c}.mp4").exists() for c in CAMS):
            print(sid, "missing cameras -> 0/4"); res[sid] = dict(matches=0); continue
        planned = traj[sid]
        rec, diag = recover(d, cams)
        n, det = match(planned, rec)
        total += n
        sp_p = np.linalg.norm(np.diff(planned, axis=0), axis=1).sum() / 4.8
        sp_r = np.linalg.norm(np.diff(rec, axis=0), axis=1).sum() / 4.8
        dyaw = np.degrees(np.sum(diag["yaw_front"])), np.degrees(np.sum(diag["yaw_rear"]))
        h_p = np.degrees(np.arctan2(*(planned[-1] - planned[-2])[::-1]) - np.arctan2(*(planned[1] - planned[0])[::-1]))
        print(f"{sid} {n}/4 | speed planned {sp_p:5.1f} recovered {sp_r:5.1f} m/s | heading change planned {h_p:6.1f}° "
              f"recovered front {dyaw[0]:6.1f}° rear {dyaw[1]:6.1f}° | "
              + " ; ".join(f"{s['planned']['steer'][6:]}/{s['recovered']['steer'][6:]}, {s['planned']['acc'][:14]}/{s['recovered']['acc'][:14]}"
                           + ("" if s["speed_ok"] else " SPEED✗") for s in det), flush=True)
        res[sid] = dict(matches=n, detail=det, recovered=rec.round(3).tolist(), diag=diag)
    raw = total / (4 * len(ids))
    print(f"raw EMC {raw:.3f} over {len(ids)} scenes (H = {args.H} m)")
    if args.json:
        Path(args.json).write_text(json.dumps(dict(raw=raw, H=args.H, scenes=res), indent=1))


def fit(args):
    """Ground height H that makes recovered speed match the planned (here: real expert) speed, median over scenes."""
    sub = Path(args.sub)
    traj = load_traj(sub / "trajectories.jsonl")
    cams = make_cams(1.0)
    ratios = []
    for sid in sorted(traj):
        rec, _ = recover(sub / "videos" / sid, cams)
        sp_p = np.linalg.norm(np.diff(traj[sid], axis=0), axis=1).sum()
        sp_r = np.linalg.norm(np.diff(rec, axis=0), axis=1).sum()
        if sp_p > 10:
            ratios.append(sp_p / sp_r)
            print(sid, f"planned {sp_p:.1f} m, recovered at H=1 {sp_r:.2f} m -> H {sp_p / sp_r:.2f}", flush=True)
    print(f"H median {np.median(ratios):.2f} m (spread {np.percentile(ratios, 25):.2f}-{np.percentile(ratios, 75):.2f})")


def prep_real(args):
    import pyarrow.parquet as pq
    from PIL import Image
    from video_io import write_mp4
    out = Path(args.out)
    fut = pq.read_table(args.future, columns=["scenario_id"] + [f"frames_camera_{c}" for c in CAMS]).to_pylist()
    ids = {r["scenario_id"] for r in fut}
    val = [r for r in pq.read_table(args.val, columns=["scenario_id", "trajectory"]).to_pylist() if r["scenario_id"] in ids]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "trajectories.jsonl", "w") as f:
        for r in sorted(val, key=lambda r: r["scenario_id"]):
            xy = np.asarray(r["trajectory"]["expert_like"], float)[:, :2]
            f.write(json.dumps({"scenario_id": r["scenario_id"], "future_trajectory": xy.round(3).tolist()}) + "\n")
    for r in fut:
        for c in CAMS:
            frames = [np.asarray(Image.open(io.BytesIO(x["bytes"])).convert("RGB").resize((OUT_W, OUT_H), Image.LANCZOS))
                      for x in r[f"frames_camera_{c}"]]
            write_mp4(frames, out / "videos" / r["scenario_id"] / f"{c}.mp4")
        print("real", r["scenario_id"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("prep-real"); a.add_argument("val"); a.add_argument("future"); a.add_argument("out")
    a = sp.add_parser("score"); a.add_argument("sub"); a.add_argument("--traj"); a.add_argument("--ids", nargs="+")
    a.add_argument("--H", type=float, default=2.0); a.add_argument("--json")
    a = sp.add_parser("fit"); a.add_argument("sub")
    args = ap.parse_args()
    {"prep-real": prep_real, "score": score, "fit": fit}[args.cmd](args)
