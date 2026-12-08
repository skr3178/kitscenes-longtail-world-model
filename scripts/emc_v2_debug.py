"""Debug helper for emc_v2: per-step table for one scene."""
import sys
import numpy as np
sys.path.insert(0, "scripts")
import emc_v2 as E

sub, sid = sys.argv[1], sys.argv[2]
H = float(sys.argv[3]) if len(sys.argv) > 3 else 1.9
traj = E.load_traj(f"{sub}/trajectories.jsonl")[sid]
paths = {c: f"{sub}/videos/{sid}/{c}.mp4" for c in E.CAMS}
xy, dg = E.recover(paths, H)
pd = np.linalg.norm(np.diff(traj, axis=0), axis=1)
hd = np.unwrap(np.arctan2(np.diff(traj[:, 1]), np.diff(traj[:, 0])))
print("step plan_d | per-cam peak FL FR RL RR | coarse used evid | plan_dyaw front rear used (deg) (scores)")
for k in range(24):
    ds = " ".join(f"{(v if v == v else float('nan')):5.2f}" for v in (dg['dist'][c][k] if dg['dist'][c][k] is not None else float('nan') for c in E.SIDE))
    py = np.degrees(hd[k] - hd[k - 1]) if k > 0 else 0.0
    print(f"{k:2d}  {pd[k]:5.2f} | {ds} | {dg['dist_coarse'][k]:5.2f} {dg['dist_used'][k]:5.2f} {dg['evidence'][k]:4.2f} | {py:6.2f} "
          f"{np.degrees(dg['yaw_front'][k]):6.2f} {np.degrees(dg['yaw_rear'][k]):6.2f} {np.degrees(dg['yaw_used'][k]):6.2f} ({dg['yaw_score_front'][k]:.2f} {dg['yaw_score_rear'][k]:.2f})")
n, det = E.match(traj, xy, dg["yaw_agree"])
print(n, "/4", [(s["planned"]["steer"], s["recovered"]["steer"], s["planned"]["acc"], s["recovered"]["acc"], round(s["planned"]["speed"], 1), round(s["recovered"]["speed"], 1)) for s in det])
