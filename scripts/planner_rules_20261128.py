"""Rule-based trajectory planner: recent motion + the driving instruction -> 25 points at 5 Hz.

Uses only the past trajectory and the instruction string. Output is in the same frame as the past trajectory.
"""
import numpy as np

DT = 0.2
N = 25


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def plan(past, instruction):
    past = np.asarray(past, dtype=float)
    text = (instruction or "").lower()
    step = np.linalg.norm(np.diff(past, axis=0), axis=1) / DT        # speed per past interval
    v0 = float(step[-3:].mean())
    v_before = float(step[-8:-5].mean())
    a0 = float(np.clip(v0 - v_before, -3.0, 1.5))                     # change over the last second

    d = past[-1] - past[-6]
    d_prev = past[-6] - past[-11]
    moving = np.linalg.norm(d) > 1.0 and np.linalg.norm(d_prev) > 1.0
    w0 = 0.0
    if moving:
        turn = np.arctan2(d[1], d[0]) - np.arctan2(d_prev[1], d_prev[0])
        w0 = float(np.clip(np.arctan2(np.sin(turn), np.cos(turn)), -0.4, 0.4))   # rad/s

    t = DT * np.arange(1, N + 1)
    tau = 1.5
    v = v0 + a0 * tau * (1 - np.exp(-t / tau))

    stopping = any(k in text for k in ("stop", "wait", "yield", "give way"))
    turning = "turn" in text or "roundabout" in text
    side = 1.0 if "left" in text else -1.0 if "right" in text else 0.0
    if stopping:
        v = np.minimum(v, np.maximum(v0 - 2.0 * t, 0.0))
    elif v0 < 1.0 and a0 <= 0.1:
        v = v0 + 1.0 * np.maximum(t - 1.0, 0.0)                      # standing: gentle start after 1 s
    if turning:
        v = np.minimum(v, np.maximum(7.0, v0 - 1.5 * t))
    v = np.clip(v, 0.0, 40.0)
    s = np.cumsum(v * DT)

    heading = np.cumsum(w0 * np.exp(-t / 2.0) * DT)                   # current yaw rate, fading out
    if turning and side:
        total = side * np.deg2rad(75.0)
        ramp = total * _smooth((s - 6.0) / 25.0)
        if side * w0 > 0.05:                                          # already in the turn
            ramp = np.cumsum(w0 * DT * np.ones(N))
            ramp = np.clip(ramp, -abs(total), abs(total))
        heading = ramp

    xy = past[-1] + np.cumsum(np.stack([np.cos(heading), np.sin(heading)], 1) * (v * DT)[:, None], axis=0)

    lane_change = not turning and side and any(k in text for k in ("lane", "overtake", "pass", "merge", "keep", "pull"))
    if lane_change:
        shift = side * (3.5 if ("lane" in text or "overtake" in text or "pass" in text) else 1.5)
        xy[:, 1] += shift * _smooth((t - 0.4) / 3.6) * min(1.0, s[-1] / 20.0)
    return xy
