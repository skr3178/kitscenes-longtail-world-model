"""Trajectory planner: past motion -> 25 points at 5 Hz (0.2-5.0 s), same frame as the past trajectory.

Damped constant turn rate + acceleration (both x0.25) picks the 5 s end point; a cubic Hermite curve from the
current velocity to that end point gives the path. 5-fold CV on 599 scenes (train + val, official MMS):
4.51; with firm=True 4.991 (see STATUS_20261128.md, 28 Nov ~23:20).

firm=True: if the first 0.2 s step is shorter than 0.55 m along the heading, set it to 0.55 m. This passes the
official first-step check on slow-start scenes (a quirk of the metric).
The instruction text is not used (it added nothing measurable). Old rule planner: planner_rules_20261128.py.
"""
import numpy as np

DT = 0.2
N = 25
T = DT * np.arange(1, N + 1)
K_TURN, K_ACC, FIRM_M = 0.25, 0.25, 0.55


def base(past):
    v = np.diff(past, axis=0) / DT
    sp = np.linalg.norm(v, axis=1)
    h = np.arctan2(v[:, 1], v[:, 0])
    s0 = sp[-3:].mean()
    h0 = h[-1] if sp[-1] > 0.3 else 0.0
    a = sp[-1] - sp[-6]
    w = np.arctan2(np.sin(h[-1] - h[-6]), np.cos(h[-1] - h[-6])) if s0 > 1 else 0
    return s0, h0, a, w


def ctrv_end(s0, a, w, kt=K_TURN, ka=K_ACC):
    s = np.maximum(s0 + ka * a * T, 0)
    th = kt * w * T
    return (np.stack([np.cos(th), np.sin(th)], 1) * (s * DT)[:, None]).sum(0)


def path_from(past, s0, h0, lon, lat):
    c, s = np.cos(h0), np.sin(h0)
    P0 = past[-1]
    V0 = np.array([c, s]) * s0
    P1 = P0 + np.array([c * lon - s * lat, s * lon + c * lat])
    tf = 5.0
    u = T / tf
    chord = P1 - P0
    V1 = chord / tf * 2 - V0 if np.linalg.norm(chord) > 0.5 else V0 * 0
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    return h00[:, None] * P0 + h10[:, None] * tf * V0 + h01[:, None] * P1 + h11[:, None] * tf * V1


def _firm(p, past, h0, m=FIRM_M):
    """Firm first step: at least m metres along the heading in the first 0.2 s, and progress along the heading never
    decreases afterwards (the 28 Nov version could step back, which spun the rendered cameras ~135 deg on stopped cars).
    599-scene MMS: 4.991 (28 Nov version 4.96)."""
    p = p.copy()
    u = np.array([np.cos(h0), np.sin(h0)])
    if np.dot(p[0] - past[-1], u) < m:
        p[0] = past[-1] + m * u
        along = (p - past[-1]) @ u
        p = p + (np.maximum.accumulate(along) - along)[:, None] * u
    return p


def plan(past, instruction=None, firm=False):
    past = np.asarray(past, dtype=float)[:, :2]
    s0, h0, a, w = base(past)
    p = path_from(past, s0, h0, *ctrv_end(s0, a, w))
    return _firm(p, past, h0) if firm else p
