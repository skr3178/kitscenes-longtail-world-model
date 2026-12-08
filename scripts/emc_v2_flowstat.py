#!/usr/bin/env python3
"""Dense-flow statistics of side-camera clips: a stand-in for the board's flow-based speed reading.

For every clip: DIS optical flow (half resolution) between consecutive frames, and per frame pair the median
|horizontal flow| over the whole frame, the upper half and the lower half (pixels per frame, full-resolution units).
Output: JSON {sid: {cam: [[all, up, low], ... 24 pairs]}}.

Usage: emc_v2_flowstat.py --list clips.csv (sid,cam,path) --out out.json --jobs 8
"""
import argparse, csv, json, os
from multiprocessing import Pool

import numpy as np


def _one(row):
    import cv2
    cv2.setNumThreads(1)
    sid, cam, path = row
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(g, (g.shape[1] // 2, g.shape[0] // 2), interpolation=cv2.INTER_AREA))
    cap.release()
    if len(frames) < 2:
        return sid, cam, None
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    h = frames[0].shape[0]
    out = []
    for a, b in zip(frames[:-1], frames[1:]):
        fl = dis.calc(a, b, None)
        u = np.abs(fl[..., 0]) * 2.0  # back to full-resolution pixels
        out.append([float(np.median(u)), float(np.median(u[: h // 2])), float(np.median(u[h // 2:]))])
    return sid, cam, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    rows = [(r["sid"], r["cam"], r["path"]) for r in csv.DictReader(open(a.list))]
    res = {}
    with Pool(a.jobs) as p:
        for i, (sid, cam, st) in enumerate(p.imap_unordered(_one, rows, chunksize=4)):
            if st is not None:
                res.setdefault(sid, {})[cam] = st
            if (i + 1) % 400 == 0:
                print(f"{i + 1}/{len(rows)}", flush=True)
    json.dump(res, open(a.out, "w"))
    print("done", len(rows), "clips ->", a.out)


if __name__ == "__main__":
    main()
