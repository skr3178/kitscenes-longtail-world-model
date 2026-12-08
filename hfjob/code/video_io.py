"""Write and validate challenge videos: H.264 .mp4, exactly 25 frames at 5 fps, 876x568, <= 50 MB.

CLI: python scripts/video_io.py <video.mp4> [...]   -> prints OK / problems per file (exit 1 if any fail)
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

OUT_W, OUT_H = 876, 568
N_FRAMES = 25
FPS = 5
MAX_BYTES = 50 * 1024 * 1024


def write_mp4(frames, path, crf=18):
    """frames: sequence of HxWx3 uint8 RGB arrays, already OUT_W x OUT_H."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = [np.ascontiguousarray(f, dtype=np.uint8) for f in frames]
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf), "-preset", "medium",
        "-r", str(FPS), "-movflags", "+faststart", str(path),
    ]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)
    return path


def probe(path):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,avg_frame_rate,nb_read_frames,pix_fmt",
        "-show_entries", "format=duration,size", "-of", "json", str(path),
    ]
    info = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    s = info["streams"][0]
    return {
        "codec": s.get("codec_name"),
        "width": int(s.get("width", 0)),
        "height": int(s.get("height", 0)),
        "r_frame_rate": s.get("r_frame_rate"),
        "avg_frame_rate": s.get("avg_frame_rate"),
        "frames": int(s.get("nb_read_frames", 0)),
        "pix_fmt": s.get("pix_fmt"),
        "duration_s": float(info["format"].get("duration", 0)),
        "bytes": int(info["format"].get("size", 0)),
    }


def check_mp4(path):
    """Return (probe_info, problems). Empty problems list = passes the published rules."""
    path = Path(path)
    problems = []
    if path.suffix != ".mp4":
        problems.append("extension is not .mp4")
    try:
        p = probe(path)
    except Exception as e:  # unreadable file
        return None, [f"ffprobe failed: {e}"]
    if p["codec"] != "h264":
        problems.append(f"codec {p['codec']} != h264")
    if p["frames"] != N_FRAMES:
        problems.append(f"{p['frames']} frames != {N_FRAMES}")
    if p["r_frame_rate"] != f"{FPS}/1" or p["avg_frame_rate"] != f"{FPS}/1":
        problems.append(f"frame rate r={p['r_frame_rate']} avg={p['avg_frame_rate']} != {FPS}/1")
    if (p["width"], p["height"]) != (OUT_W, OUT_H):
        problems.append(f"size {p['width']}x{p['height']} != {OUT_W}x{OUT_H}")
    if p["bytes"] > MAX_BYTES:
        problems.append(f"{p['bytes']} bytes > 50 MB")
    return p, problems


if __name__ == "__main__":
    bad = 0
    for arg in sys.argv[1:]:
        info, problems = check_mp4(arg)
        bad += bool(problems)
        print(f"{'OK  ' if not problems else 'FAIL'} {arg} {info} {problems if problems else ''}")
    sys.exit(1 if bad else 0)
