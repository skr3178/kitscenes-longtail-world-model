"""Link tree of the chosen package for checks: <out>/pkg/<sid>/<cam>.mp4 -> the clip named in <out>/choice.csv."""
import csv, os, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "outputs/sub3")
pkg = out / "pkg"
if pkg.exists():
    shutil.rmtree(pkg)
n = 0
for r in csv.DictReader(open(out / "choice.csv")):
    d = pkg / r["sid"]; d.mkdir(parents=True, exist_ok=True)
    os.symlink((ROOT / r["path"]).resolve(), d / f"{r['cam']}.mp4"); n += 1
print(n, "links in", pkg)
