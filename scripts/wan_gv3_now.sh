#!/bin/bash
# Lever 1 of the PQ-100 recipe search: realesr-general-x4v3 (gv3) on existing Wan2.2 clips (CRF 18). Small GPU footprint,
# runs next to the camera-path job. Rating happens after WAN14 DONE (the rater needs 15 GB).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src outputs/wan_sample_0000106/seed0 \
  --out outputs/wan_gv3/sample --ids 0000106 --variants gv3 --crf 18
systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src outputs/wan14/camctrl/seed0 \
  --out outputs/wan_gv3/camctrl --ids $(ls outputs/wan14/camctrl/seed0 | tr '\n' ' ') --cams front --variants gv3 --crf 18
echo "WAN GV3 NOW DONE $(date '+%F %T')"
