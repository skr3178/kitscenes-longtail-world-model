#!/bin/bash
# Warp + LaMa test (user 1 Dec: "download it and test it here itself"). 21 step2_min scenes, 6 cams, CRF 18, then gv3.
# Outputs under outputs/recipe/ so recipe_search.sh's next rate() call rates them (rater can't share the GPU with Wan2.2).
cd "$(dirname "$0")/.."
PY="env -u PYTHONPATH PYTHONNOUSERSITE=1"
O=outputs/recipe/warp_lama
t=$(date +%s)
systemd-run --user --scope -q -p MemoryMax=16G $PY .venv/bin/python scripts/warp_lama_test.py --ids outputs/step2_min/ids.txt --out $O
echo "render+lama $(( $(date +%s) - t )) s"
systemd-run --user --scope -q -p MemoryMax=8G $PY .venv/bin/python scripts/esrgan_test.py --src $O/videos --out ${O}_gv3 \
  --ids $(cat outputs/step2_min/ids.txt) --variants gv3 --crf 18
echo "WARP LAMA RUN DONE $(date '+%F %T')"
