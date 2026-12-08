"""4 Dec: dump the 21 original past frames of one scene/camera from the test parquet (full resolution) to an .npz + a PNG."""
import io, sys
from pathlib import Path
import numpy as np, pyarrow.parquet as pq
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sid, cam, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
pf = pq.ParquetFile(ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet")
for g in range(pf.metadata.num_row_groups):
    ids = pf.read_row_group(g, columns=["scenario_id"]).column(0).to_pylist()
    if sid in ids:
        r = pf.read_row_group(g, columns=["scenario_id", f"frames_camera_{cam}"]).to_pylist()[ids.index(sid)]
        frs = [np.asarray(Image.open(io.BytesIO(f["bytes"])).convert("RGB")) for f in r[f"frames_camera_{cam}"]]
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / f"{sid}_{cam}.npz", frames=np.stack(frs))
        Image.fromarray(frs[-1]).save(out / f"{sid}_{cam}_last.png"); Image.fromarray(frs[0]).save(out / f"{sid}_{cam}_first.png")
        print(sid, cam, len(frs), frs[-1].shape, "row group", g); break
