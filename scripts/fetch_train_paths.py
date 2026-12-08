"""Fetch only the small columns (ids, instruction, type, trajectory) of the 50 GB train split via HTTP range reads."""
import sys, time
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
URL = "datasets/KIT-MRT/KITScenes-LongTail/data/train-00000-of-00001.parquet"
COLS = ["scenario_id", "driving_instruction", "scenario_type", "trajectory"]
out = sys.argv[1]
fs = HfFileSystem()
t0 = time.time()
with fs.open(URL, "rb", block_size=2**20, cache_type="none") as f:
    pf = pq.ParquetFile(f)
    print(pf.metadata.num_rows, "rows,", pf.metadata.num_row_groups, "row groups", flush=True)
    names = pf.schema_arrow.names
    print("columns:", names, flush=True)
    tabs = []
    for g in range(pf.metadata.num_row_groups):
        tabs.append(pf.read_row_group(g, columns=COLS))
        print(f"group {g + 1}/{pf.metadata.num_row_groups} {time.time() - t0:.0f} s", flush=True)
pq.write_table(pa.concat_tables(tabs), out)
print("TRAIN PATHS DONE", out, flush=True)
