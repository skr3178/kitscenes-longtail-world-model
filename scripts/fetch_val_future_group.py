"""Fetch ONE row group (10 scenes, ~1 GB) of the val_future split via HTTP range reads.

Usage: python fetch_val_future_group.py GROUP OUT.parquet
"""
import sys, time
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

URL = "datasets/KIT-MRT/KITScenes-LongTail/data/val_future-00000-of-00001.parquet"
g, out = int(sys.argv[1]), sys.argv[2]
t0 = time.time()
with HfFileSystem().open(URL, "rb", block_size=32 * 2**20) as f:
    pf = pq.ParquetFile(f)
    cols = [c for c in pf.schema_arrow.names if c != "reasoning"]
    parts = []
    for c in cols:                      # column by column, so progress is visible
        parts.append(pf.read_row_group(g, columns=[c]))
        print(f"{c}: {time.time() - t0:.0f} s", flush=True)
import pyarrow as pa
tab = parts[0]
for p in parts[1:]:
    for name in p.column_names:
        tab = tab.append_column(name, p.column(name))
pq.write_table(tab, out, row_group_size=2)
print("VAL FUTURE GROUP DONE", out, tab.num_rows, "rows", flush=True)
