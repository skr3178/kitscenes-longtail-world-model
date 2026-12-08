"""Per-category bar: for each category find k_cat so the per-clip model reproduces lf017's board number exactly; check on lf016.
ref = mean(hold, real). Writes outputs/sub2/below_bar_cat.csv (sub2 clips under their category bar) and scene list."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.argv = [sys.argv[0]]
src = (Path(__file__).parent / "board_model2.py").read_text().split("rows = []")[0]
exec(src)
ref = REF["mean"]
kc = {}
print("category        k_cat   sub2 board/pred   sub1 board/pred   front lost  sides lost  clips under (f/s)")
ratio = np.zeros_like(s2); tot_f = tot_s = 0
for c, b1, b2 in zip(CATS, B1, B2):
    m = cat == c
    f = lambda k: scene(s2[m], ref[m], k, "clip").mean()
    ks = np.arange(0.90, 1.12, 0.0005)
    k = ks[np.argmin([abs(f(x) - b2) for x in ks])] if b2 < 99.995 else max(x for x in ks if f(x) >= 99.995 or x == ks[0])
    kc[c] = k
    ratio[m] = 100 * s2[m] / (k * ref[m])
    d = np.maximum(0, 100 - ratio[m]) * W
    tot_f += d[:, 0].sum(); tot_s += d[:, 1:].sum()
    print(f"  {c[:14]:14s} {k:.4f}   {b2:6.2f}/{f(k):6.2f}    {b1:6.2f}/{scene(s1[m], ref[m], k, 'clip').mean():6.2f}    "
          f"{d[:, 0].sum():6.1f}     {d[:, 1:].sum():6.1f}      {int((ratio[m][:, 0] < 100).sum())}/{int((ratio[m][:, 1:] < 100).sum())}")
print(f"total scene points lost: front {tot_f:.0f}, sides {tot_s:.0f}; board {(100 - 99.46) * 400:.0f}")
defc = np.maximum(0, 100 - ratio) * W
with open(ROOT / "outputs/sub2/below_bar_cat.csv", "w") as fo:
    fo.write("sid,cam,category,ratio,scene_points_lost\n")
    out = [(sids[i], CAMS[j], cat[i], ratio[i, j], defc[i, j]) for i in range(len(sids)) for j in range(6) if ratio[i, j] < 100]
    for o in sorted(out, key=lambda o: -o[4]):
        fo.write(f"{o[0]},{o[1]},{o[2]},{o[3]:.2f},{o[4]:.3f}\n")
sc_loss = defc.sum(1)
with open(ROOT / "outputs/sub2/scene_loss_cat.csv", "w") as fo:
    fo.write("sid,category,loss,front_loss,side_loss\n")
    for i in np.argsort(-sc_loss):
        fo.write(f"{sids[i]},{cat[i]},{sc_loss[i]:.3f},{defc[i, 0]:.3f},{defc[i, 1:].sum():.3f}\n")
print("scenes with any loss:", int((sc_loss > 0).sum()), "; loss in worst 50 scenes:", round(float(np.sort(sc_loss)[-50:].sum()), 1),
      "; worst 100:", round(float(np.sort(sc_loss)[-100:].sum()), 1), "; worst 200:", round(float(np.sort(sc_loss)[-200:].sum()), 1))
json.dump({c: float(k) for c, k in kc.items()}, open(ROOT / "outputs/sub2/k_cat.json", "w"))
