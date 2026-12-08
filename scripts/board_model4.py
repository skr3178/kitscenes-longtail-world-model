"""Board model, absolute normaliser (4 Dec): "normalized w.r.t. the quality of real long-tail calibration videos" may mean a fixed
number (global, per category, per camera, per category x camera) instead of each clip's own real footage.
Clip score = 100 q / (k N); cap per clip, per scene, or none-then-category. One free number k per model. Fit on lf016 + lf017."""
import itertools
exec(open(__file__.replace("board_model4", "board_model2")).read().split("rows = []")[0])
cams = np.arange(6)
ci = np.array([CATS.index(c) for c in cat])
def norm(kind, base):
    N = np.zeros_like(base)
    if kind == "global":
        N[:] = base.mean()
    elif kind == "global_w":
        N[:] = (base @ W).mean()
    elif kind == "cat":
        for i in range(7):
            N[ci == i] = base[ci == i].mean()
    elif kind == "cam":
        N[:] = base.mean(0)
    elif kind == "catcam":
        for i in range(7):
            N[ci == i] = base[ci == i].mean(0)
    elif kind == "own":
        N = base
    return N
def score(q, N, k, cap):
    r = 100 * q / (k * N)
    if cap == "clip":
        return cats(np.minimum(r, 100) @ W)
    if cap == "scene":
        return cats(np.minimum(r @ W, 100))
    return np.minimum(cats(r @ W), 100)          # cap on the category mean
rows = []
for bn, base in (("real", real), ("hold", hold), ("mean", (real + hold) / 2)):
    for kind in ("global", "cat", "cam", "catcam", "own"):
        N = norm(kind, base)
        for cap in ("clip", "scene", "cat"):
            f = lambda k: np.abs(score(s1, N, k, cap) - B1).mean() + np.abs(score(s2, N, k, cap) - B2).mean()
            k = min(np.arange(0.80, 1.15, 0.0025), key=f)
            p1, p2 = score(s1, N, k, cap), score(s2, N, k, cap)
            rows.append((f(k), bn, kind, cap, k, np.abs(p1 - B1).mean(), np.abs(p2 - B2).mean(), p1, p2))
print("base kind    cap    k       err1   err2")
for r in sorted(rows, key=lambda r: r[0])[:14]:
    print(f"{r[1]:5s}{r[2]:8s}{r[3]:6s} {r[4]:.4f}  {r[5]:5.2f}  {r[6]:5.2f}   sub1 " + " ".join(f"{x:6.2f}" for x in r[7]) + "   sub2 " + " ".join(f"{x:6.2f}" for x in r[8]))
print("board" + " " * 38 + "sub1 " + " ".join(f"{x:6.2f}" for x in B1) + "   sub2 " + " ".join(f"{x:6.2f}" for x in B2))
print("mean q real per category:", " ".join(f"{real[ci == i].mean():.3f}" for i in range(7)))
print("mean q hold per category:", " ".join(f"{hold[ci == i].mean():.3f}" for i in range(7)))
print("mean q sub1 per category:", " ".join(f"{(s1[ci == i] @ W).mean():.3f}" for i in range(7)))
print("mean q sub2 per category:", " ".join(f"{(s2[ci == i] @ W).mean():.3f}" for i in range(7)))
print("w-mean q real per category:", " ".join(f"{(real[ci == i] @ W).mean():.3f}" for i in range(7)))
