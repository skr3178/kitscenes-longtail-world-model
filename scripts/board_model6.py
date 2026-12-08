"""Board model 6 (4 Dec): same model family as board_model2 (clip score = 100 x / (k ref), ref from held / real clips), but
x = q - c with c in {0, 1, 1.5, 2}: the rater's norm is 100 (q - 1) / 4, so the board may divide normalised scores."""
src = open(__file__.replace("board_model6", "board_model2")).read().split("rows = []")[0]
exec(src)
Rq = dict(R)
for c0 in (0.0, 1.0, 1.5, 2.0, 2.5):
    A = lambda pat: np.array([[Rq[pat(s, c)] - c0 for c in CAMS] for s in sids])
    real = A(lambda s, c: f"outputs/ref400/real/{s}/{c}.mp4"); hold = A(lambda s, c: f"outputs/ref400/hold/{s}/{c}.mp4")
    s1 = A(lambda s, c: f"outputs/sub1_warp/videos/{s}/{c}.mp4")
    s2 = A(lambda s, c: best[s] if c == "front" else f"outputs/sub2/sides/{s}/{c}.mp4")
    REF = {"hold": hold, "real": real, "max": np.maximum(hold, real), "mean": (hold + real) / 2}
    rows = []
    for rn, ref in REF.items():
        for cap in ("clip", "scene"):
            f = lambda k: np.abs(cats(scene(s1, ref, k, cap)) - B1).mean() + np.abs(cats(scene(s2, ref, k, cap)) - B2).mean()
            k = min(np.arange(0.85, 1.12, 0.0025), key=f)
            p1, p2 = cats(scene(s1, ref, k, cap)), cats(scene(s2, ref, k, cap))
            rows.append((f(k), rn, cap, k, np.abs(p1 - B1).mean(), np.abs(p2 - B2).mean(), p1, p2))
    for r in sorted(rows, key=lambda r: r[0])[:2]:
        print(f"c={c0:.1f} {r[1]:5s}{r[2]:6s} k {r[3]:.4f} err1 {r[4]:5.2f} err2 {r[5]:5.2f}  sub1 " + " ".join(f"{x:6.2f}" for x in r[6]) + "  sub2 " + " ".join(f"{x:6.2f}" for x in r[7]))
print(" " * 44 + "board sub1 " + " ".join(f"{x:6.2f}" for x in B1) + "  sub2 " + " ".join(f"{x:6.2f}" for x in B2))
