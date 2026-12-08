"""Board model 5 (4 Dec): one fixed normaliser per category (unknown: "real long-tail calibration videos" may be another split).
Solve N_cat from lf016 alone and from lf017 alone, for three cap rules; a consistent model gives the same N from both."""
exec(open(__file__.replace("board_model5", "board_model2")).read().split("rows = []")[0])
ci = np.array([CATS.index(c) for c in cat])
def sc(q, N, cap):
    r = 100 * q / N
    if cap == "clip":
        return (np.minimum(r, 100) @ W).mean()
    if cap == "scene":
        return np.minimum(r @ W, 100).mean()
    return min(100, (r @ W).mean())
def solve(q, target, cap):
    lo, hi = 1.5, 6.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if sc(q, mid, cap) > target:
            lo = mid
        else:
            hi = mid
    return lo
print("category                  cap    N from sub1   N from sub2   (mean real q, w-mean real q)   sub2 predicted with N from sub1")
for i, c in enumerate(CATS):
    m = ci == i
    for cap in ("clip", "scene", "cat"):
        n1 = solve(s1[m], B1[i], cap)
        n2 = solve(s2[m], B2[i], cap) if B2[i] < 100 else float("nan")
        print(f"{c[:24]:25s} {cap:6s} {n1:8.3f}      {n2:8.3f}      ({real[m].mean():.3f}, {(real[m] @ W).mean():.3f})      {sc(s2[m], n1, cap):7.2f}  (board {B2[i]:.2f})")
