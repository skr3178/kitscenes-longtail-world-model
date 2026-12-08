"""s24 ladder: best clip per camera over candidate tiers ordered by EMC cost.
tier 0 = free (full-speed renders + maps), tier 0d = + Difix (EMC unchecked), tier 1 = + road10 (~-10 % of a scene's
classes), tier 2 = + frozen camera (scene counted as lost)."""
exec(open(__file__.replace("s24_ladder", "s24_summary")).read().split("out = [")[0])
import collections
D = {d.name: rat(f"outputs/s24/{d.name}") for d in sorted((ROOT / "outputs/s24").iterdir()) if d.is_dir()}
D = {n: c for n, c in D.items() if c}
D["base"] = base
T0 = [n for n in D if n == "base" or n.startswith(("base_", "w100", "w60")) or (n.startswith("inf") and not n.startswith(("inf00", "inf30", "inf70", "inf_difix")))]
T0d = [n for n in D if n.startswith(("inf_difix", "difixR"))]
T1 = [n for n in D if n.startswith("road10")]
T2 = [n for n in D if n.startswith(("inf00", "holdgv3"))]
keys = sorted(base)
def best(names):
    out = {}
    for k in keys:
        c = {n: D[n][k] for n in names if k in D[n]}
        n = max(c, key=c.get)
        out[k] = (c[n], n)
    return out
lost = lambda b: sum(max(0, 100 - v) * 0.1 for v, _ in b.values())
print("tier                    pts lost  clips short  scenes short | winners")
prev = None
for name, names in (("0 free", T0), ("0d + Difix (rated only)", T0 + T0d), ("1 + road10", T0 + T1), ("1d + road10 + Difix", T0 + T0d + T1),
                    ("2 + frozen", T0 + T1 + T2), ("2d + frozen + Difix", T0 + T0d + T1 + T2)):
    b = best(names)
    w = collections.Counter(n for v, n in b.values())
    print(f"{name:24s} {lost(b):6.2f}   {sum(v < 100 for v, _ in b.values()):4d}        {len({k[0] for k, (v, _) in b.items() if v < 100}):3d}       | "
          + ", ".join(f"{n} {c}" for n, c in w.most_common(9)))
b0, b1, b2 = best(T0), best(T0 + T1), best(T0 + T1 + T2)
print("\nfree-tier maps alone on inf (lost):", {n: round(sum(max(0, 100 - D[n].get(k, 0)) * 0.1 for k in keys), 1) for n in T0 if len(D[n]) == len(keys)})
print("\nclips short after tier 0 (ratio: tier0 [winner] | road10 best | frozen best):")
for k in sorted(keys, key=lambda k: b0[k][0]):
    if b0[k][0] < 100:
        r1 = max([D[n][k] for n in T1 if k in D[n]], default=float("nan"))
        r2 = max([D[n][k] for n in T2 if k in D[n]], default=float("nan"))
        rd = max([D[n][k] for n in T0d if k in D[n]], default=float("nan"))
        print(f"  {k[0]} {k[1]:11s} {types[k[0]][:10]:10s} {b0[k][0]:6.1f} [{b0[k][1]:14s}] | road10 {r1:6.1f} | frozen {r2:6.1f} | difix {rd:6.1f}")
sc1 = {k[0] for k in keys if b1[k][1].startswith("road10")}
sc2 = {k[0] for k in keys if b2[k][1].startswith(("inf00", "holdgv3"))}
print(f"\nscenes using road10 in tier 1: {len(sc1)}; scenes using a frozen camera in tier 2: {len(sc2)} (of 24)")
