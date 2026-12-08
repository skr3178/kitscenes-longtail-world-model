"""s24: scene points lost per category and variant (same bar as s24_summary), plus per-camera loss for the main variants."""
exec(open(__file__.replace("s24_bycat", "s24_summary")).read().split("out = [")[0])
V = ["base", "sp80", "sp60", "w60", "w100", "inf", "inf70", "holdgv3"]
C = {"base": base, **{v: rat(f"outputs/s24/{v}") for v in V[1:]}}
C["best_full"] = {k: max(C[v][k] for v in ("base", "w60", "w100", "inf")) for k in base}
C["best_all"] = {k: max(C[v][k] for v in ("base", "w60", "w100", "inf", "inf70", "sp60", "sp80")) for k in base}
V += ["best_full", "best_all"]
cats = sorted({types[s] for s in ids})
print("lost scene points   " + " ".join(f"{v:>9s}" for v in V))
for c in cats + ["ALL"]:
    ks = [k for k in base if c == "ALL" or types[k[0]] == c]
    print(f"{c[:14]:14s} n={len(ks):3d} " + " ".join(f"{sum(max(0, 100 - C[v][k]) * 0.1 for k in ks):9.1f}" for v in V))
print("clips under bar     " + " ".join(f"{v:>9s}" for v in V))
for c in cats + ["ALL"]:
    ks = [k for k in base if c == "ALL" or types[k[0]] == c]
    print(f"{c[:14]:14s} n={len(ks):3d} " + " ".join(f"{sum(C[v][k] < 100 for k in ks):9d}" for v in V))
print("lost per camera     " + " ".join(f"{v:>9s}" for v in V))
for cam in SIDE:
    ks = [k for k in base if k[1] == cam]
    print(f"{cam:14s} n={len(ks):3d} " + " ".join(f"{sum(max(0, 100 - C[v][k]) * 0.1 for k in ks):9.1f}" for v in V))
print("\nworst inf clips (ratio: base, inf, inf70, sp60, w100, holdgv3):")
for k in sorted(base, key=lambda k: C["inf"][k])[:22]:
    print(f"  {k[0]} {k[1]:11s} {types[k[0]][:12]:12s} " + " ".join(f"{C[v][k]:6.1f}" for v in ("base", "inf", "inf70", "sp60", "w100", "holdgv3")))
