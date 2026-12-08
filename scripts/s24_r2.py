"""s24 round 2: the 60 clips under the bar with inf, each variant on those clips; and the levels maps on all 120."""
exec(open(__file__.replace("s24_r2", "s24_summary")).read().split("out = [")[0])
inf = rat("outputs/s24/inf")
u = sorted(k for k, v in inf.items() if v < 100)
hold = rat("outputs/s24/holdgv3")
V = {v: rat(f"outputs/s24/{v}") for v in ("inf00", "inf30", "road6", "road10", "inf_auto", "inf_auto_soft", "inf_clahe")}
lost = lambda d, ks: sum(max(0, 100 - d[k]) * 0.1 for k in ks)
print(f"60 clips under the bar with inf: inf lost {lost(inf, u):.1f}, held {lost(hold, u):.1f}")
for n, d in V.items():
    ks = [k for k in u if k in d]
    print(f"  {n:14s} {len(ks):3d} clips  mean {mean([d[k] for k in ks]):6.2f} (inf {mean([inf[k] for k in ks]):6.2f})  at bar {sum(d[k] >= 100 for k in ks):2d}  lost {lost(d, ks):5.1f}")
print("all 120 clips:")
for n in ("inf_auto", "inf_auto_soft", "inf_clahe"):
    d = V[n]
    print(f"  {n:14s} mean {mean(list(d.values())):6.2f} (inf {mean(list(inf.values())):6.2f})  at bar {sum(x >= 100 for x in d.values())}  lost {lost(d, d):5.1f}")
best = {k: max(inf[k], V["inf_auto"][k], V["inf_clahe"][k]) for k in inf}
print(f"  best of inf / auto / clahe: mean {mean(list(best.values())):6.2f}  at bar {sum(x >= 100 for x in best.values())}  lost {lost(best, best):5.1f}")
b2 = {k: max(best[k], V["road10"].get(k, 0)) for k in inf}
print(f"  + road10 where better:      at bar {sum(x >= 100 for x in b2.values())}  lost {lost(b2, b2):5.1f}")
cats = sorted({types[s] for s in ids})
for c in cats:
    ks = [k for k in inf if types[k[0]] == c]
    print(f"  {c[:14]:14s} lost inf {lost(inf, ks):4.1f} → auto {lost(V['inf_auto'], ks):4.1f}, clahe {lost(V['inf_clahe'], ks):4.1f}, best {lost(best, ks):4.1f}; under bar {sum(best[k] < 100 for k in ks)}/{len(ks)}")
print("still under the bar after best-of:")
for k in sorted(best, key=best.get)[:14]:
    if best[k] < 100:
        print(f"  {k[0]} {k[1]:11s} {types[k[0]][:12]:12s} inf {inf[k]:6.1f} auto {V['inf_auto'][k]:6.1f} clahe {V['inf_clahe'][k]:6.1f} road10 {V['road10'].get(k, float('nan')):6.1f} inf00 {V['inf00'].get(k, float('nan')):6.1f}")
