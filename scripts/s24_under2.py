"""s24 clips still under the bar after best of inf / auto / auto_soft / clahe → outputs/s24/under2.csv (sid,cam,1.0)."""
exec(open(__file__.replace("s24_under2", "s24_summary")).read().split("out = [")[0])
V = [rat(f"outputs/s24/{v}") for v in ("inf", "inf_auto", "inf_auto_soft", "inf_clahe")]
best = {k: max(d[k] for d in V) for k in V[0]}
u = sorted(k for k, v in best.items() if v < 100)
open(ROOT / "outputs/s24/under2.csv", "w").write("".join(f"{s},{c},1.0\n" for s, c in u))
print(len(u), "clips under bar after stage-1 best-of; lost", round(sum(100 - best[k] for k in u) * 0.1, 2))
