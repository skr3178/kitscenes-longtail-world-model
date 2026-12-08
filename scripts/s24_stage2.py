"""s24 stage-2 read: which candidate families lift the clips still short after stage 1 (best of inf / auto / auto_soft / clahe)."""
exec(open(__file__.replace("s24_stage2", "s24_summary")).read().split("out = [")[0])
fam = {"stage1": ["inf", "inf_auto", "inf_auto_soft", "inf_clahe"],
       "more maps": ["inf_auto_clahe", "inf_soft_clahe", "inf_clahe100", "inf_auto_wide", "inf_sat", "inf_dehaze"],
       "base+maps": ["base_auto", "base_clahe"], "w100+maps": ["w100", "w100_auto", "w100_clahe"],
       "road10+maps": ["road10", "road10_auto", "road10_clahe", "road10_auto_soft"],
       "difix": ["inf_difix", "inf_difix_auto", "inf_difix_clahe", "inf_difixg", "inf_difixg_auto", "inf_difixg_clahe"],
       "inf00+maps": ["inf00", "inf00_auto", "inf00_clahe", "inf00_auto_soft"]}
C = {v: rat(f"outputs/s24/{v}") for vs in fam.values() for v in vs}
C["base"] = base
fam["base+maps"].append("base")
keys = sorted(base)
bo = lambda vs, k: max([C[v][k] for v in vs if k in C[v]] or [0])
lost = lambda d: sum(max(0, 100 - x) * 0.1 for x in d.values())
s1 = {k: bo(fam["stage1"], k) for k in keys}
u = [k for k in keys if s1[k] < 100]
print(f"stage 1: lost {lost(s1):.2f}, {len(u)} clips short")
for v in sorted(C):
    ks = [k for k in u if k in C[v]]
    if ks:
        print(f"   {v:18s} on {len(ks):2d} short clips: mean {mean([C[v][k] for k in ks]):6.2f} (stage1 {mean([s1[k] for k in ks]):6.2f}), over bar {sum(C[v][k] >= 100 for k in ks)}")
cur, used = dict(s1), ["stage1"]
for f in ("more maps", "base+maps", "w100+maps", "difix", "road10+maps", "inf00+maps"):
    alone = {k: max(s1[k], bo(fam[f], k)) for k in keys}
    cur = {k: max(cur[k], bo(fam[f], k)) for k in keys}
    print(f"+ {f:12s}: alone with stage 1 → lost {lost(alone):.2f} ({sum(x < 100 for x in alone.values())} short); cumulative → lost {lost(cur):.2f} ({sum(x < 100 for x in cur.values())} short)")
    if f == "difix":
        free = dict(cur)
print("still short with every EMC-free family (stage 1, maps, base, w100, difix):")
for k in sorted(free, key=free.get):
    if free[k] < 100:
        print(f"  {k[0]} {k[1]:11s} {types[k[0]][:12]:12s} free {free[k]:6.1f}  road10 {bo(fam['road10+maps'], k):6.1f}  inf00 {bo(fam['inf00+maps'], k):6.1f}")
