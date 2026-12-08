"""Clips of s24 still under the bar with background at infinity → outputs/s24/under_inf_f{00,30}.csv (sid,cam,f)."""
exec(open(__file__.replace("s24_under", "s24_summary")).read().split("out = [")[0])
c = rat("outputs/s24/inf")
u = sorted(k for k, v in c.items() if v < 100)
for f in ("0.0", "0.3"):
    open(ROOT / f"outputs/s24/under_inf_f{f.replace('.', '')}.csv", "w").write("".join(f"{s},{cam},{f}\n" for s, cam in u))
print(len(u), "clips under bar with inf")
