"""4 Dec 13:20: chooser that satisfies BOTH PQ models that are still alive after lf018:
  per-clip cap (k_clip, outputs/sub2/k_cat.json): every chosen clip >= 100 (wall-40 clips >= LO);
  per-scene cap (k_scene fitted on lf017, worst case): scene weighted mean >= 100 + MS.
Per scene: start with every wall-40 side clip >= LO; while the per-scene constraint fails, give back the wall-40 cam whose
non-moving alternative gains most. Rear: wall-40 if >= LO and the scene still holds. Fronts: A2's, or the best rated front with --fronts.
Usage: python sub4h_choose2.py [--lo 100.5] [--ms 0.5] [--fronts] [--out outputs/sub4h2] [--no-write]"""
import argparse, collections, csv, json, pathlib
import pyarrow.parquet as pq
ROOT = pathlib.Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--lo", type=float, default=100.5); ap.add_argument("--ms", type=float, default=0.5)
ap.add_argument("--fronts", action="store_true"); ap.add_argument("--no-mv", action="store_true"); ap.add_argument("--floor", type=float, default=None, help="each scene >= the lowest lf018 scene of its category + FLOOR (lf018 scored 100.00 in every column)"); ap.add_argument("--ms-rain", type=float, default=None, help="per-scene margin for heavy-rain scenes (default = --ms)"); ap.add_argument("--pa-only", action="store_true", help="with --fronts-same: levels-only fronts (front_pa_*), no NLM-denoised ones"); ap.add_argument("--fronts-same", action="store_true", help="better fronts only where they are the SAME raw Wan clip as now (levels before gv3)"); ap.add_argument("--mv08", action="store_true", help="also allow the 0.8x-speed wall-40 clips (outputs/sub3/mv08*)"); ap.add_argument("--base", default="outputs/sub4a2/choice.csv"); ap.add_argument("--out", default="outputs/sub4h2"); ap.add_argument("--no-write", action="store_true")
a = ap.parse_args()
R = {}
for f in ["outputs/ref400/ratings.json", "outputs/sub2/side_ratings.json", "outputs/sub3/ratings.json", "outputs/sub3/r_mv_pre.json", "outputs/sub3/r_mv08.json"]:
    if not (ROOT / f).exists(): continue
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / f).read_text()).items()})
kc = json.load(open(ROOT / "outputs/sub2/k_cat.json"))
KS = {"specifically selected": 0.9736, "heavy rain": 1.0735, "construction zone": 1.0266, "overtake or lane change": 1.0254,
      "intersection": 1.0059, "nighttime": 1.0423, "snow & wintry mix": 1.0959}
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table(
    ROOT / "data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
sub3 = [d.name for d in (ROOT / "outputs/sub3").iterdir() if d.is_dir()]
MOV08 = sorted(f"outputs/sub3/{n}" for n in sub3 if n.startswith("mv08")) if a.mv08 else []
MOV = ["outputs/sub2/sides"] + MOV08 + sorted(f"outputs/sub3/{n}" for n in sub3 if n.startswith(("base_",) if a.no_mv else ("base_", "mv_")))
FR = sorted(f"outputs/sub3/{n}" for n in sub3 if n.startswith("front_"))
S4 = ["front_left", "front_right", "rear_left", "rear_right"]; SIDE = S4 + ["rear"]; W = lambda c: 0.5 if c == "front" else 0.1
A2 = {(r["sid"], r["cam"]): r for r in csv.DictReader(open(ROOT / a.base))}
ref = lambda s, c: (R[f"outputs/ref400/hold/{s}/{c}.mp4"] + R[f"outputs/ref400/real/{s}/{c}.mp4"]) / 2
def bestof(dirs, s, c):
    x = {d: R[f"{d}/{s}/{c}.mp4"] for d in dirs if f"{d}/{s}/{c}.mp4" in R}
    d = max(x, key=x.get); return x[d], f"{d}/{s}/{c}.mp4"
out, nm, fail0, fsw = [], {}, [], 0
FL = {}
if a.floor is not None:
    R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.loads((ROOT / "outputs/sub3/fwz/ratings.json").read_text()).items()})
    l18 = collections.defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "outputs/sub3/choice.csv")): l18[r["sid"]][r["cam"]] = R[r["path"]]
    for s_, cs in l18.items():
        v = sum((0.5 if c == "front" else 0.1) * 100 * q / (KS[types[s_]] * ref(s_, c)) for c, q in cs.items())
        FL[types[s_]] = min(FL.get(types[s_], 1e9), v)
    print("  lf018 floors:", {k[:6]: round(v, 2) for k, v in FL.items()})
TAG = {"5b_s0_local": "l0", "5b_s0_hf": "h0", "5b_s1_hf": "h1"}
B2 = {r["sid"]: r["source"] for r in csv.DictReader(open(ROOT / "outputs/front_best/best2.csv"))}
FB = {r["sid"]: r for r in csv.DictReader(open(ROOT / "outputs/sub4/fronts_better.csv"))}
def same_front(s):
    t = TAG.get(B2.get(s, ""))
    c = {}
    if t:
        for d in ((f"outputs/sub3/front_pa_{t}",) if a.pa_only else (f"outputs/sub3/front_pa_{t}", f"outputs/sub3/front_pan_{t}")):
            if f"{d}/{s}/front.mp4" in R: c[f"{d}/{s}/front.mp4"] = R[f"{d}/{s}/front.mp4"]
    elif s in FB and FB[s]["same_raw_clip"] == "True" and FB[s]["path_new"] in R and not (a.pa_only and "/front_pan_" in FB[s]["path_new"]):
        c[FB[s]["path_new"]] = R[FB[s]["path_new"]]
    if not c: return None
    p = max(c, key=c.get); return c[p], p
for s in sorted(types):
    t = types[s]; ch = {}
    q0 = float(A2[(s, "front")]["q"]); ch["front"] = (q0, A2[(s, "front")]["path"], "front")
    if a.fronts and not A2[(s, "front")]["path"].startswith("outputs/sub3/fw"):
        q, p = bestof(FR, s, "front")
        if q > q0 * 1.005: ch["front"] = (q, p, "front"); fsw += 1
    if a.fronts_same and not A2[(s, "front")]["path"].startswith("outputs/sub3/fw"):
        sf = same_front(s)
        if sf and sf[0] > q0 * 1.005: ch["front"] = (sf[0], sf[1], "front"); fsw += 1
    alt = {c: (float(A2[(s, c)]["q"]), A2[(s, c)]["path"], A2[(s, c)]["tier"]) for c in SIDE}
    mov = {c: bestof(MOV, s, c) for c in SIDE}
    for c in SIDE:
        ok = 100 * mov[c][0] / (kc[t] * ref(s, c)) >= a.lo
        ch[c] = (mov[c][0], mov[c][1], "moving") if ok else alt[c]
    sm = lambda: sum(W(c) * 100 * ch[c][0] / (KS[t] * ref(s, c)) for c in ch)
    ms_s = a.ms_rain if (a.ms_rain is not None and t == "heavy rain") else a.ms
    if FL: ms_s = max(ms_s, FL[t] - 100 + a.floor)
    while sm() < 100 + ms_s:
        cand = [(alt[c][0] - ch[c][0], c) for c in SIDE if ch[c][2] == "moving" and alt[c][0] > ch[c][0]]
        cand.sort(key=lambda x: (x[1] != "rear", x[0]), reverse=False)        # give back the rear first, then the smallest loss of EMC value: largest gain
        if not cand: break
        rear = [x for x in cand if x[1] == "rear"]
        g, c = rear[0] if rear else max(cand)
        ch[c] = alt[c]
    if sm() < 100 or (FL and sm() < FL[t] + a.floor - 1e-6): fail0.append((s, round(sm(), 2)))
    nm[s] = sum(ch[c][2] == "moving" for c in S4)
    for c in ["front"] + SIDE:
        q, p, tier = ch[c]; out.append(dict(sid=s, cam=c, variant=("mv08:" if "/mv08" in p else "mv:" if tier == "moving" else "") + p.split("/")[2], q=f"{q:.4f}", ratio=f"{100 * q / (kc[t] * ref(s, c)):.2f}", path=p, tier=tier))
k = collections.Counter(nm.values()); rt = [float(r["ratio"]) for r in out]
by = collections.defaultdict(dict)
for r in out: by[r["sid"]][r["cam"]] = float(r["q"])
smv = sorted(sum(W(c) * 100 * q / (KS[types[s]] * ref(s, c)) for c, q in cs.items()) for s, cs in by.items())
rs = sorted(sum(W(c) * 100 * q / (KS[types[s]] * ref(s, c)) for c, q in cs.items()) for s, cs in by.items() if types[s] == "heavy rain")
print(f"lo {a.lo} ms {a.ms} msrain {a.ms_rain} rain scenes: lowest {rs[0]:.2f}, < 103: {sum(x < 103 for x in rs)}, 4-cam rain scenes {sum(nm[s] == 4 for s in nm if types[s] == 'heavy rain')}/27 || fronts {a.fronts or a.fronts_same}{' same-raw' if a.fronts_same else ''} ({fsw} swapped) no_mv {a.no_mv} base {a.base.split('/')[1]} | scenes with 4/3/2/1/0 wall-40 side cams: {[k[i] for i in (4, 3, 2, 1, 0)]} | rear moving {sum(r['tier'] == 'moving' and r['cam'] == 'rear' for r in out)}")
print(f"  per-clip model: short {sum(x < 100 for x in rt)}, lowest {min(rt):.2f}, < 100.5: {sum(x < 100.5 for x in rt)}, < 101: {sum(x < 101 for x in rt)}, < 102: {sum(x < 102 for x in rt)}, < 103: {sum(x < 103 for x in rt)}")
print(f"  per-scene model (worst-case k): scenes below 100: {sum(x < 100 for x in smv)}, lowest {smv[0]:.2f}, < 100.5: {sum(x < 100.5 for x in smv)}, < 101: {sum(x < 101 for x in smv)}, < 102: {sum(x < 102 for x in smv)}, < 103: {sum(x < 103 for x in smv)}; unfixable: {fail0[:8]}")
print("  0.8x clips used:", sum(r["variant"].startswith("mv08:") for r in out), "in", len({r["sid"] for r in out if r["variant"].startswith("mv08:")}), "scenes")
for name, n in (("only 4-of-4 pass", k[4]), ("4 + 3 pass", k[4] + k[3])):
    e = (n * 0.98 + (400 - n) * 0.31) / 400; print(f"  EMC if {name}: {e:.3f} -> tie-break {e * 4.78:.2f}")
if not a.no_write:
    o = ROOT / a.out; o.mkdir(parents=True, exist_ok=True)
    w = csv.DictWriter(open(o / "choice.csv", "w", newline=""), list(out[0].keys()), lineterminator="\n"); w.writeheader(); w.writerows(out)
