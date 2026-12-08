"""4 Dec 13:15: which PQ cap rule survives lf017 AND lf018, and what does it say about a new package?
Models: per-clip cap  scene = sum_c w_c * min(100, r_c);  per-scene cap  scene = min(100, sum_c w_c * r_c);  r_c = 100 q_c / (k_cat * ref_c),
ref = mean(q_hold, q_real). k_cat fitted on lf017's category column (bisection); for a column at 100.00 the largest k that keeps it there.
Usage: python board_model7.py [choice.csv ...]"""
import csv, json, sys, collections
import pyarrow.parquet as pq
R = {}
for f in ("outputs/ref400/ratings.json", "outputs/sub2/side_ratings.json", "outputs/sub3/ratings.json", "outputs/sub3/r_mv_pre.json", "outputs/front_best/ratings.json"):
    try: R.update({k.split("kitscenes-longtail-challenge/")[-1]: v["q"] for k, v in json.load(open(f)).items()})
    except FileNotFoundError: pass
import glob
for f in glob.glob("outputs/*/ratings*.json") + glob.glob("outputs/*/*ratings*.json"):
    try:
        for k, v in json.load(open(f)).items():
            R.setdefault(k.split("kitscenes-longtail-challenge/")[-1], v["q"] if isinstance(v, dict) else v)
    except Exception: pass
types = {r["scenario_id"]: r["scenario_type"].split(" ", 1)[1] for r in pq.read_table("data/KITScenes-LongTail/data/test-00000-of-00001.parquet", columns=["scenario_id", "scenario_type"]).to_pylist()}
CAMS = ["front", "front_left", "front_right", "rear", "rear_left", "rear_right"]; W = lambda c: 0.5 if c == "front" else 0.1
ref = {(s, c): (R[f"outputs/ref400/hold/{s}/{c}.mp4"] + R[f"outputs/ref400/real/{s}/{c}.mp4"]) / 2 for s in types for c in CAMS}
def load(path):
    return {(r["sid"], r["cam"]): R[r["path"]] for r in csv.DictReader(open(path))}
lf017 = {}
for r in csv.DictReader(open("outputs/sub2/manifest.csv")): lf017[(r["sid"], "front")] = R[r["front_path"]]
for s in types:
    for c in CAMS[1:]: lf017[(s, c)] = R[f"outputs/sub2/sides/{s}/{c}.mp4"]
lf018 = load("outputs/sub3/choice.csv")
def cat_score(pkg, cat, k, rule):
    tot, n = 0.0, 0
    for s in types:
        if types[s] != cat: continue
        rs = {c: 100 * pkg[(s, c)] / (k * ref[(s, c)]) for c in CAMS}
        tot += sum(W(c) * min(100, rs[c]) for c in CAMS) if rule == "clip" else min(100, sum(W(c) * rs[c] for c in CAMS)); n += 1
    return tot / n
B17 = {"specifically selected": 100.00, "heavy rain": 98.41, "construction zone": 99.32, "overtake or lane change": 99.23, "intersection": 99.61, "nighttime": 100.00, "snow & wintry mix": 98.99}
ncat = collections.Counter(types.values())
others = {a: load(a) for a in sys.argv[1:]}
for rule in ("clip", "scene"):
    print(f"=== cap per {rule}")
    tot = {n: 0.0 for n in ["lf018"] + list(others)}; totlo = dict(tot)
    for cat, b in B17.items():
        def solve(target):
            lo, hi = 0.5, 2.0
            for _ in range(60):
                mid = (lo + hi) / 2
                if cat_score(lf017, cat, mid, rule) > target: lo = mid
                else: hi = mid
            return lo
        # k range consistent with lf017's displayed value (+-0.005); for 100.00: any k up to the one giving 99.995
        khi = solve(b - 0.005) ; klo = solve(min(b + 0.005, 99.99999)) if b < 100 else None
        line = f"{cat[:14]:14s} k {'<=' if klo is None else f'{klo:.4f}..'}{khi:.4f}"
        for n, pk in [("lf018", lf018)] + list(others.items()):
            v = cat_score(pk, cat, khi, rule); v2 = cat_score(pk, cat, klo, rule) if klo else None
            line += f" | {n.split('/')[-2] if '/' in n else n}: {v:.4f}" + (f"..{v2:.4f}" if v2 else "")
            tot[n] += v * ncat[cat]; totlo[n] += (v2 if v2 else v) * ncat[cat]
        print(line)
    print("   TOTAL (worst k .. best k):", {(n.split('/')[-2] if '/' in n else n): f"{tot[n]/400:.4f}..{totlo[n]/400:.4f}" for n in tot})
