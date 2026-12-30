"""Independent look at the closed sets: my own drawing of each plan, from what docs/mapas.md says."""
import hashlib, tomllib, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
W = Path(sys.argv[1])
P = W / "src/swarmops/maps/plans"; Q = W / "src/swarmops/maps/suites"

def draw(p):
    cols, hs, a, st = p["columns"], p["heights"], p.get("aisle", 1), p.get("stations", 2)
    two, gap = p.get("two_sided", False), p.get("gap", False)
    width = cols * 2 + (cols + 1) * a
    rows = []
    if two: rows.append(("S", None))
    rows.append((".", None))
    for i, h in enumerate(hs):
        rows += [("B", i)] * h + [(".", None)]
    rows.append(("S", None))
    g = [["."] * width for _ in rows]
    blocks = {}
    for r, (kind, i) in enumerate(rows):
        if kind == "B":
            for c in range(cols):
                blocks.setdefault((i, c), []).append(r)
    keep = {}
    for (i, c), rr in blocks.items():
        near = i == len(hs) - 1 or (two and i == 0)
        if gap and near and c == cols // 2: continue
        keep[(rr[0], a + c * (2 + a), len(rr))] = rr
    seed = p.get("seed", 0)
    order = sorted(keep, key=lambda b: hashlib.sha256(f"{seed} {list(b)}".encode()).digest())
    for b in order[p.get("missing", 0):]:
        for r in keep[b]:
            g[r][b[1]] = g[r][b[1] + 1] = "X"
    f = (width - st) // 2
    edges = [len(rows) - 1] + ([0] if two else [])
    for e in edges:
        for c in range(f, f + st): g[e][c] = "G"
    n = p.get("chargers", 0)
    for d in range(width):
        for e in edges:
            for c in sorted({d, width - 1 - d}):
                pass
    # corners inwards: by distance to the nearest corner; bottom row first, left first
    cand = [(min(c, width - 1 - c), k, c, e) for k, e in enumerate(edges) for c in range(width) if g[e][c] == "."]
    for _, _, c, e in sorted(cand)[:n]: g[e][c] = "C"
    cells = [(r, c) for r in range(len(g)) for c in range(width) if g[r][c] == "."]
    cells.sort(key=lambda b: hashlib.sha256(f"{seed} {list(b)}".encode()).digest())
    for r, c in cells[:p.get("pillars", 0)]: g[r][c] = "#"
    return tuple("".join(r) for r in g)

plans = {}
for f in sorted(P.glob("*.toml")):
    d = tomllib.loads(f.read_text())
    if all(isinstance(v, dict) for v in d.values()): plans |= d
    else: plans[f.stem] = d
draws = {n: (draw(p) if "columns" in p else tuple(p["rows"])) for n, p in plans.items()}
fp = {n: hashlib.sha256("\n".join(r).encode()).hexdigest() for n, r in draws.items()}
suites = {f.stem: tomllib.loads(f.read_text()) for f in sorted(Q.glob("*.toml"))}
bad = [(s, m) for s, d in suites.items() for m, x in zip(d["maps"], d["fingerprints"], strict=True) if fp[m] != x]
print("plans", len(plans), "suites", len(suites), "fingerprints that my drawing does not give:", bad)

def arr(n): return np.array([list(r) for r in draws[n]])
def bones(n):
    a = arr(n); a = np.where(np.isin(a, ["G", "C"]), ".", a)
    ways = [np.rot90(s, k) for s in (a, np.fliplr(a)) for k in range(4)]
    return min((w.shape, "".join(w.ravel())) for w in ways)
def trimmed(n):
    """Blocks without the empty rows and columns of the border."""
    a = arr(n); a = np.where(np.isin(a, ["G", "C"]), ".", a)
    r = np.where((a != ".").any(axis=1))[0]; c = np.where((a != ".").any(axis=0))[0]
    a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    ways = [np.rot90(s, k) for s in (a, np.fliplr(a)) for k in range(4)]
    return min((w.shape, "".join(w.ravel())) for w in ways)
B = {n: bones(n) for n in plans}; T = {n: trimmed(n) for n in plans}
apart = ["train", "validation", "test-family", "test-large", "test-shape", "train-dense", "validation-dense", "test-dense"]
homes = defaultdict(set)
for s in apart:
    for m in suites[s]["maps"]: homes[B[m]].add(s)
print("same blocks in two sets:", [v for v in homes.values() if len(v) > 1])
print("\ndistinct blocks / plans in each set")
for s in [*apart, "train-maps", "battery", "faults"]:
    ms = suites[s]["maps"]
    print(f"  {s:18}{len({B[m] for m in ms}):4} / {len(ms)}   without the border: {len({T[m] for m in ms})}")
ms = suites["train-maps"]["maps"]
again = [v for v in ({b: [m for m in ms if B[m] == b] for b in {B[m] for m in ms}}).values() if len(v) > 1]
print("train-maps that repeat blocks:", [[(m, plans[m]) for m in v] for v in again])
print("\nsame blocks but for the empty border (stations on the other side), across sets of different split")
split = {s: suites[s]["split"] for s in apart}
for s in ("test-family", "validation", "test-shape", "test-large", "test-dense", "validation-dense"):
    hits = []
    for m in suites[s]["maps"]:
        for o in apart:
            if split[o] != split[s]:
                for k in suites[o]["maps"]:
                    if T[k] == T[m]: hits.append((m, k))
    print(f"  {s}: {len({h[0] for h in hits})} of {len(suites[s]['maps'])}", hits[:12])
print("\nstations, aisle, cells of aisle, shelves")
for s in [*apart, "train-maps"]:
    ms = suites[s]["maps"]
    st = Counter(plans[m].get("stations", 2) for m in ms); ai = Counter(plans[m].get("aisle", 1) for m in ms)
    cells = [sum(r.count(c) for r in draws[m] for c in ".GC") for m in ms]; sh = [sum(r.count("X") for r in draws[m]) for m in ms]
    print(f"  {s:18} st {dict(sorted(st.items()))} aisle {dict(sorted(ai.items()))} cells {min(cells)}-{max(cells)} mean {np.mean(cells):.1f} shelves {min(sh)}-{max(sh)} mean {np.mean(sh):.1f}")

print("\n--- pairs, side by side: the second one turned upside down")
for one, other in (("test-family-008", "train-065"), ("test-family-006", "train-093"), ("test-family-014", "train-010"), ("validation-008", "train-002")):
    print(one, plans[one], "|", other, plans[other])
    a, b = draws[one], draws[other][::-1]
    if one == "test-family-008":
        w = max(len(a), len(b))
        for r in range(w): print("   ", a[r] if r < len(a) else "", "   ", b[r] if r < len(b) else "")
print("\n--- halves of test-family")
ms = suites["test-family"]["maps"]
for half in (ms[:16], ms[16:]):
    print(Counter(plans[m].get("stations", 2) for m in half), Counter((plans[m]["columns"], len(plans[m]["heights"])) for m in half),
          "aisle2", sum(plans[m].get("aisle", 1) == 2 for m in half),
          "cells", np.mean([sum(r.count(c) for r in draws[m] for c in ".GC") for m in half]), "shelves", np.mean([sum(r.count("X") for r in draws[m]) for m in half]))
g = defaultdict(Counter)
for s in ("train", "validation", "test-family", "train-maps"):
    for m in suites[s]["maps"]: g[s][(plans[m]["columns"], len(plans[m]["heights"])), plans[m].get("stations", 2)] += 1
for s in g: print(s, {k: g[s][k] for k in sorted(g[s])})
