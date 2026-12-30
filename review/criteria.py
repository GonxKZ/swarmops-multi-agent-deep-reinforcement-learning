"""The criteria of P03, one by one, with my own comparisons and not with the functions that it adds (except to load)."""
import sys, time
from collections import defaultdict
from itertools import combinations
import numpy as np
W = sys.argv[1]
sys.path.insert(0, W + "/tests")
from published import floor_plan
from swarmops.contracts.grid import Cell
from swarmops.contracts.maps import WarehouseMap
from swarmops.maps import catalogue
from swarmops.maps.checks import check_plan

t = time.time()
print("== 1. The four of RWARE, cell by cell")
for size in ("tiny", "small", "medium", "large"):
    ours, theirs = catalogue.load_map(f"rware-{size}"), floor_plan(size)
    print("  ", size, ours.flags.shape, "equal" if np.array_equal(ours.flags, theirs.flags) else "DIFFERENT", int((ours.flags == Cell.STORAGE).sum()), "shelves")

names = catalogue.names("suites")
suites = {n: catalogue.load_suite(n) for n in names}
maps = {m for s in suites.values() for m in s.maps}
floors = {m: catalogue.load_map(m) for m in maps}
print("== 2.", len(suites), "suites,", len(maps), "maps in them; fingerprints wrong:",
      [(s.name, m) for s in suites.values() for m, f in zip(s.maps, s.fingerprints, strict=True) if floors[m].fingerprint != f])

def eight(a):
    return {(w.shape, w.tobytes()) for s in (a, a[:, ::-1]) for k in range(4) for w in [np.ascontiguousarray(np.rot90(s, k))]}
print("== 3. The same plan, turned or in a mirror, in two of train, validation and test")
split = defaultdict(set)
for s in suites.values():
    for m in s.maps: split[m].add(s.split)
images = {m: eight(floors[m].flags) for m in maps}
twins = [(a, b) for a, b in combinations(sorted(maps), 2) if (split[a] | split[b]) - {"calibration", "demo"} and split[a] != split[b]
         and not {"calibration", "demo"} & (split[a] | split[b]) and images[a] & images[b]]
print("   whole plans:", twins)
print("   splits of each plan that is in more than one:", {m: v for m, v in split.items() if len(v) > 1})
print("   train-maps in train:", set(suites["train-maps"].maps) <= set(suites["train"].maps))
def numbers(s): return range(s.first_env, s.first_env + s.episodes_per_map * len(s.maps))
clash = []
for a, b in combinations(suites.values(), 2):
    x, y = numbers(a), numbers(b)
    if max(x.start, y.start) < min(x.stop, y.stop) and (a.seed == b.seed or a.demand_seed == b.demand_seed): clash.append((a.name, b.name))
print("   suites that share numbers and seed:", clash)
print("   tune-tiny-4", numbers(suites["tune-tiny-4"]), "rware-tiny-4", numbers(suites["rware-tiny-4"]))
print("== 4. Sizes, robots and shelves")
for n, s in suites.items():
    cells = [int(((f.flags & (Cell.WALL | Cell.STORAGE)) == 0).sum()) for f in (floors[m] for m in s.maps)]
    shelves = [int((floors[m].flags == Cell.STORAGE).sum()) for m in s.maps]
    need = s.rules.robots + s.rules.open_orders
    small = [m for m, k in zip(s.maps, shelves, strict=True) if k < need]
    if n.startswith(("rware", "tune", "fixed")) and not small: continue
    print(f"   {n:18} {s.split:11} robots {s.rules.robots:2} orders {s.rules.open_orders:2} maps {len(s.maps):3} cells {min(cells)}-{max(cells)} density {s.rules.robots/max(cells):.3f}-{s.rules.robots/min(cells):.3f} shelves {min(shelves)}+ numbers {numbers(s)} seed {s.seed}/{s.demand_seed}" + (f" FEWER SHELVES THAN robots+orders: {small}" if small else ""))
print("== 5. Every plan passes check_plan, and by my own search")
from collections import deque
def reach(f):
    h, w = f.shape; free = (f & (Cell.WALL | Cell.STORAGE)) == 0
    for r, c in np.argwhere(f == Cell.STORAGE):
        if not any(0 <= r+i < h and 0 <= c+j < w and free[r+i, c+j] for i, j in ((0,1),(1,0),(0,-1),(-1,0))): return False
    start = tuple(np.argwhere(f == Cell.STATION)[0]); seen = {start}; q = deque([start])
    while q:
        r, c = q.popleft()
        for i, j in ((0,1),(1,0),(0,-1),(-1,0)):
            p = (r+i, c+j)
            if 0 <= p[0] < h and 0 <= p[1] < w and free[p] and p not in seen: seen.add(p); q.append(p)
    return len(seen) == int(free.sum())
bad = []
for m, f in floors.items():
    try: check_plan(f); ok = True
    except ValueError as e: ok = False
    if not ok or not reach(f.flags): bad.append(m)
print("   plans that fail:", bad)
rng = np.random.default_rng(3); agree = disagree = rejected = 0
for _ in range(4000):
    h, w = rng.integers(2, 8, 2); f = rng.choice([0, 0, 0, Cell.STORAGE, Cell.STORAGE, Cell.WALL, Cell.STATION, Cell.CHARGER], size=(h, w)).astype(np.uint8)
    if not (f == Cell.STORAGE).any() or not (f == Cell.STATION).any(): continue
    try: check_plan(WarehouseMap("r", f)); ok = True
    except ValueError: ok = False
    mine = reach(f); agree += ok == mine; disagree += ok != mine; rejected += not mine
print("   random plans: agree", agree, "disagree", disagree, "rejected", rejected)
print(f"{time.time()-t:.1f} s")
