"""What I propose: the empty border does not count in `skeleton`, and `train-maps` takes different blocks."""
from pathlib import Path

checks, sets = Path("src/swarmops/maps/checks.py"), Path("src/swarmops/maps/sets.py")
text = checks.read_text()
old = "    flags = floor.flags & (Cell.WALL | Cell.STORAGE)\n    ways ="
new = (
    "    flags = floor.flags & (Cell.WALL | Cell.STORAGE)\n"
    "    rows, columns = flags.any(axis=1).nonzero()[0], flags.any(axis=0).nonzero()[0]\n"
    "    flags = flags[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]  # the stations take one more row at their side\n"
    "    ways ="
)
assert text.count(old) == 1
checks.write_text(text.replace(old, new))
text = sets.read_text()
old = '    again = [name for name in train if sets["train"][name].group in KNOWN][:32]\n'
new = (
    "    different = dict[object, str]()  # the first plan of `train` with each arrangement of blocks\n"
    "    for name in train:\n"
    '        if sets["train"][name].group in KNOWN:\n'
    "            different.setdefault(skeleton(floors[name]), name)\n"
    "    again = list(different.values())[:32]\n"
)
assert text.count(old) == 1
sets.write_text(text.replace(old, new))
