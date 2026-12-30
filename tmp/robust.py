"""Throwaway: the small games of the tests with their own settings and many seeds. How much room do their limits leave?

robust.py <processes> [words...]
"""

import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
SEEDS = 16


def show(key, update, values, figures, limit):
    from learning.scenes import plain

    low = sorted(round(v, 2) for v in values)
    more = " ".join(
        f"{name} {[round(v, 3) for v in sorted(plain(figures[name]))[:: SEEDS - 1]]}"
        for name in ("entropy", "divergence", "explained_variance", "gradient")
        if name in figures
    )
    print(f"{key} | {update}: lowest {low[:5]} highest {low[-1]}, under {limit}: {sum(v < limit for v in values)} of {len(values)} | {more}", flush=True)


def passage(key, name, updates, every):
    import torch
    from learning.scenes import play
    from learning.test_games import build, crossing, face_to_face, favourite

    envs = 64
    learner = build(name, 2, seeds=SEEDS, hidden=32, learning_rate=3e-3)
    random = torch.Generator().manual_seed(0)
    once = torch.ones(SEEDS, 1, envs, dtype=torch.bool)
    never_seen = face_to_face(1, 200, random).map(lambda field: field[0, 0])
    for update in range(updates):
        figures = learner.learn(play(learner, face_to_face(SEEDS, envs, random), crossing, ended=once, progress=update / updates))
        if (update + 1) % every == 0:
            show(key, update + 1, [float(crossing(favourite(learner, run, never_seen)).mean()) for run in range(SEEDS)], figures, 0.9)


def signal(key, name, options, memory, updates, every):
    import torch
    from learning.scenes import plain, play
    from learning.test_games import build, empty

    from swarmops.contracts.control import BODY
    from swarmops.contracts.grid import Action

    steps, envs = 4, 64
    learner = build(name, 1, seeds=SEEDS, memory=memory, hidden=32, learning_rate=3e-3, discount=0.0, **options)
    random = torch.Generator().manual_seed(0)
    ended = torch.zeros(SEEDS, steps, envs, dtype=torch.bool)
    ended[:, -1] = True
    recent = []
    for update in range(updates):
        seen = empty(SEEDS, steps + 1, envs, 1, allowed=(Action.WAIT, Action.FORWARD, Action.LEFT))
        loaded = torch.randint(0, 2, (SEEDS, envs, 1), generator=random)
        seen.body[:, 0, ..., BODY.index("loaded")] = loaded.byte()
        data = play(learner, seen, torch.zeros_like, ended=ended, progress=update / updates)
        answer = torch.where(loaded == 1, Action.LEFT, Action.FORWARD)
        data.reward[:, -1] = (data.action[:, -1] == answer).float()
        figures = learner.learn(data)
        recent = [*recent[-19:], data.reward[:, -1].flatten(1).mean(dim=1)]
        if (update + 1) % every == 0:
            show(key, update + 1, plain(torch.stack(recent).mean(dim=0)), figures, 0.8)


def two_steps(key, name, updates, every):
    import torch
    from learning.test_games import TABLES, at, build, favourite

    from swarmops.learning.types import Sequences

    envs = 32
    learner = build(name, 2, seeds=SEEDS, hidden=32, learning_rate=3e-3)
    random = torch.Generator().manual_seed(0)
    ended = torch.tensor([False, True]).view(1, 2, 1).expand(SEEDS, 2, envs)
    for update in range(1, updates + 1):
        action = torch.randint(0, 2, (SEEDS, 2, envs, 2), generator=random)
        table = action[:, 0, :, 0]
        first, nothing = torch.zeros_like(table), torch.zeros(SEEDS, envs)
        earned = torch.stack([nothing, TABLES[table, action[:, 1, :, 0], action[:, 1, :, 1]]], dim=1)
        learner.learn(Sequences(
            inputs=at(torch.stack([first, table + 1, first], dim=1)), action=action.byte(), log_prob=None,
            reward=earned.unsqueeze(-1).expand(-1, -1, -1, 2), ended=ended, cut=torch.zeros_like(ended),
            memory=learner.initial_memory(envs, 2)))
        if update % every == 0:
            pays = []
            for run in range(SEEDS):
                table = favourite(learner, run, at(torch.tensor([0])))[0, 0]
                row, column = favourite(learner, run, at(table.view(1) + 1))[0]
                pays.append(int(TABLES[table, row, column]))
            print(f"{key} | {update}: {pays}", flush=True)


def constant(key):
    import torch
    from learning.scenes import plain, play
    from learning.test_games import build, empty

    from swarmops.contracts.grid import Action

    steps, envs = 100, 5
    learner = build("ippo", 1, seeds=SEEDS, hidden=32, learning_rate=3e-3)
    seen = empty(SEEDS, steps + 1, envs, 1, allowed=(Action.WAIT,))
    right = (torch.arange(SEEDS) % 2 == 0).view(SEEDS, 1, 1)
    for segment in range(80):
        over = torch.zeros(SEEDS, steps, envs, dtype=torch.bool)
        over[:, -1, segment % envs] = True
        figures = learner.learn(play(learner, seen, lambda action: torch.ones(action.shape), ended=over & ~right, cut=over & right))
        if (segment + 1) % 10 == 0:
            worth = plain(figures["value"])
            print(f"{key} | {segment + 1}: right {sorted(round(v, 1) for v in worth[::2])[:: 7]}, wrong {sorted(round(v, 1) for v in worth[1::2])[:: 7]}", flush=True)


TRIES = {
    **{f"passage {name}": (passage, (name, 100 if "ppo" in name else 300, 10 if "ppo" in name else 25)) for name in ("ippo", "mappo", "idqn", "vdn", "qmix")},
    **{f"signal {name} memory {memory}": (signal, (name, options, memory, 200, 20)) for name, options in (("ippo", {"entropy": 0.05}), ("idqn", {})) for memory in (0, 32)},
    **{f"two steps {name}": (two_steps, (name, 1000, 100)) for name in ("idqn", "vdn", "qmix")},
    "constant reward": (constant, ()),
}


def attempt(key):
    import torch

    torch.set_num_threads(1)
    function, arguments = TRIES[key]
    start = time.process_time()
    try:
        function(key, *arguments)
    except Exception as error:  # noqa: BLE001 - it is a throwaway script, and the others must go on
        print(key, type(error).__name__, error, flush=True)
    return f"{key}: {time.process_time() - start:.0f} s cpu"


if __name__ == "__main__":
    chosen = [key for key in TRIES if len(sys.argv) < 3 or any(word in key for word in sys.argv[2:])]
    with mp.get_context("spawn").Pool(int(sys.argv[1])) as pool:
        for line in pool.imap_unordered(attempt, chosen):
            print(line, flush=True)
