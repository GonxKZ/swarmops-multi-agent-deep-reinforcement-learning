"""The first thing to run: one episode, from beginning to end."""

import argparse

from swarmops import dispatchers, simulators
from swarmops.cli.command import component
from swarmops.contracts.config import Component
from swarmops.contracts.evaluation import EpisodeTrace, Players
from swarmops.controllers import CONTROLLERS
from swarmops.evaluation.metrics import METRICS
from swarmops.evaluation.runner import play
from swarmops.maps.catalogue import load_suite, open_suite

HELP = "play an episode, show its metrics and check that it comes out the same again"


def configure(parser: argparse.ArgumentParser) -> None:
    for kind, default in (
        ("simulator", simulators.DEFAULT),
        ("dispatcher", dispatchers.DEFAULT),
        ("controller", "uncoordinated"),
    ):
        parser.add_argument(
            f"--{kind}",
            type=component,
            default=Component(name=default),
            metavar="NAME[:OPTION=VALUE,...]",
            help=f"one of those that `swarmops components` lists; {default} if nobody says anything",
        )


def run(arguments: argparse.Namespace) -> int:
    players = Players(simulator=arguments.simulator, dispatcher=arguments.dispatcher, controller=arguments.controller)
    trace, again = _play(players), _play(players)
    height, width = trace.floor.flags.shape
    print(f"map {trace.scenario.map}, {width} x {height}: {trace.rules.robots} robots, {len(trace.actions)} steps")
    print(*trace.floor.rows, sep="\n")
    print(", ".join(f"{role} {player.name}" for role, player in players))
    for name in METRICS.names():
        for key, value in METRICS.build(Component(name=name))(trace).items():
            print(f"  {key:<20}{value:.6g}")
    if again.digests != trace.digests:
        step = next(t for (t, one), (_, other) in zip(trace.digests, again.digests, strict=True) if one != other)
        print(f"played again, it is another episode: something is different at step {step} or before it")
        return 1
    print(f"played again, it is the same episode: its {len(trace.digests)} digests match")
    return 0


def _play(players: Players) -> EpisodeTrace:
    """The first scenario of the suite, with everything made anew."""
    suite = load_suite("demo")
    simulator = open_suite(suite, simulators.SIMULATORS.build(players.simulator), count=1)
    dispatcher = dispatchers.DISPATCHERS.build(players.dispatcher)
    return next(play(simulator, dispatcher, CONTROLLERS.build(players.controller), suite))
