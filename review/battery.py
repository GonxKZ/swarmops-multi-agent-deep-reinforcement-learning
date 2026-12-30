"""The figures of the card about `battery`: what a robot spends when nobody is in the way and it never has to charge."""
import numpy as np

from swarmops import dispatchers, simulators
from swarmops.contracts.config import Component
from swarmops.contracts.grid import Counter
from swarmops.contracts.simulation import Energy
from swarmops.controllers import CONTROLLERS
from swarmops.evaluation.runner import play
from swarmops.maps.catalogue import load_suite, open_suite

suite = load_suite("battery")
suite = suite.model_copy(update={"rules": suite.rules.model_copy(update={"energy": Energy(capacity=1_000_000)})})
simulator = open_suite(suite, simulators.SIMULATORS.build(Component(name="ghost")), count=8)
list(play(simulator, dispatchers.DISPATCHERS.build(Component(name="nearest")), CONTROLLERS.build(Component(name="uncoordinated")), suite))
spent = simulator.state.counters[:, :, Counter.ENERGY_SPENT]
print("spent per robot: least", int(spent.min()), "most", int(spent.max()), "mean", round(float(spent.mean()), 1))
print("mean by plan", spent.mean(axis=1).round(1).tolist())
faults = load_suite("faults").rules
print("faults in an episode per robot:", faults.fault_probability * faults.episode_steps, "dropout", faults.sensor_dropout, "steps", faults.fault_steps)
