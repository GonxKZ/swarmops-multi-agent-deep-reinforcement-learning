# Changelog

The format is that of [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). There are no releases yet.

## Unreleased

### Added

- `reference`, a simulator written in Python with every rule of the warehouse, checked step by step against RWARE 2.0.0 in the rules that both share, and `ghost`, the same one with robots that go through each other.
- `nearest`, a dispatcher that gives each robot the nearest order, and `uncoordinated`, a controller that sends each robot along its shortest way.
- What a policy receives at each level of information, and nothing else: the observer and the guide.
- Suites of scenarios that open whole or in parts, with a fingerprint for each map, and the `demo` suite.
- Episodes that are recorded whole and come out the same when they are played again, alone or in a batch.
- The `throughput` metric: orders delivered, per step and per hour.
- The `demo` and `components` commands.
- A core in C++20 with counter-based random numbers, robot marks, a thread pool, floor plans and distances.
- Registries that find simulators, dispatchers, controllers, action rules, metrics and learners by themselves: adding one is adding a file.
- A container that runs without privileges, without network and with a read-only file system.
