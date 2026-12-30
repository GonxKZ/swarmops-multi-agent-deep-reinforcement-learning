// swarmops._engine: the engine, for swarmops/simulators/native.py. Here there are no rules of the game. It looks at the
// arrays before anybody touches them, and lets the other threads of Python run during a step.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/routes.hpp"

namespace py = pybind11;
using namespace py::literals;
using namespace swarmops;
using engine::Engine;

namespace {

// An array as it comes. Whoever knows what it is for looks at it later, and can say what is wrong with it.
template <class T>
struct Given {
  py::handle array;
};
template <class T>
using Lent = std::optional<Given<T>>;

}  // namespace

namespace pybind11::detail {

template <class T>
struct type_caster<Given<T>> {
  PYBIND11_TYPE_CASTER(Given<T>,
                       const_name("numpy.typing.NDArray[") + npy_format_descriptor<T>::name + const_name("]"));
  bool load(handle source, bool /*convert*/) {
    value.array = source;
    return isinstance<array>(source);
  }
};

// The words of `contracts.simulation.Tie`.
template <>
struct type_caster<engine::Tie> {
  PYBIND11_TYPE_CASTER(engine::Tie, const_name("str"));
  bool load(handle source, bool /*convert*/) {
    const auto word = isinstance<str>(source) ? source.cast<std::string>() : std::string();
    if (word == "random") {
      value = engine::Tie::kRandom;
    } else if (word == "index") {
      value = engine::Tie::kIndex;
    } else if (word == "given") {
      value = engine::Tie::kGiven;
    } else {
      return false;
    }
    return true;
  }
};

}  // namespace pybind11::detail

namespace {

using Shape = std::vector<py::ssize_t>;

// The memory of an array that has to be exactly so. Nothing is converted or copied: the result would be written in the
// copy, and nobody would see it.
template <class T>
std::span<const T> read(std::string_view name, const Given<T>& given, const Shape& shape) {
  const auto array = py::reinterpret_borrow<py::array>(given.array);
  const py::dtype wanted = py::dtype::of<T>();
  if (!py::isinstance<py::array_t<T, 0>>(array))
    throw py::type_error(
        py::str("{}: it takes an array of {}, and this one is of {}").format(name, wanted, array.dtype()));
  constexpr int kPlain = int{py::array::c_style} | int{py::detail::npy_api::NPY_ARRAY_ALIGNED_};
  const bool fits = std::ranges::equal(std::span(array.shape(), static_cast<std::size_t>(array.ndim())), shape);
  if (!fits || (array.flags() & kPlain) != kPlain)
    throw py::value_error(py::str("{}: it takes a contiguous and aligned array of shape {}, and this one has {}")
                              .format(name, py::tuple(py::cast(shape)), array.attr("shape")));
  return {static_cast<const T*>(array.data()), static_cast<std::size_t>(array.size())};
}

template <class T>
std::span<T> write(std::string_view name, const Lent<T>& given, const Shape& shape) {
  if (!given) return {};
  const std::size_t size = read(name, *given, shape).size();
  auto array = py::reinterpret_borrow<py::array>(given->array);
  if (!array.writeable()) throw py::value_error(py::str("{}: nobody can write in this array").format(name));
  return {static_cast<T*>(array.mutable_data()), size};
}

FloorPlan floor_plan(const Given<std::uint8_t>& flags, Layout layout) {
  const auto array = py::reinterpret_borrow<py::array>(flags.array);
  if (array.ndim() != 2) throw py::value_error("a map has two dimensions, rows and columns");
  if (array.shape(0) > layout.height || array.shape(1) > layout.width)
    throw py::value_error("the map does not fit in the layout");
  const std::span<const std::uint8_t> marks = read("a map", flags, {array.shape(0), array.shape(1)});
  return {marks, static_cast<int>(array.shape(0)), static_cast<int>(array.shape(1)), layout};
}

std::unique_ptr<Engine> engine_of(const std::vector<Given<std::uint8_t>>& maps, int height, int width,
                                  const engine::Rules& rules, const engine::Batch& batch) {
  std::vector<FloorPlan> plans;
  plans.reserve(maps.size());
  for (const Given<std::uint8_t>& flags : maps) plans.push_back(floor_plan(flags, {height, width, rules.sensor_range}));
  return std::make_unique<Engine>(rules, batch, std::move(plans));
}

// [E, A], as NumPy wants it.
Shape per_robot(const Engine& engine) { return {engine.game().batch.envs, engine.game().rules.robots}; }

// All the arrays of `StepArrays`, also for `reset`, which does not write in every one: a wrong one is an error now and
// not in the first step.
engine::Outputs lend(const Engine& engine, const Lent<std::uint16_t>& window, const Lent<std::uint8_t>& allowed,
                     const Lent<std::uint32_t>& events, const Lent<float>& reward, const Lent<std::uint32_t>& wait,
                     const Lent<bool>& truncated, const Lent<float>& rware) {
  const Shape robots = per_robot(engine);
  const auto side = static_cast<py::ssize_t>(engine.game().rules.side());
  return {.window = write("window", window, {robots[0], robots[1], side, side}),
          .allowed = write("allowed", allowed, robots),
          .events = write("events", events, robots),
          .reward = write("reward", reward, robots),
          .wait = write("wait", wait, robots),
          .truncated = write("truncated", truncated, {robots[0]}),
          .rware = write("rware", rware, {robots[0], robots[1], 8 + 7 * side * side})};
}

void reset(Engine& engine, const Lent<bool>& mask, const Lent<std::uint16_t>& window, const Lent<std::uint8_t>& allowed,
           const Lent<std::uint32_t>& events, const Lent<float>& reward, const Lent<std::uint32_t>& wait,
           const Lent<bool>& truncated, const Lent<float>& rware) {
  const std::span<const bool> chosen = mask ? read("mask", *mask, {engine.game().batch.envs}) : std::span<const bool>{};
  const engine::Outputs out = lend(engine, window, allowed, events, reward, wait, truncated, rware);
  const py::gil_scoped_release others;
  engine.reset(chosen, out);
}

void step(Engine& engine, const Given<std::uint8_t>& actions, const Lent<std::uint16_t>& window,
          const Lent<std::uint8_t>& allowed, const Lent<std::uint32_t>& events, const Lent<float>& reward,
          const Lent<std::uint32_t>& wait, const Lent<bool>& truncated, const Lent<float>& rware) {
  const std::span<const std::uint8_t> chosen = read("actions", actions, per_robot(engine));
  const engine::Outputs out = lend(engine, window, allowed, events, reward, wait, truncated, rware);
  const py::gil_scoped_release others;
  engine.step(chosen, out);
}

py::array_t<std::uint32_t> orders(const Engine& engine, int env) {
  const std::vector<engine::Order> list = engine.orders(env);
  py::array_t<std::uint32_t> out({std::ssize(list), py::ssize_t{2}});
  auto pairs = out.mutable_unchecked<2>();
  for (std::size_t k = 0; k < list.size(); ++k) {
    pairs(static_cast<py::ssize_t>(k), 0) = list[k].shelf;
    pairs(static_cast<py::ssize_t>(k), 1) = list[k].born;
  }
  return out;
}

py::array_t<std::uint16_t> distances_to(const Engine& engine, int goal, bool loaded, int map_index, bool turns,
                                        std::optional<int> env) {
  const Layout& layout = engine.game().layout;
  const Walk walk{.loaded = loaded, .turns = turns};
  const std::vector<std::uint16_t> steps =
      env ? engine.distances_now(*env, goal, walk) : engine.distances(map_index, goal, walk);
  py::array_t<std::uint16_t> out({layout.height, layout.width, 4});  // without the border
  for (int row = 0; row < layout.height; ++row)
    std::copy_n(steps.begin() + std::ptrdiff_t{layout.cell(row, 0)} * 4, std::ptrdiff_t{layout.width} * 4,
                out.mutable_data(row));
  return out;
}

py::bytes snapshot(const Engine& engine, int env) {
  const std::vector<std::uint32_t> copy = engine.snapshot(env);
  std::string bytes(copy.size() * sizeof(std::uint32_t), '\0');
  std::memcpy(bytes.data(), copy.data(), bytes.size());
  return bytes;
}

void restore(Engine& engine, int env, const py::bytes& data) {
  const std::string_view bytes = data;
  if (bytes.size() % sizeof(std::uint32_t) != 0) throw py::value_error("the copy has been cut");
  std::vector<std::uint32_t> copy(bytes.size() / sizeof(std::uint32_t));
  std::memcpy(copy.data(), bytes.data(), bytes.size());
  engine.restore(env, copy);
}

// An array over the memory of the engine, which keeps it alive. It follows every step, and nobody can write in it.
template <class T>
py::array_t<T> view(const py::object& self, const std::vector<T>& memory, Shape shape) {
  py::array_t<T> array(std::move(shape), memory.data(), self);
  array.attr("setflags")("write"_a = false);
  return array;
}

// Declares a property that shows that array of the state.
template <class T>
void show(py::class_<Engine>& type, const char* name, std::vector<T> engine::State::* memory,
          Shape (*shape)(const Engine&)) {
  type.def_property_readonly(name, [memory, shape](const py::object& self) {
    const auto& engine = self.cast<const Engine&>();
    return view(self, engine.state().*memory, shape(engine));
  });
}

}  // namespace

PYBIND11_MODULE(_engine, m) {
  m.doc() = "The engine: many warehouses that play at once. `swarmops.simulators.native` makes a `Simulator` of it.";
  m.attr("RULES_VERSION") = engine::kRulesVersion;
  m.def("compiler", [] { return std::string(SWARMOPS_COMPILER); }, "Compiler, version and options of this module.");

  py::class_<engine::Energy>(m, "Energy")
      .def(py::init<int, int, int, int, int, int, int>(), py::kw_only(), "capacity"_a, "wait"_a, "move"_a,
           "move_loaded"_a, "turn"_a, "toggle"_a, "charge"_a);
  py::class_<engine::Rules>(m, "Rules", "Those of `contracts.simulation`, with each probability as a threshold.")
      .def(py::init<int, int, std::optional<std::vector<std::uint64_t>>, bool, int, int, bool, engine::Tie,
                    engine::Energy, int, int, std::uint64_t, int, std::uint64_t>(),
           py::kw_only(), "robots"_a, "open_orders"_a, "arrivals"_a, "reissue_lifted"_a, "episode_steps"_a,
           "sensor_range"_a, "following"_a, "tie"_a, "energy"_a, "lift_steps"_a, "service_steps"_a, "fault"_a,
           "fault_steps"_a, "dropout"_a);
  py::class_<engine::Batch>(m, "Batch")
      .def(py::init<int, std::uint64_t, std::uint64_t, std::uint64_t, int>(), py::kw_only(), "envs"_a, "first_env"_a,
           "seed"_a, "demand_seed"_a, "threads"_a);

  py::class_<Engine> type(m, "Engine");
  type.def(py::init(&engine_of), "maps"_a, py::kw_only(), "height"_a, "width"_a, "rules"_a, "batch"_a)
      .def("reset", &reset, "mask"_a, "window"_a, "allowed"_a, "events"_a, "reward"_a, "wait"_a, "truncated"_a,
           "rware"_a)
      .def("step", &step, "actions"_a, "window"_a, "allowed"_a, "events"_a, "reward"_a, "wait"_a, "truncated"_a,
           "rware"_a)
      .def("restart", &Engine::restart, "env"_a, "episode"_a)
      .def(
          "set_priority",
          [](Engine& engine, const Given<std::uint32_t>& keys) {
            engine.set_priority(read("keys", keys, per_robot(engine)));
          },
          "keys"_a)
      .def("orders", &orders, "env"_a)
      .def("distances", &distances_to, "goal"_a, py::kw_only(), "loaded"_a, "map_index"_a, "turns"_a, "env"_a)
      .def("digest", &Engine::digest, "env"_a)
      .def("snapshot", &snapshot, "env"_a)
      .def("restore", &restore, "env"_a, "data"_a);

  const auto per_env = [](const Engine& engine) { return Shape{engine.game().batch.envs}; };
  const auto per_shelf = [](const Engine& engine) { return Shape{engine.game().batch.envs, engine.game().shelves}; };
  const auto per_cell = [](const Engine& engine) {
    const Layout& layout = engine.game().layout;
    return Shape{engine.game().batch.envs, layout.height + 2 * layout.border, layout.stride()};
  };
  const auto per_counter = [](const Engine& engine) {
    return Shape{engine.game().batch.envs, engine.game().rules.robots, kCounters};
  };
  show(type, "episode", &engine::State::episode, per_env);
  show(type, "clock", &engine::State::clock, per_env);
  show(type, "rejected", &engine::State::rejected, per_env);
  show(type, "cells", &engine::State::cells, per_robot);
  show(type, "headings", &engine::State::headings, per_robot);
  show(type, "loads", &engine::State::loads, per_robot);
  show(type, "busy", &engine::State::busy, per_robot);
  show(type, "energy", &engine::State::energy, per_robot);
  show(type, "shelf_cells", &engine::State::shelf_cells, per_shelf);
  show(type, "shelf_since", &engine::State::since, per_shelf);
  show(type, "codes", &engine::State::codes, per_cell);
  show(type, "counters", &engine::State::counters, per_counter);
}
