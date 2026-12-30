// swarmops._planning: the planners, for swarmops.controllers and swarmops.action_rules.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/planning/team.hpp"

namespace py = pybind11;
using namespace py::literals;
using namespace swarmops;
using namespace swarmops::planning;

namespace {

// Every argument of these types is declared with noconvert(): another dtype or another layout is an error, not a copy.
template <class T>
using Array = py::array_t<T, py::array::c_style>;

template <class T>
void expect(const Array<T>& array, std::initializer_list<py::ssize_t> shape, const char* name) {
  bool same = array.ndim() == static_cast<py::ssize_t>(shape.size());
  py::ssize_t axis = 0;
  for (const py::ssize_t size : shape) same = same && array.shape(axis++) == size;
  if (!same) throw std::invalid_argument(std::string(name) + " has another shape");
}

template <class T>
std::span<const T> view(const Array<T>& array, std::initializer_list<py::ssize_t> shape, const char* name) {
  expect(array, shape, name);
  return {array.data(), static_cast<std::size_t>(array.size())};
}

// A team works on what it remembers. Without the lock of Python, a second thread could come in while the first one is
// still at it: it gets an error.
class Guarded {
 public:
  explicit Guarded(Team::Setup setup) : team(std::move(setup)) {}

  template <class Body>
  void alone(Body body) {
    if (busy_.exchange(true, std::memory_order_acquire))
      throw std::runtime_error("these planners are already working in another thread");
    try {
      const py::gil_scoped_release unlocked;
      body();
    } catch (...) {
      busy_.store(false, std::memory_order_release);
      throw;
    }
    busy_.store(false, std::memory_order_release);
  }

  Team team;

 private:
  std::atomic<bool> busy_{false};
};

using Column = Array<std::uint32_t>;
using Places = Array<std::uint16_t>;
using Marks = Array<std::uint8_t>;

Batch batch(const Team& team, const Column& episode, const Column& step, const Places& cells, const Places& headings,
            const Places& loads, const Places& busy, const Array<std::int32_t>& energy, const Places& codes) {
  const py::ssize_t envs = team.envs(), robots = team.robots();
  if (codes.ndim() != 3 || codes.shape(0) != envs || codes.size() != envs * team.cells())
    throw std::invalid_argument("codes has another shape");
  Batch now;
  now.episode = view(episode, {envs}, "episode");
  now.step = view(step, {envs}, "step");
  now.robots.cells = view(cells, {envs, robots}, "cells");
  now.robots.headings = view(headings, {envs, robots}, "headings");
  now.robots.loads = view(loads, {envs, robots}, "loads");
  now.robots.busy = view(busy, {envs, robots}, "busy");
  now.robots.energy = view(energy, {envs, robots}, "energy");
  now.robots.codes = {codes.data(), static_cast<std::size_t>(codes.size())};
  return now;
}

std::span<std::uint8_t> output(const Team& team, Marks& actions) {
  expect(actions, {team.envs(), team.robots()}, "actions");
  return {actions.mutable_data(), static_cast<std::size_t>(actions.size())};
}

Method method_of(const std::string& name) {
  const std::map<std::string, Method> methods{{"dijkstra", Method::kDijkstra},
                                              {"astar", Method::kAstar},
                                              {"prioritized", Method::kPrioritized},
                                              {"cooperative", Method::kCooperative},
                                              {"inheritance", Method::kInheritance}};
  const auto found = methods.find(name);
  if (found == methods.end()) throw std::invalid_argument("there is no method called " + name);
  return found->second;
}

}  // namespace

PYBIND11_MODULE(_planning, m) {
  m.doc() = "Planners that move the robots of many warehouses at once.";
  py::class_<Guarded>(m, "Team", "One planner for a batch of warehouses, with what it remembers of each one.")
      .def(py::init([](const std::vector<Marks>& maps, std::tuple<int, int, int> layout, std::vector<int> map_of,
                       int robots, bool following, int lift_steps, int service_steps,
                       std::tuple<int, int, int, int> costs, std::uint64_t seed, std::uint64_t first_env, int threads,
                       const std::string& method, int window, int reserve, bool inherits, int horizon,
                       std::int64_t nodes) {
             const auto [height, width, border] = layout;
             const auto [move, move_loaded, turn, toggle] = costs;
             Team::Setup setup;
             for (const Marks& map : maps) {
               if (map.ndim() != 2) throw std::invalid_argument("a map needs two dimensions, rows and columns");
               setup.maps.emplace_back(std::span(map.data(), static_cast<std::size_t>(map.size())),
                                       static_cast<int>(map.shape(0)), static_cast<int>(map.shape(1)),
                                       Layout{height, width, border});
             }
             setup.map_of = std::move(map_of);
             setup.robots = robots;
             setup.rules = {following, lift_steps, service_steps, move, move_loaded, turn, toggle};
             setup.settings = {method_of(method), {window, reserve, nodes}, inherits, {horizon, nodes}};
             setup.seed = seed;
             setup.first_env = first_env;
             setup.threads = threads;
             return std::make_unique<Guarded>(std::move(setup));
           }),
           py::kw_only(), "maps"_a.noconvert(), "layout"_a, "map_of"_a, "robots"_a, "following"_a, "lift_steps"_a,
           "service_steps"_a, "costs"_a, "seed"_a, "first_env"_a, "threads"_a, "method"_a, "window"_a = 10,
           "reserve"_a = 3, "inherits"_a = true, "horizon"_a = 256, "nodes"_a = 100'000,
           "`maps` are flags, [height, width], and `map_of` says which one each warehouse plays. `layout` is height, "
           "width and border; `costs`, the energy of advancing, of advancing loaded, of a turn and of lifting.")
      .def(
          "reset",
          [](Guarded& self, const std::optional<Array<bool>>& mask) {
            const int envs = self.team.envs();
            if (mask) expect(*mask, {envs}, "mask");
            self.alone([&] {
              for (int env = 0; env < envs; ++env)
                if (!mask || mask->data()[env]) self.team.forget(env);
            });
          },
          "mask"_a.noconvert() = py::none(), "Forget the episode of the marked warehouses, or of all.")
      .def(
          "act",
          [](Guarded& self, const Column& episode, const Column& step, const Places& cells, const Places& headings,
             const Places& loads, const Places& busy, const Array<std::int32_t>& energy, const Places& codes,
             const Marks& tasks, const Places& goals, Marks& actions) {
            Batch now = batch(self.team, episode, step, cells, headings, loads, busy, energy, codes);
            const py::ssize_t envs = self.team.envs(), robots = self.team.robots();
            now.robots.tasks = view(tasks, {envs, robots}, "tasks");
            now.robots.goals = view(goals, {envs, robots}, "goals");
            const std::span<std::uint8_t> out = output(self.team, actions);
            self.alone([&] { self.team.act(now, out); });
          },
          "episode"_a.noconvert(), "step"_a.noconvert(), "cells"_a.noconvert(), "headings"_a.noconvert(),
          "loads"_a.noconvert(), "busy"_a.noconvert(), "energy"_a.noconvert(), "codes"_a.noconvert(),
          "tasks"_a.noconvert(), "goals"_a.noconvert(), "actions"_a.noconvert(),
          "Write an action for each robot, [envs, robots], from the arrays of `StateView` and of `Goals`.")
      .def(
          "choose",
          [](Guarded& self, const Column& episode, const Column& step, const Places& cells, const Places& headings,
             const Places& loads, const Places& busy, const Array<std::int32_t>& energy, const Places& codes,
             const Array<double>& scores, Marks& actions) {
            const Batch now = batch(self.team, episode, step, cells, headings, loads, busy, energy, codes);
            const auto wanted = view(scores, {self.team.envs(), self.team.robots(), kActions}, "scores");
            const std::span<std::uint8_t> out = output(self.team, actions);
            self.alone([&] { self.team.choose(now, wanted, out); });
          },
          "episode"_a.noconvert(), "step"_a.noconvert(), "cells"_a.noconvert(), "headings"_a.noconvert(),
          "loads"_a.noconvert(), "busy"_a.noconvert(), "energy"_a.noconvert(), "codes"_a.noconvert(),
          "scores"_a.noconvert(), "actions"_a.noconvert(),
          "Priority inheritance with the scores of somebody else, [envs, robots, 5], the higher the better.")
      .def(
          "notes",
          [](Guarded& self, int env) {
            Notes notes;
            self.alone([&] { notes = self.team.notes(env); });
            return std::tuple(notes.failed, notes.inherited, notes.opened);
          },
          "env"_a,
          "Of its current episode: plans not found, steps that priority inheritance decided and nodes opened.");
  m.def("compiler", [] { return std::string(SWARMOPS_COMPILER); }, "Compiler, version and options of this module.");
}
