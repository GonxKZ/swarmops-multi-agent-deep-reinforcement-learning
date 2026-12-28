// swarmops._core: the parts of cpp/core that the package calls from Python.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"
#include "swarmops/routes.hpp"

namespace py = pybind11;
using namespace py::literals;
using namespace swarmops;

namespace {

// Every argument of these types is declared with noconvert(): another dtype or another layout is an error, not a copy.
template <class T>
using Array = py::array_t<T, py::array::c_style>;
using Column = Array<std::uint64_t>;

using Word = std::uint64_t;

using Four = std::tuple<Word, Word, Word, Word>;

Four philox(const Four& counter, const std::pair<Word, Word>& key) {
  const auto words = [](Word a, Word b, Word c, Word d) { return Block{a, b, c, d}; };
  const auto [a, b, c, d] = philox4x64(std::apply(words, counter), {key.first, key.second});
  return {a, b, c, d};
}

template <class... Columns>
py::ssize_t length(const Column& first, const Columns&... others) {
  if (first.ndim() != 1 || ((others.ndim() != 1 || others.size() != first.size()) || ...))
    throw std::invalid_argument("the columns need one dimension and the same length");
  return first.size();
}

Array<Word> draws(Word seed, const Column& env, const Column& episode, const Column& step, int use, int count) {
  const py::ssize_t envs = length(env, episode, step);
  if (use < 0 || use > static_cast<int>(Use::kPolicy)) throw std::invalid_argument("use is not one of grid.Use");
  if (count < 0) throw std::invalid_argument("count is negative");
  Array<Word> out({envs, py::ssize_t{count}});
  auto numbers = out.mutable_unchecked<2>();
  for (py::ssize_t e = 0; e < envs; ++e) {
    const Moment moment{.env = env.at(e), .episode = episode.at(e), .step = step.at(e)};
    for (int k = 0; k < count; ++k) numbers(e, k) = draw(seed, moment, static_cast<Use>(use), static_cast<unsigned>(k));
  }
  return out;
}

Array<std::uint8_t> marks_of(Word seed, const Column& env, const Column& episode, int robots) {
  const py::ssize_t envs = length(env, episode);
  if (robots < 0) throw std::invalid_argument("robots is negative");
  Array<std::uint8_t> out({envs, py::ssize_t{robots}});
  for (py::ssize_t e = 0; e < envs; ++e) {
    const Moment moment{.env = env.at(e), .episode = episode.at(e)};
    marks(seed, moment, {out.mutable_data(e), static_cast<std::size_t>(robots)});
  }
  return out;
}

Array<std::uint16_t> distances_to(const Array<std::uint8_t>& flags, std::pair<int, int> goal, bool loaded, bool turns,
                                  const std::optional<Array<bool>>& resting) {
  if (flags.ndim() != 2) throw std::invalid_argument("flags needs two dimensions, rows and columns");
  constexpr py::ssize_t kLongest = 65535;  // a cell id does not reach further, and an int always does
  if (flags.shape(0) > kLongest || flags.shape(1) > kLongest) throw std::invalid_argument("the map is too large");
  const int height = static_cast<int>(flags.shape(0)), width = static_cast<int>(flags.shape(1));
  const Layout layout{.height = height, .width = width, .border = 1};
  const FloorPlan plan({flags.data(), static_cast<std::size_t>(flags.size())}, height, width, layout);
  const auto [row, column] = goal;
  if (row < 0 || row >= height || column < 0 || column >= width)
    throw std::invalid_argument("the goal is outside the map");

  std::vector<std::uint8_t> shelves;
  if (resting) {
    if (resting->ndim() != 2 || resting->shape(0) != height || resting->shape(1) != width)
      throw std::invalid_argument("resting needs one mark per cell of the map");
    shelves.assign(static_cast<std::size_t>(layout.cells()), 0);
    for (int r = 0; r < height; ++r)
      for (int c = 0; c < width; ++c) shelves[static_cast<std::size_t>(layout.cell(r, c))] = resting->at(r, c) ? 1 : 0;
  }
  const Walk walk{.loaded = loaded, .turns = turns};
  const std::vector<std::uint16_t> steps = swarmops::distances(plan, layout.cell(row, column), walk, shelves);

  Array<std::uint16_t> out({height, width, 4});
  auto inside = out.mutable_unchecked<3>();
  for (int r = 0; r < height; ++r) {
    for (int c = 0; c < width; ++c) {
      const auto first = static_cast<std::size_t>(layout.cell(r, c)) * 4;
      for (int heading = 0; heading < 4; ++heading)
        inside(r, c, heading) = steps[first + static_cast<unsigned>(heading)];
    }
  }
  return out;
}

std::map<std::string, std::uint32_t> vocabulary() {
  const auto number = [](auto value) { return static_cast<std::uint32_t>(value); };
  return {
      {"NONE", kNone},
      {"HEADING_SHIFT", cell::kHeadingShift},
      {"Cell.WALL", cell::kWall},
      {"Cell.STORAGE", cell::kStorage},
      {"Cell.STATION", cell::kStation},
      {"Cell.CHARGER", cell::kCharger},
      {"Cell.SHELF", cell::kShelf},
      {"Cell.REQUESTED", cell::kRequested},
      {"Cell.ROBOT", cell::kRobot},
      {"Cell.LOADED", cell::kLoaded},
      {"Cell.UNSEEN", cell::kUnseen},
      {"Heading.NORTH", number(Heading::kNorth)},
      {"Heading.EAST", number(Heading::kEast)},
      {"Heading.SOUTH", number(Heading::kSouth)},
      {"Heading.WEST", number(Heading::kWest)},
      {"Action.WAIT", number(Action::kWait)},
      {"Action.FORWARD", number(Action::kForward)},
      {"Action.LEFT", number(Action::kLeft)},
      {"Action.RIGHT", number(Action::kRight)},
      {"Action.TOGGLE", number(Action::kToggle)},
      {"Event.MOVED", event::kMoved},
      {"Event.TURNED", event::kTurned},
      {"Event.LIFTED", event::kLifted},
      {"Event.STOWED", event::kStowed},
      {"Event.DELIVERED", event::kDelivered},
      {"Event.HIT_WALL", event::kHitWall},
      {"Event.HIT_SHELF", event::kHitShelf},
      {"Event.LOST_RACE", event::kLostRace},
      {"Event.SWAP", event::kSwap},
      {"Event.QUEUED", event::kQueued},
      {"Event.DEPLETED", event::kDepleted},
      {"Event.CHARGING", event::kCharging},
      {"Event.INVALID", event::kInvalid},
      {"Event.BUSY", event::kBusy},
      {"Event.FAULT", event::kFault},
      {"Event.DRAGGED", event::kDragged},
      {"Task.IDLE", number(Task::kIdle)},
      {"Task.FETCH", number(Task::kFetch)},
      {"Task.DELIVER", number(Task::kDeliver)},
      {"Task.STOW", number(Task::kStow)},
      {"Task.CHARGE", number(Task::kCharge)},
      {"Counter.DELIVERED", number(Counter::kDelivered)},
      {"Counter.MOVED_EMPTY", number(Counter::kMovedEmpty)},
      {"Counter.MOVED_LOADED", number(Counter::kMovedLoaded)},
      {"Counter.TURNED", number(Counter::kTurned)},
      {"Counter.TOGGLED", number(Counter::kToggled)},
      {"Counter.WAITED", number(Counter::kWaited)},
      {"Counter.HIT_WALL", number(Counter::kHitWall)},
      {"Counter.HIT_SHELF", number(Counter::kHitShelf)},
      {"Counter.LOST_RACE", number(Counter::kLostRace)},
      {"Counter.SWAP", number(Counter::kSwap)},
      {"Counter.QUEUED", number(Counter::kQueued)},
      {"Counter.DRAGGED", number(Counter::kDragged)},
      {"Counter.BUSY", number(Counter::kBusy)},
      {"Counter.DEPLETED", number(Counter::kDepleted)},
      {"Counter.ENERGY_SPENT", number(Counter::kEnergySpent)},
      {"Counter.ENERGY_CHARGED", number(Counter::kEnergyCharged)},
      {"Use.START", number(Use::kStart)},
      {"Use.HEADING", number(Use::kHeading)},
      {"Use.REQUEST", number(Use::kRequest)},
      {"Use.ARRIVALS", number(Use::kArrivals)},
      {"Use.SHELF", number(Use::kShelf)},
      {"Use.TIE", number(Use::kTie)},
      {"Use.FAULT", number(Use::kFault)},
      {"Use.SENSOR", number(Use::kSensor)},
      {"Use.MARK", number(Use::kMark)},
      {"Use.POLICY", number(Use::kPolicy)},
  };
}

}  // namespace

PYBIND11_MODULE(_core, m) {
  m.doc() = "Random numbers, robot marks and distances of the native engine, for the parts written in Python.";
  m.def("philox4x64", &philox, "counter"_a, "key"_a, "One block of Philox4x64-10.");
  m.def("draw", &draws, "seed"_a, "env"_a.noconvert(), "episode"_a.noconvert(), "step"_a.noconvert(), "use"_a,
        "count"_a, "[E, count]: one 64-bit draw per warehouse and index. `use` is a `contracts.grid.Use`.");
  m.def("marks", &marks_of, "seed"_a, "env"_a.noconvert(), "episode"_a.noconvert(), "robots"_a,
        "[E, robots]: the number from 1 to 255 that each robot shows during the episode, never one twice.");
  m.def("distances", &distances_to, "flags"_a.noconvert(), "goal"_a, py::kw_only(), "loaded"_a, "turns"_a = true,
        "resting"_a.noconvert() = py::none(),
        "[height, width, 4]: the tables of `Simulator.distances`, for whoever has a map and no simulator.");
  m.def("vocabulary", &vocabulary, "Numbers of grid.hpp and random.hpp by name, to compare them with grid.py.");
  m.def("compiler", [] { return std::string(SWARMOPS_COMPILER); }, "Compiler, version and options of this module.");
}
