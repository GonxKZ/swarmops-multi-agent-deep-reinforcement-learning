// Some bytes draw a warehouse full of robots with work to do, and a planner moves them for a few steps. Whatever the
// bytes say, the referee must not have to stop anybody.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "stage.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/planning/shortest.hpp"
#include "swarmops/planning/team.hpp"

namespace swarmops::planning::test {

class Bytes {
 public:
  explicit Bytes(std::span<const std::uint8_t> bytes) : bytes_(bytes) {}
  int next(std::size_t options) {  // 0 when there are none left
    return at_ < bytes_.size() && options > 0 ? static_cast<int>(bytes_[at_++] % options) : 0;
  }
  template <class T>
  const T& one_of(const std::vector<T>& options) {
    return options[static_cast<std::size_t>(next(options.size()))];
  }

 private:
  std::span<const std::uint8_t> bytes_;
  std::size_t at_ = 0;
};

inline Stage draw(Bytes& bytes) {
  const int height = 1 + bytes.next(6), width = 2 + bytes.next(6);
  std::string marks(static_cast<std::size_t>(height * width), '.');
  for (char& mark : marks) mark = "....XXG#C"[bytes.next(9)];
  marks.front() = 'X';
  marks.back() = 'G';
  std::vector<Place> free;
  for (int cell = 0; cell < height * width; ++cell)
    if (marks[static_cast<std::size_t>(cell)] != '#') free.emplace_back(cell / width, cell % width);

  Rules rules{.following = bytes.next(3) > 0, .lift_steps = 1 + bytes.next(3), .service_steps = bytes.next(3)};
  const bool batteries = bytes.next(3) == 0;
  if (batteries) {
    rules.move = 1 + bytes.next(3);
    rules.move_loaded = 1 + bytes.next(4);
    rules.turn = bytes.next(4);
    rules.toggle = bytes.next(4);
  }
  std::vector<Actor> actors(static_cast<std::size_t>(1 + bytes.next(std::min<std::size_t>(free.size(), 10))));
  for (Actor& actor : actors) {
    const auto chosen = free.begin() + bytes.next(free.size());
    actor.place = *chosen;
    free.erase(chosen);
    actor.heading = static_cast<Heading>(bytes.next(4));
    actor.loaded = bytes.next(2) == 1;
    actor.busy = bytes.next(4) == 0 ? bytes.next(4) : 0;
    actor.energy = batteries ? bytes.next(40) : 0;
  }
  Stage stage(width, marks, actors, rules);
  for (const std::uint16_t cell : stage.floor.plan.storage())  // some places have no shelf
    if ((stage.codes[cell] & cell::kLoaded) == 0 && bytes.next(3) == 2)
      stage.codes[cell] &= static_cast<std::uint16_t>(~cell::kShelf);
  return stage;
}

// What a dispatcher would do: whoever has finished gets something else. Two robots may get the same goal.
inline void assign(Stage& stage, Bytes& bytes) {
  const FloorPlan& plan = stage.floor.plan;
  std::vector<std::uint16_t> shelves, places;
  for (const std::uint16_t cell : plan.storage()) {
    const unsigned code = stage.codes[cell] & (cell::kShelf | cell::kLoaded);
    if (code == cell::kShelf) shelves.push_back(cell);
    if (code == 0) places.push_back(cell);
  }
  const std::vector<std::uint16_t> stations(plan.stations().begin(), plan.stations().end());
  const std::vector<std::uint16_t> chargers(plan.chargers().begin(), plan.chargers().end());
  for (std::size_t robot = 0; robot < stage.cells.size(); ++robot) {
    const bool loaded = stage.loads[robot] != kNone;
    const auto task = static_cast<Task>(stage.tasks[robot]);
    const std::uint16_t goal = stage.goals[robot];
    const bool goes = (task == Task::kFetch && !loaded && std::ranges::count(shelves, goal) > 0) ||
                      (task == Task::kStow && loaded && std::ranges::count(places, goal) > 0) ||
                      (task == Task::kDeliver && loaded && goal != stage.cells[robot]) || task == Task::kCharge;
    if (goes && bytes.next(16) != 1) continue;
    std::vector<std::pair<Task, std::uint16_t>> options{{Task::kIdle, kNone}};
    if (!chargers.empty()) options.emplace_back(Task::kCharge, bytes.one_of(chargers));
    if (loaded) options.emplace_back(Task::kDeliver, bytes.one_of(stations));
    if (loaded && !places.empty()) options.emplace_back(Task::kStow, bytes.one_of(places));
    if (!loaded && !shelves.empty()) options.emplace_back(Task::kFetch, bytes.one_of(shelves));
    const auto chosen = bytes.next(4) == 3 ? bytes.one_of(options) : options.back();
    stage.tasks[robot] = static_cast<std::uint8_t>(chosen.first);
    stage.goals[robot] = chosen.second;
  }
}

// The scores of a policy that wants anything, and knows what a robot cannot do.
inline std::vector<double> wishes(const Stage& stage, Bytes& bytes) {
  constexpr double kNever = -std::numeric_limits<double>::infinity();
  std::vector<double> scores;
  for (std::size_t robot = 0; robot < stage.cells.size(); ++robot) {
    const bool obeys = stage.busy[robot] == 0;
    const bool turns = obeys && stage.energy[robot] >= stage.rules.turn;
    const bool lifts = obeys && stage.energy[robot] >= stage.rules.toggle;
    for (const bool can : {true, obeys, turns, turns, lifts}) scores.push_back(can ? -bytes.next(9) : kNever);
  }
  return scores;
}

// What went wrong, or nothing. The bytes say the scores too when there is no method: then it is the action rule. The
// same warehouse is there three times, and with more threads the answers have to be those of a single one.
inline std::string rehearse(std::optional<Method> method, std::span<const std::uint8_t> data) {
  Bytes bytes(data);
  Stage stage = draw(bytes);
  Settings settings{.method = method.value_or(Method::kInheritance)};
  const std::int64_t nodes = bytes.next(4) == 0 ? 1 + bytes.next(256) : 20'000;
  settings.cooperative = {.window = 1 + bytes.next(12), .reserve = bytes.next(4), .nodes = nodes};
  settings.inherits = bytes.next(4) > 0;
  settings.prioritized = {.horizon = 1 + bytes.next(80), .nodes = nodes};
  const std::size_t robots = stage.cells.size(), copies = 3;
  const auto open = [&](int threads) {
    return Team({.maps = {stage.floor.plan},
                 .map_of = std::vector<int>(copies, 0),
                 .robots = static_cast<int>(robots),
                 .rules = stage.rules,
                 .settings = settings,
                 .seed = 7,
                 .threads = threads});
  };
  Team alone = open(1), together = open(1 + bytes.next(3));

  const auto thrice = [&]<class T>(const std::vector<T>& row) {
    std::vector<T> rows;
    for (std::size_t copy = 0; copy < copies; ++copy) rows.insert(rows.end(), row.begin(), row.end());
    return rows;
  };
  std::vector<std::uint8_t> actions(copies * robots), others(copies * robots);
  const std::vector<std::uint32_t> episode(copies, 0);
  const int steps = 4 + bytes.next(24);
  for (int step = 0; step < steps; ++step) {
    assign(stage, bytes);
    const std::vector<std::uint32_t> clock(copies, static_cast<std::uint32_t>(step));
    const auto cells = thrice(stage.cells), headings = thrice(stage.headings), loads = thrice(stage.loads),
               busy = thrice(stage.busy), codes = thrice(stage.codes), goals = thrice(stage.goals);
    const auto energy = thrice(stage.energy);
    const auto tasks = thrice(stage.tasks);
    const Batch now{episode, clock, {cells, headings, loads, busy, codes, energy, tasks, goals}};
    if (method) {
      alone.act(now, actions);
      together.act(now, others);
    } else {
      const std::vector<double> liked = wishes(stage, bytes);
      const auto scores = thrice(liked);
      alone.choose(now, scores, actions);
      together.choose(now, scores, others);
    }
    if (actions != others) return "the threads change the answer";
    if (std::string refused = stage.step(std::span(actions).first(robots)); !refused.empty()) return refused;
  }
  return {};
}

// Dijkstra, A* and the tables on the same floor.
inline std::string compare_ways(std::span<const std::uint8_t> data) {
  Bytes bytes(data);
  Stage stage = draw(bytes);
  const FloorPlan& plan = stage.floor.plan;
  Shortest shortest;
  for (const Robot& robot : stage.look().robots()) {
    for (const auto goals : {plan.storage(), plan.stations(), plan.chargers()}) {
      for (const std::uint16_t goal : goals) {
        const auto left = (robot.loaded ? stage.floor.loaded : stage.floor.empty).to(goal);
        const std::uint16_t steps = left[place(robot.cell, robot.heading)];
        std::int64_t blind = 0, guided = 0;
        const auto one = shortest.find(plan, robot, goal, false, blind);
        const auto other = shortest.find(plan, robot, goal, true, guided);
        if (one.has_value() != (steps != kNone) || other.has_value() != (steps != kNone))
          return "they do not agree on whether there is a way";
        if (guided > blind) return "A* has opened more places than Dijkstra";
        if (one && (one->steps != steps || other->steps != steps)) return "a way is not the shortest";
      }
    }
  }
  return {};
}

}  // namespace swarmops::planning::test
