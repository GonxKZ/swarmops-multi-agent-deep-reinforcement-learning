// Warehouses written as drawings with robots on them, and a referee that knows the rules and nothing about planning.
#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "drawing.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/planning/scene.hpp"

namespace swarmops::planning::test {

using Place = std::pair<int, int>;  // row and column

struct Actor {
  Place place;
  Heading heading = Heading::kNorth;
  Task task = Task::kIdle;
  Place goal{0, 0};  // of whoever has a task
  bool loaded = false;
  int busy = 0;
  std::int32_t energy = 0;
};

class Stage {
 public:
  Stage(int width, std::string_view marks, const std::vector<Actor>& actors, const Rules& game = {})
      : floor(swarmops::test::plan(width, marks)), rules(game), scene_(floor.plan.layout().cells()) {
    for (const std::uint8_t flag : floor.plan.flags())
      codes.push_back(flag == cell::kStorage ? std::uint16_t{cell::kStorage | cell::kShelf} : std::uint16_t{flag});
    for (const Actor& actor : actors) {
      cells.push_back(cell(actor.place));
      headings.push_back(static_cast<std::uint16_t>(actor.heading));
      loads.push_back(actor.loaded ? static_cast<std::uint16_t>(loads.size()) : kNone);
      busy.push_back(static_cast<std::uint16_t>(actor.busy));
      energy.push_back(actor.energy);
      tasks.push_back(static_cast<std::uint8_t>(actor.task));
      goals.push_back(actor.task == Task::kIdle ? kNone : cell(actor.goal));
      marks_.push_back(static_cast<std::uint8_t>(marks_.size() + 1));
      if (actor.loaded) codes[cells.back()] &= static_cast<std::uint16_t>(~cell::kShelf);  // it may still be there
      if (actor.task == Task::kStow) codes[goals.back()] &= static_cast<std::uint16_t>(~cell::kShelf);  // there is room
    }
    for (std::size_t robot = 0; robot < cells.size(); ++robot) stamp(robot, true);
  }

  const Scene& look() {
    scene_.look(floor, rules, arrays(), marks_);
    return scene_;
  }
  Arrays arrays() const { return {cells, headings, loads, busy, codes, energy, tasks, goals}; }

  std::uint16_t cell(Place place) const {
    return static_cast<std::uint16_t>(floor.plan.layout().cell(place.first, place.second));
  }
  Place place(std::size_t robot) const {
    return {floor.plan.layout().row(cells[robot]), floor.plan.layout().column(cells[robot])};
  }

  // Everybody does what it is told. The answer says what the rules would have refused, and is empty if nothing: then,
  // and only then, the robots have moved.
  std::string step(std::span<const std::uint8_t> actions) {
    const std::size_t robots = cells.size();
    std::vector<int> next(robots);
    for (std::size_t robot = 0; robot < robots; ++robot) {
      const auto action = static_cast<Action>(actions[robot]);
      if (action != Action::kWait && busy[robot] > 0) return "a busy robot has to wait";
      if (cost(robot, action) > energy[robot]) return "a robot does not have energy for that";
      next[robot] = cells[robot];
      if (action != Action::kForward) continue;
      next[robot] += floor.plan.layout().step(static_cast<Heading>(headings[robot]));
      const unsigned code = codes[static_cast<std::size_t>(next[robot])];
      if ((code & cell::kWall) != 0) return "a robot runs into a wall";
      if (loads[robot] != kNone && (code & kShelves) == cell::kShelf) return "a loaded robot runs into a shelf";
    }
    for (std::size_t robot = 0; robot < robots; ++robot) {
      for (std::size_t other = 0; other < robots; ++other) {
        if (other == robot || next[robot] == cells[robot]) continue;
        if (next[robot] == next[other]) return "two robots in the same cell";
        if (next[robot] == cells[other] && next[other] == cells[robot]) return "two robots swap their cells";
        if (next[robot] == cells[other] && !rules.following) return "a robot follows another one too closely";
      }
    }
    for (std::size_t robot = 0; robot < robots; ++robot) stamp(robot, false);
    for (std::size_t robot = 0; robot < robots; ++robot) {
      const auto action = static_cast<Action>(actions[robot]);
      energy[robot] -= cost(robot, action);
      if (busy[robot] > 0) --busy[robot];
      cells[robot] = static_cast<std::uint16_t>(next[robot]);
      headings[robot] = static_cast<std::uint16_t>(turned(headings[robot], action));
      if (action == Action::kToggle) toggle(robot);
    }
    for (std::size_t robot = 0; robot < robots; ++robot) stamp(robot, true);
    return {};
  }

  Floor floor;
  Rules rules;
  std::vector<std::uint16_t> cells, headings, loads, busy, codes, goals;
  std::vector<std::int32_t> energy;
  std::vector<std::uint8_t> tasks;

 private:
  static constexpr unsigned kShelves = cell::kShelf | cell::kLoaded;  // with only the first bit, one on the floor

  std::int32_t cost(std::size_t robot, Action action) const {
    if (action == Action::kWait) return 0;
    if (action == Action::kForward) return loads[robot] == kNone ? rules.move : rules.move_loaded;
    return action == Action::kToggle ? rules.toggle : rules.turn;
  }

  // Nobody else can be there. A shelf that is lifted or put down where it cannot stays as it was.
  void toggle(std::size_t robot) {
    std::uint16_t& code = codes[cells[robot]];
    const bool rests = (code & kShelves) == cell::kShelf;
    if (loads[robot] == kNone && rests) {
      loads[robot] = static_cast<std::uint16_t>(robot);
      code &= static_cast<std::uint16_t>(~cell::kShelf);
    } else if (loads[robot] != kNone && !rests && (code & cell::kStorage) != 0) {
      loads[robot] = kNone;
      code |= cell::kShelf;
    } else {
      return;
    }
    busy[robot] = static_cast<std::uint16_t>(rules.lift_steps - 1);
  }

  // Writes a robot, and the shelf that it carries, on the code of its cell, or takes them away from there.
  void stamp(std::size_t robot, bool there) {
    std::uint16_t& code = codes[cells[robot]];
    const unsigned mine = cell::kRobot | (loads[robot] == kNone ? 0U : kShelves);
    code = static_cast<std::uint16_t>(there ? code | mine : code & ~mine);
  }

  std::vector<std::uint8_t> marks_;
  Scene scene_;
};

}  // namespace swarmops::planning::test
