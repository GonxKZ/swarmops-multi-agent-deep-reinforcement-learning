#include "swarmops/planning/shortest.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>

#include "swarmops/grid.hpp"

namespace swarmops::planning {

namespace {

// Steps to the goal if nothing were in the way: the cells between them and the turns that nobody can avoid. It is a
// distance too, on an empty floor, so along a way it never drops by more than one per step, and A* never has to open a
// place twice.
int at_least(const Layout& box, int cell, unsigned heading, int goal) {
  const int down = box.row(goal) - box.row(cell), right = box.column(goal) - box.column(cell);
  if (down == 0 && right == 0) return 0;
  const auto towards = [&](unsigned way) {
    switch (static_cast<Heading>(way % kHeadings)) {
      case Heading::kNorth:
        return down < 0;
      case Heading::kEast:
        return right > 0;
      case Heading::kSouth:
        return down > 0;
      default:
        return right < 0;
    }
  };
  int turns = down != 0 && right != 0 ? 1 : 0;  // there are two ways to go, one after the other
  if (!towards(heading)) turns = towards(heading + 1) || towards(heading + 3) ? 1 + turns : 2;
  return std::abs(down) + std::abs(right) + turns;
}

}  // namespace

std::optional<Shortest::Found> Shortest::find(const FloorPlan& plan, const Robot& robot, int goal, bool guided,
                                              std::int64_t& opened) {
  const Layout& box = plan.layout();
  const auto flags = plan.flags();
  nodes_.resize(flags.size() * kHeadings);
  if (++searches_ == 0) {
    for (Node& node : nodes_) node.search = 0;
    searches_ = 1;
  }
  frontier_.clear();
  const auto reach = [&](int cell, unsigned heading, int steps, Action first) {
    Node& node = nodes_[place(cell, heading)];
    if (node.search == searches_ && node.steps <= steps) return;
    node = {searches_, steps, first, false};
    const int left = guided ? at_least(box, cell, heading, goal) : 0;
    frontier_.push(steps + left, static_cast<int>(place(cell, heading)));
  };

  reach(robot.cell, robot.heading, 0, Action::kWait);
  while (!frontier_.empty()) {
    const int id = frontier_.pop();
    Node& node = nodes_[static_cast<std::size_t>(id)];
    if (node.opened) continue;
    node.opened = true;
    ++opened;
    const int cell = id / static_cast<int>(kHeadings);
    const auto heading = static_cast<unsigned>(id) % kHeadings;
    if (cell == goal) return Found{node.steps, node.first};
    for (const Action action : {Action::kRight, Action::kLeft, Action::kForward}) {
      const int to = action == Action::kForward ? cell + box.step(static_cast<Heading>(heading)) : cell;
      const std::uint8_t flag = flags[static_cast<std::size_t>(to)];
      const bool shelves = robot.loaded && flag == cell::kStorage && to != goal;
      if (to != cell && (flag == cell::kWall || shelves)) continue;
      reach(to, turned(heading, action), node.steps + 1, node.steps == 0 ? action : node.first);
    }
  }
  return std::nullopt;
}

}  // namespace swarmops::planning
