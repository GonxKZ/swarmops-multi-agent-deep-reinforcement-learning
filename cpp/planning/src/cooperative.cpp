#include "swarmops/planning/cooperative.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "swarmops/grid.hpp"

namespace swarmops::planning {

bool Cooperative::decide(const Scene& scene, const Settings& settings, std::span<std::uint8_t> actions,
                         Effort& effort) {
  order_by_task(scene, order_);
  std::int64_t budget = settings.nodes;
  bool done = false;
  for (int reserve = 0; reserve <= settings.reserve && !done && budget > 0; ++reserve) {
    turns_ = order_;
    for (std::size_t attempt = 0; attempt <= turns_.size() && !done && budget > 0; ++attempt) {
      const int without = plan(scene, settings, reserve, actions, budget);
      done = without == kNobody;
      if (done) break;
      ++effort.failed;
      const auto place = std::ranges::find(turns_, without);
      std::rotate(turns_.begin(), place, place + 1);
    }
  }
  effort.opened += settings.nodes - budget;
  return done;
}

// One attempt, in the order of `turns_`. It answers which robot was left without a way.
int Cooperative::plan(const Scene& scene, const Settings& settings, int reserve, std::span<std::uint8_t> actions,
                      std::int64_t& budget) {
  const std::span<const Robot> robots = scene.robots();
  const int window = settings.window;
  const auto kept = [&](const Robot& robot) { return std::min(window, std::max(robot.stays, reserve)); };
  table_.clear(window, scene.cells(), scene.rules().following);
  for (std::size_t robot = 0; robot < robots.size(); ++robot)
    table_.stay(static_cast<int>(robot), robots[robot].cell, 0, kept(robots[robot]));

  for (const int number : turns_) {
    const Robot& robot = robots[static_cast<std::size_t>(number)];
    if (!search_.find(scene, table_, number, {.horizon = window}, budget, way_)) return number;
    table_.leave(robot.cell, 1, kept(robot));
    int cell = robot.cell;
    unsigned heading = robot.heading;
    for (int step = 0; step < window; ++step) {
      const Action action = way_[static_cast<std::size_t>(step)];
      if (action == Action::kForward) cell = scene.ahead(cell, heading);
      heading = turned(heading, action);
      table_.stay(number, cell, step + 1, step + 1);
    }
    actions[static_cast<std::size_t>(number)] = static_cast<std::uint8_t>(robot.lifts ? Action::kToggle : way_.front());
  }
  return kNobody;
}

}  // namespace swarmops::planning
