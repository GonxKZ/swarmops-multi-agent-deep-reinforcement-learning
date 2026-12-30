#include "swarmops/planning/prioritized.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "swarmops/grid.hpp"

namespace swarmops::planning {

namespace {

bool toggles(Task task) noexcept { return task == Task::kFetch || task == Task::kStow; }

// Steps that a robot stays at its goal before it gets another one.
int rest(const Robot& robot, const Rules& rules) noexcept {
  if (robot.lifts) return 0;  // `stays` counts them
  if (toggles(robot.task)) return rules.lift_steps;
  return robot.task == Task::kDeliver ? rules.service_steps : kForever;  // the station serves it as soon as it arrives
}

}  // namespace

void Prioritized::decide(const Scene& scene, const Settings& settings, std::uint32_t step, Itinerary& plans,
                         std::span<std::uint8_t> actions, Effort& effort) {
  const std::span<const Robot> robots = scene.robots();
  std::size_t done = step - plans.made;  // actions of the plans
  const auto as_planned = [&](const Robot& robot, const Itinerary::Leg& leg) {
    const bool same = robot.task == leg.start.task && robot.goal == leg.start.goal;
    if (!same || (leg.ends && done >= leg.way.size())) return false;
    int cell = leg.start.cell;
    unsigned heading = leg.start.heading;
    for (std::size_t k = 0; k < std::min(done, leg.way.size()); ++k) {
      if (leg.way[k] == Action::kForward) cell = scene.ahead(cell, heading);
      heading = turned(heading, leg.way[k]);
    }
    return robot.cell == cell && robot.heading == heading;
  };
  if (plans.legs.size() != robots.size() || step < plans.made || !std::ranges::equal(robots, plans.legs, as_planned)) {
    plan(scene, settings, plans, effort);
    plans.made = step;
    done = 0;
  }
  for (std::size_t robot = 0; robot < robots.size(); ++robot) {
    const Robot& me = robots[robot];
    const std::vector<Action>& way = plans.legs[robot].way;
    Action action = done < way.size() ? way[done] : Action::kWait;
    const bool able = action == Action::kForward ? me.stays == 0 : me.turns;  // it may have run out of energy
    if (!able) action = Action::kWait;
    if (me.lifts) action = Action::kToggle;
    actions[robot] = static_cast<std::uint8_t>(action);
  }
  hold_back(scene, actions);
}

void Prioritized::plan(const Scene& scene, const Settings& settings, Itinerary& plans, Effort& effort) {
  const std::span<const Robot> robots = scene.robots();
  const int horizon = settings.horizon;
  order_by_task(scene, order_);
  table_.clear(horizon, scene.cells(), scene.rules().following);
  for (std::size_t robot = 0; robot < robots.size(); ++robot)
    table_.stay(static_cast<int>(robot), robots[robot].cell, 0, std::min(robots[robot].stays, horizon));

  std::int64_t budget = settings.nodes;
  plans.legs.resize(robots.size());
  for (const int number : order_) {
    const Robot& robot = robots[static_cast<std::size_t>(number)];
    Itinerary::Leg& leg = plans.legs[static_cast<std::size_t>(number)];
    const int rests = rest(robot, scene.rules());
    leg.start = robot;
    leg.ends = false;
    leg.way.clear();
    if (!search_.find(scene, table_, number, {.horizon = horizon, .arrives = true, .rests = rests}, budget, leg.way)) {
      ++effort.failed;
      table_.stay(number, robot.cell, 1, horizon);
      continue;
    }
    table_.leave(robot.cell, 1, std::min(robot.stays, horizon));
    int cell = robot.cell, step = 0;
    unsigned heading = robot.heading;
    for (const Action action : leg.way) {
      if (action == Action::kForward) cell = scene.ahead(cell, heading);
      heading = turned(heading, action);
      ++step;
      table_.stay(number, cell, step, step);
    }
    table_.stay(number, cell, step, std::min(horizon, step + std::min(rests, horizon)));
    leg.ends = rests != kForever;
    if (leg.ends) leg.way.resize(static_cast<std::size_t>(step + rests), Action::kWait);
  }
  effort.opened += settings.nodes - budget;
}

}  // namespace swarmops::planning
