#include "swarmops/planning/scene.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace swarmops::planning {

void Scene::look(const Floor& floor, const Rules& rules, const Arrays& now, std::span<const std::uint8_t> marks) {
  for (const Robot& robot : robots_) standing_[static_cast<std::size_t>(robot.cell)] = kNobody;
  robots_.clear();
  floor_ = &floor;
  rules_ = &rules;
  codes_ = now.codes;
  for (std::size_t i = 0; i < now.cells.size(); ++i) {
    Robot robot{.cell = now.cells[i], .heading = now.headings[i], .loaded = now.loads[i] != kNone, .mark = marks[i]};
    if (!now.goals.empty() && now.goals[i] != kNone) {
      const auto left = (robot.loaded ? floor.loaded : floor.empty).to(now.goals[i]);
      if (left[place(robot.cell, robot.heading)] != kNone) {
        robot.task = static_cast<Task>(now.tasks[i]);
        robot.goal = now.goals[i];
        robot.left = left;
      }
    }

    const std::int32_t energy = now.energy[i];
    const bool lifting = robot.task == Task::kFetch || robot.task == Task::kStow;
    robot.lifts = now.busy[i] == 0 && lifting && robot.cell == robot.goal && energy >= rules.toggle;
    robot.turns = now.busy[i] == 0 && energy >= rules.turn;
    if (now.busy[i] > 0) {
      robot.stays = now.busy[i];
    } else if (robot.lifts) {
      robot.stays = rules.lift_steps;
    } else if (energy < (robot.loaded ? rules.move_loaded : rules.move)) {
      robot.stays = flag(robot.cell) == cell::kCharger ? 1 : kForever;  // a charger may give it enough by the next step
    }
    standing_[static_cast<std::size_t>(robot.cell)] = static_cast<int>(i);
    robots_.push_back(robot);
  }
}

void hold_back(const Scene& scene, std::span<std::uint8_t> actions) {
  constexpr auto kForward = static_cast<std::uint8_t>(Action::kForward);
  const std::span<const Robot> robots = scene.robots();
  for (bool again = true; again;) {  // whoever waits may stop those behind
    again = false;
    for (std::size_t robot = 0; robot < robots.size(); ++robot) {
      if (actions[robot] != kForward) continue;
      const int there = scene.standing(scene.ahead(robots[robot].cell, robots[robot].heading));
      if (there == kNobody || (scene.rules().following && actions[static_cast<std::size_t>(there)] == kForward))
        continue;
      actions[robot] = static_cast<std::uint8_t>(Action::kWait);
      again = true;
    }
  }
}

}  // namespace swarmops::planning
