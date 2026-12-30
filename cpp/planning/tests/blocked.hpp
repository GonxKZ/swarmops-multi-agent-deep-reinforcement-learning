// Positions where a planner that only looks one step ahead may stop for ever. The first two happened to a prototype of
// priority inheritance on the maps of RWARE. In both, all the robots carry a shelf, so they cannot go under the others.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

#include "stage.hpp"

namespace swarmops::planning::test {

inline constexpr std::string_view kTiny =
    ".........."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".........."
    "....GG....";
inline constexpr std::string_view kSmall =
    ".........."
    ".XX.XX.XX."
    ".XX.XX.XX."
    ".XX.XX.XX."
    ".XX.XX.XX."
    ".XX.XX.XX."
    ".XX.XX.XX."
    ".XX.XX.XX."
    ".XX.XX.XX."
    ".........."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".XX....XX."
    ".........."
    "....GG....";

inline Actor bringing(Task task, Place place, Heading heading, Place goal) {
  return {.place = place, .heading = heading, .task = task, .goal = goal, .loaded = true};
}

// One is among the shelves with the one that a station waits for. The other one stands at the only way out, and waits
// to leave its own there.
inline Stage at_the_door() {
  return {10,
          kTiny,
          {bringing(Task::kStow, {4, 6}, Heading::kSouth, {4, 7}),
           bringing(Task::kDeliver, {4, 7}, Heading::kEast, {10, 5})}};
}

// In an aisle one cell wide, two go down to a station and two go up to the places at both sides of its third row.
inline Stage in_the_aisle() {
  return {
      10,
      kSmall,
      {bringing(Task::kDeliver, {3, 7}, Heading::kWest, {19, 5}),
       bringing(Task::kDeliver, {4, 6}, Heading::kWest, {19, 5}), bringing(Task::kStow, {5, 6}, Heading::kWest, {3, 7}),
       bringing(Task::kStow, {6, 6}, Heading::kWest, {3, 5})}};
}

// One goes to the charger at the end of an aisle, and meets the one that comes out of there.
inline Stage at_the_dead_end() {
  return {5,
          "C...."
          "####."
          "....."
          "X..G.",
          {{.place = {0, 2}, .heading = Heading::kWest, .task = Task::kCharge, .goal = {0, 0}},
           {.place = {0, 1}, .heading = Heading::kEast, .task = Task::kFetch, .goal = {3, 0}}}};
}

// Whether the robot has done what it had to do.
inline bool finished(const Stage& stage, std::size_t robot) {
  switch (static_cast<Task>(stage.tasks[robot])) {
    case Task::kFetch:
      return stage.loads[robot] != kNone;
    case Task::kStow:
      return stage.loads[robot] == kNone;
    case Task::kIdle:
      return true;
    default:
      return stage.cells[robot] == stage.goals[robot];
  }
}

// Steps until everybody has finished, with what `decide` answers in each one; 0 if that does not happen in 300 or if
// the rules have to stop somebody. Whoever has finished gets nothing else to do.
template <class Decide>
int errands(Stage stage, Decide decide) {
  std::vector<std::uint8_t> actions(stage.cells.size());
  for (int step = 1; step <= 300; ++step) {
    decide(stage.look(), actions);
    if (!stage.step(actions).empty()) return 0;
    std::size_t done = 0;
    for (std::size_t robot = 0; robot < stage.cells.size(); ++robot) {
      if (!finished(stage, robot)) continue;
      stage.tasks[robot] = static_cast<std::uint8_t>(Task::kIdle);
      stage.goals[robot] = kNone;
      ++done;
    }
    if (done == stage.cells.size()) return step;
  }
  return 0;
}

}  // namespace swarmops::planning::test
