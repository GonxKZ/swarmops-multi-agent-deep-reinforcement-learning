// Plans that last, and the encounters that this method does not solve.
#include "swarmops/planning/prioritized.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

#include "check.hpp"
#include "stage.hpp"

using namespace swarmops;
using namespace swarmops::planning;
using planning::test::Place;
using planning::test::Stage;
using swarmops::test::check;

namespace {

constexpr Heading kNorth = Heading::kNorth, kEast = Heading::kEast, kWest = Heading::kWest;
constexpr int kWidth = 8;
constexpr std::string_view kLoop =
    "C......C"
    ".######."
    "C......C"
    "#X####G#";

class Player {
 public:
  explicit Player(Stage& stage) : stage_(stage) {}

  // One step. The referee must not have to stop anybody.
  Effort step(const Prioritized::Settings& settings = {}) {
    Effort effort;
    actions.resize(stage_.cells.size());
    planner_.decide(stage_.look(), settings, clock_++, plans_, actions, effort);
    check(stage_.step(actions).empty(), "nobody crashes");
    return effort;
  }

  std::vector<std::uint8_t> actions;

 private:
  Stage& stage_;
  Prioritized planner_;
  Itinerary plans_;
  std::uint32_t clock_ = 0;
};

void a_plan_lasts_until_something_changes() {
  // The second one is nearer, plans first and will stay at the corner. The first one goes the other way round.
  Stage stage(kWidth, kLoop,
              {{.place = {2, 3}, .heading = kNorth, .task = Task::kCharge, .goal = {0, 7}},
               {.place = {2, 4}, .heading = kNorth, .task = Task::kCharge, .goal = {2, 7}}});
  Player player(stage);
  check(player.step().opened > 0, "the first step makes the plans");
  std::int64_t more = 0;
  int steps = 1;
  for (; steps < 60 && stage.cells != stage.goals; ++steps) more += player.step().opened;
  check(steps == 15, "three cells, two, seven and three turns");
  check(more == 0, "and nobody has had to think again");
  check(player.step().opened == 0, "whoever has arrived stays there");

  stage.goals[0] = stage.cell({2, 0});
  check(player.step().opened > 0, "a new goal needs new plans");
  stage.cells[0] = stage.cell({2, 5});
  stage.codes[stage.cell({2, 5})] |= cell::kRobot;
  check(player.step().opened > 0, "and so does a robot that is not where it should be");
}

void a_fixed_order_is_not_enough() {
  // Each one needs two turns to get out of the way, and whoever plans first does not leave it the time.
  Stage stage(kWidth, kLoop,
              {{.place = {2, 3}, .heading = kEast, .task = Task::kCharge, .goal = {2, 7}},
               {.place = {2, 4}, .heading = kWest, .task = Task::kCharge, .goal = {2, 0}}});
  Player player(stage);
  std::int64_t failed = 0;
  for (int step = 0; step < 40; ++step) failed += player.step().failed;
  check(stage.place(0) == Place(2, 3) && stage.place(1) == Place(2, 4), "they stay face to face for ever");
  check(failed == 40, "and in every step one of them is left without a plan");
}

void without_nodes_nobody_moves() {
  Stage stage(kWidth, kLoop, {{.place = {2, 3}, .heading = kEast, .task = Task::kCharge, .goal = {2, 7}}});
  Player player(stage);
  const Effort effort = player.step({.nodes = 1});
  check(effort.failed == 1 && effort.opened == 1, "it stops where it is told");
  check(stage.place(0) == Place(2, 3), "and the robot waits");
}

}  // namespace

int main() {
  a_plan_lasts_until_something_changes();
  a_fixed_order_is_not_enough();
  without_nodes_nobody_moves();
  return swarmops::test::result();
}
