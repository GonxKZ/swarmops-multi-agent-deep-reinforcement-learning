// Two robots that stand in each other's way in an aisle one cell wide (science report, section 4.3), and what happens
// when there is no plan.
#include "swarmops/planning/cooperative.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "blocked.hpp"
#include "check.hpp"
#include "stage.hpp"

using namespace swarmops;
using namespace swarmops::planning;
using planning::test::at_the_dead_end;
using planning::test::at_the_door;
using planning::test::errands;
using planning::test::in_the_aisle;
using planning::test::Place;
using planning::test::Stage;
using swarmops::test::check;

namespace {

constexpr Heading kNorth = Heading::kNorth, kEast = Heading::kEast, kSouth = Heading::kSouth, kWest = Heading::kWest;

// An aisle one cell wide with a way round, and chargers to go to.
constexpr int kWidth = 8;
constexpr std::string_view kLoop =
    "C......C"
    ".######."
    "C......C"
    "#X####G#";

constexpr Heading kAll[] = {kNorth, kEast, kSouth, kWest};
constexpr Place kLeftEnd{2, 0}, kRightEnd{2, 7}, kBeyond{0, 7};  // the last one is up from the right end

struct Course {
  int steps = 0;  // until both have arrived, or until there is no plan
  bool planned = true;
  std::string refused;

  bool good() const { return planned && refused.empty() && steps < 60; }
};

// Two robots side by side in the middle of the aisle.
Stage pair(Heading left, Place goal, Heading right, Place other, bool following) {
  return {kWidth,
          kLoop,
          {{.place = {2, 3}, .heading = left, .task = Task::kCharge, .goal = goal},
           {.place = {2, 4}, .heading = right, .task = Task::kCharge, .goal = other}},
          {.following = following}};
}

Course play(Stage stage, int reserve) {
  Cooperative planner;
  Course course;
  std::vector<std::uint8_t> actions(stage.cells.size());
  while (course.good() && stage.cells != stage.goals) {
    Effort effort;
    course.planned = planner.decide(stage.look(), {.reserve = reserve}, actions, effort);
    if (course.planned) course.refused = stage.step(actions);
    ++course.steps;
  }
  return course;
}

void robots_that_have_to_turn_let_each_other_pass() {
  for (const bool following : {true, false}) {
    int facing = 0, in_line = 0;
    for (const Heading left : kAll) {
      for (const Heading right : kAll) {
        // Each one wants to go through the cell of the other.
        check(play(pair(left, kRightEnd, right, kLeftEnd, following), 3).good(), "face to face, both arrive");
        check(play(pair(left, kRightEnd, right, kBeyond, following), 3).good(), "one behind the other, both arrive");
        // Without the correction there is no plan. Then everybody waits, and the next step is this one again.
        facing += play(pair(left, kRightEnd, right, kLeftEnd, following), 0).planned ? 0 : 1;
        in_line += play(pair(left, kRightEnd, right, kBeyond, following), 0).planned ? 0 : 1;
      }
    }
    check(facing > 0, "without the correction, those that meet face to face stop for ever");
    check(in_line == 0, "those that go the same way only need another order");
  }
}

// With a window that does not reach the corners, where whoever leaves first has to turn once more.
void it_takes_as_many_steps_as_turns() {
  const auto meet = [](Heading left, Heading right, int reserve) {
    Stage stage = pair(left, kRightEnd, right, kLeftEnd, true);
    std::vector<std::uint8_t> actions(2);
    Effort effort;
    return Cooperative().decide(stage.look(), {.window = 4, .reserve = reserve}, actions, effort);
  };
  check(!meet(kNorth, kWest, 0), "one looks at a shelf and the other one along the aisle");
  check(meet(kNorth, kWest, 1), "a step is enough for a turn");
  check(!meet(kEast, kWest, 1), "each one looks at the other: it is not enough to turn round");
  check(meet(kEast, kWest, 2), "two steps are");
}

void it_gets_out_of_where_others_stop() {
  const auto plan = [planner = Cooperative()](const Scene& scene, std::vector<std::uint8_t>& actions) mutable {
    Effort effort;
    check(planner.decide(scene, {}, actions, effort), "there is a plan for everybody");
  };
  check(errands(at_the_door(), plan) > 0, "one lets the other one out");
  check(errands(in_the_aisle(), plan) > 0, "two go up and two go down");
  check(errands(at_the_dead_end(), plan) > 0, "one goes back so that the other one can come out");
}

void without_a_plan_it_says_so() {
  Stage stage = pair(kEast, kRightEnd, kWest, kLeftEnd, true);
  Cooperative planner;
  std::vector<std::uint8_t> actions(2);
  Effort whole, cut;
  check(!planner.decide(stage.look(), {.reserve = 0}, actions, whole), "no order works");
  check(whole.failed == 3 && whole.opened > 0, "it tries one order more than robots");
  check(!planner.decide(stage.look(), {.nodes = 5}, actions, cut), "without nodes there is no plan either");
  check(cut.failed == 1 && cut.opened == 5, "and it opens no more than it is allowed");
}

}  // namespace

int main() {
  robots_that_have_to_turn_let_each_other_pass();
  it_takes_as_many_steps_as_turns();
  it_gets_out_of_where_others_stop();
  without_a_plan_it_says_so();
  return swarmops::test::result();
}
