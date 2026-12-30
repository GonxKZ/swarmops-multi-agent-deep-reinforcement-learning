// Priority inheritance on drawings: who gives way, who is left alone and who waits for a turn.
#include "swarmops/planning/inheritance.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <numeric>
#include <string_view>
#include <utility>
#include <vector>

#include "blocked.hpp"
#include "check.hpp"
#include "stage.hpp"

using namespace swarmops;
using namespace swarmops::planning;
using planning::test::Actor;
using planning::test::at_the_dead_end;
using planning::test::at_the_door;
using planning::test::errands;
using planning::test::in_the_aisle;
using planning::test::Place;
using planning::test::Stage;
using swarmops::test::check;

namespace {

constexpr Heading kNorth = Heading::kNorth, kEast = Heading::kEast, kSouth = Heading::kSouth, kWest = Heading::kWest;
constexpr Action kWait = Action::kWait, kForward = Action::kForward, kLeft = Action::kLeft, kRight = Action::kRight,
                 kToggle = Action::kToggle;

constexpr std::string_view kAisle =
    "X....."
    "######"
    ".....G";

// The planner, when each robot has been after the same thing for as long as `waited` says.
auto after(std::vector<std::uint32_t> waited) {
  return [waited = std::move(waited)](const Scene& scene, std::vector<std::uint8_t>& actions) {
    std::vector<double> scores(actions.size() * kActions);
    score_by_distance(scene, scores);
    Inheritance(scene.cells()).decide(scene, scores, waited, actions);
  };
}

// When all of them have just begun.
std::vector<std::uint8_t> decide(Stage& stage) {
  std::vector<std::uint8_t> actions(stage.cells.size());
  after(std::vector<std::uint32_t>(actions.size()))(stage.look(), actions);
  return actions;
}

bool are(const std::vector<std::uint8_t>& actions, std::initializer_list<Action> wanted) {
  return std::ranges::equal(actions, wanted, {}, [](std::uint8_t a) { return static_cast<Action>(a); });
}

Actor fetching(Place place, Heading heading, Place goal) {
  return {.place = place, .heading = heading, .task = Task::kFetch, .goal = goal};
}

void those_behind_wait_for_a_turn() {
  // Both go west. The one in front looks north.
  Stage stage(6, kAisle, {fetching({0, 2}, kNorth, {0, 0}), fetching({0, 3}, kWest, {0, 0})});
  check(are(decide(stage), {kLeft, kWait}), "nobody advances towards a robot that has to turn first");
  check(stage.step(decide(stage)).empty(), "a turn and a wait are never cancelled");
  check(are(decide(stage), {kForward, kForward}), "and then both advance at once");
  check(stage.step(decide(stage)).empty(), "the second one enters the cell that the first one leaves");

  Stage apart(6, kAisle, {fetching({0, 2}, kWest, {0, 0}), fetching({0, 3}, kWest, {0, 0})}, {.following = false});
  check(are(decide(apart), {kForward, kWait}), "without following, a cell has to be empty before the step");
}

void whoever_is_in_the_way_leaves() {
  Stage idle(6, kAisle, {{.place = {0, 3}, .heading = kWest}, fetching({0, 4}, kWest, {0, 0})});
  check(are(decide(idle), {kForward, kForward}), "a robot with nothing to do is pushed along");

  Stage facing(6, kAisle, {{.place = {0, 3}, .heading = kEast}, fetching({0, 4}, kWest, {0, 0})});
  for (int turn = 0; turn < 2; ++turn) {
    const auto actions = decide(facing);
    const auto first = static_cast<Action>(actions[0]), second = static_cast<Action>(actions[1]);
    check((first == kLeft || first == kRight) && second == kWait, "it turns round while the other one waits");
    check(facing.step(actions).empty(), "nobody crashes");
  }
  check(are(decide(facing), {kForward, kForward}), "and they go on, one behind the other");
}

void whoever_is_pushed_does_not_change_its_mind() {
  // The first one only wants to go on. The second one is in its way, looks anywhere and wants to go behind the first.
  for (const Heading heading : {kNorth, kEast, kSouth, kWest}) {
    Stage yard(5,
               "....."
               "X...."
               "....G",
               {fetching({1, 1}, kEast, {1, 0}), fetching({1, 2}, heading, {1, 0})});
    int steps = 0;
    for (; yard.place(1) == Place(1, 2) && steps < 9; ++steps) {
      const Scene& scene = yard.look();
      std::vector<double> scores(2 * kActions);
      score_by_distance(scene, scores);
      for (std::size_t action = 0; action < kActions; ++action) scores[action] = action == 1 ? 0.0 : -9.0;
      std::vector<std::uint8_t> actions(2);
      const std::vector<std::uint32_t> waited{1, 0};
      Inheritance(scene.cells()).decide(scene, scores, waited, actions);
      check(yard.step(actions).empty(), "nobody crashes");
    }
    check(steps <= 3, "two turns and an advance are enough to get out of the way");
  }
}

void nobody_moves_who_cannot() {
  const Actor pusher = fetching({0, 4}, kWest, {0, 0});
  Stage busy(6, kAisle, {{.place = {0, 3}, .heading = kWest, .busy = 1}, pusher});
  check(are(decide(busy), {kWait, kWait}), "a busy robot stays where it is, and nobody runs into it");

  Stage flat(6, kAisle, {{.place = {0, 3}, .heading = kWest, .energy = 1}, pusher}, {.move = 2, .turn = 1});
  flat.energy[1] = 50;
  check(are(decide(flat), {kWait, kWait}), "nor does one without energy to advance");

  Stage lifting(6, "XX...G", {fetching({0, 1}, kWest, {0, 1}), fetching({0, 2}, kWest, {0, 0})});
  check(are(decide(lifting), {kToggle, kWait}), "whoever lifts a shelf is not disturbed");
}

void a_ring_turns() {
  // Each one wants the cell of the next, and nobody has another way.
  Stage ring(4,
             "...."
             ".##."
             "X..G",
             {{.place = {0, 0}, .heading = kEast},
              {.place = {0, 1}, .heading = kEast},
              {.place = {0, 2}, .heading = kEast},
              {.place = {0, 3}, .heading = kSouth},
              {.place = {1, 3}, .heading = kSouth},
              {.place = {2, 3}, .heading = kWest},
              {.place = {2, 2}, .heading = kWest},
              {.place = {2, 1}, .heading = kWest},
              {.place = {2, 0}, .heading = kNorth},
              {.place = {1, 0}, .heading = kNorth}});
  const Scene& scene = ring.look();
  const std::size_t robots = scene.robots().size();
  std::vector<double> scores(robots * kActions, -5.0);
  for (std::size_t robot = 0; robot < robots; ++robot) scores[robot * kActions + 1] = -1.0;
  std::vector<std::uint8_t> actions(robots);
  const std::vector<std::uint32_t> waited(robots);
  Inheritance(scene.cells()).decide(scene, scores, waited, actions);
  check(std::ranges::all_of(actions, [](std::uint8_t a) { return static_cast<Action>(a) == kForward; }),
        "a whole circle advances");
  check(ring.step(actions).empty(), "and the rules let it");
}

// With the scores of somebody else, a robot turns its back on a place by choosing twice the turn that it likes.
void a_turn_towards_a_wall_is_a_way_of_staying() {
  Stage stage(6, kAisle, {{.place = {0, 3}, .heading = kEast}});
  const Scene& scene = stage.look();
  std::vector<double> scores{-4.0, -2.0, -1.0, -3.0, -5.0};
  std::vector<std::uint8_t> actions(1);
  const std::vector<std::uint32_t> waited(1);
  Inheritance planner(scene.cells());
  planner.decide(scene, scores, waited, actions);
  check(are(actions, {kLeft}), "the best score is that of a turn towards a wall, and it turns");
  scores = {-1.0, -2.0, -4.0, -3.0, -5.0};
  planner.decide(scene, scores, waited, actions);
  check(are(actions, {kWait}), "it waits when waiting is what it likes best");
}

// Whoever has waited for longer. In the first position there is only one way out, and it is for the robot that needs
// it.
void it_gets_out_of_where_it_used_to_stop() {
  for (const Stage& stage : {at_the_door(), in_the_aisle()}) {
    std::vector<std::uint32_t> waited(stage.cells.size());
    std::iota(waited.begin(), waited.end(), 0U);
    do {
      check(errands(stage, after(waited)) > 0, "they all finish");
    } while (std::next_permutation(waited.begin(), waited.end()));
  }
}

// If the one that goes in is the first to choose, it shuts the other one in, and nothing ever changes the order.
void it_promises_nothing() {
  check(errands(at_the_dead_end(), after({1, 0})) == 0, "they stay there for ever");
  check(errands(at_the_dead_end(), after({0, 1})) > 0, "with the other order, one comes out and the other one goes in");
}

}  // namespace

int main() {
  those_behind_wait_for_a_turn();
  whoever_is_in_the_way_leaves();
  whoever_is_pushed_does_not_change_its_mind();
  nobody_moves_who_cannot();
  a_ring_turns();
  a_turn_towards_a_wall_is_a_way_of_staying();
  it_gets_out_of_where_it_used_to_stop();
  it_promises_nothing();
  return swarmops::test::result();
}
