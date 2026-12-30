// One robot among reservations, on drawings whose answer can be counted by hand.
#include "swarmops/planning/search.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

#include "check.hpp"
#include "stage.hpp"

using namespace swarmops;
using namespace swarmops::planning;
using planning::test::Actor;
using planning::test::Place;
using planning::test::Stage;
using swarmops::test::check;

namespace {

constexpr Action kWait = Action::kWait, kForward = Action::kForward, kLeft = Action::kLeft, kRight = Action::kRight;
constexpr std::int64_t kNodes = 10'000;
constexpr int kLong = 40;

constexpr std::string_view kAisle =
    "X....."
    "######"
    ".....G";

using Way = std::vector<Action>;

struct Looked {
  bool found = false;
  Way way;
  std::int64_t opened = 0;
};

Looked look(Stage& stage, const Reservations& table, const End& end, std::int64_t nodes = kNodes, int robot = 0) {
  Looked looked;
  std::int64_t budget = nodes;
  looked.found = Search().find(stage.look(), table, robot, end, budget, looked.way);
  looked.opened = nodes - budget;
  return looked;
}

Reservations clear(const Stage& stage, int steps = kLong) {
  Reservations table;
  table.clear(steps, stage.floor.plan.layout().cells(), stage.rules.following);
  return table;
}

Actor fetching(Place place, Heading heading, Place goal) {
  return {.place = place, .heading = heading, .task = Task::kFetch, .goal = goal};
}

void a_table_knows_the_rules() {
  Reservations table;
  table.clear(4, 10, true);
  table.stay(0, 3, 0, 1);  // robot 0 is in 3, and goes to 4 at the second step
  table.stay(0, 4, 2, 4);
  check(!table.allows(1, 0, 2, 3), "nobody enters a cell with somebody in it");
  check(table.allows(1, 1, 2, 3), "but for one that is being left");
  check(!table.allows(1, 1, 4, 3), "from the cell where the other one goes, it would be a swap");
  check(table.allows(0, 1, 3, 4) && table.allows(0, 0, 3, 3), "a robot does not stand in its own way");
  check(!table.allows(1, 1, 4, 4), "nobody stays where another one comes");
  table.leave(4, 2, 4);
  check(table.open(1, 4, 0, 4), "what is left is free");

  table.clear(4, 10, false);
  table.stay(0, 3, 0, 1);
  table.stay(0, 4, 2, 4);
  check(!table.allows(1, 1, 2, 3), "without following, not even one that is being left");
  check(table.allows(1, 2, 2, 3), "one step later it is empty");
}

void alone_it_takes_the_shortest_way() {
  Stage stage(6, kAisle, {fetching({0, 3}, Heading::kNorth, {0, 0})});
  const Looked arrives = look(stage, clear(stage), {.horizon = kLong, .arrives = true});
  check(arrives.found && arrives.way == Way{kLeft, kForward, kForward, kForward}, "a turn and three cells");
  const Looked window = look(stage, clear(stage), {.horizon = 6});
  check(window.found && window.way == Way{kLeft, kForward, kForward, kForward, kWait, kWait},
        "in a window, it stays at the goal for the steps that are left");
  const Looked half = look(stage, clear(stage), {.horizon = 2});
  check(half.found && half.way == Way{kLeft, kForward}, "a short window ends on the way");

  stage.busy[0] = 2;
  const Looked busy = look(stage, clear(stage), {.horizon = kLong, .arrives = true});
  check(busy.found && busy.way == Way{kWait, kWait, kLeft, kForward, kForward, kForward}, "a busy robot starts later");

  Stage there(6, kAisle, {{.place = {2, 5}, .task = Task::kDeliver, .goal = {2, 5}, .loaded = true}});
  const Looked none = look(there, clear(there), {.horizon = kLong, .arrives = true});
  check(none.found && none.way.empty(), "whoever is there has nothing to do");
}

void it_waits_for_others_to_pass() {
  Stage stage(6, kAisle, {fetching({0, 3}, Heading::kWest, {0, 0})});
  Reservations table = clear(stage);
  table.stay(1, stage.cell({0, 2}), 0, 4);
  const Looked waits = look(stage, table, {.horizon = kLong, .arrives = true});
  check(waits.found && waits.way.size() == 7, "it enters the cell in the step in which the other one leaves");
  check(stage.look().robots()[0].cell == stage.cell({0, 3}), "a search moves nobody");

  Reservations closed = clear(stage);
  closed.stay(1, stage.cell({0, 2}), 0, kLong);
  check(!look(stage, closed, {.horizon = kLong, .arrives = true}).found, "it does not cross a robot that never leaves");
  const Looked window = look(stage, closed, {.horizon = 5});
  check(window.found && window.way == Way(5, kWait), "in a window it waits, as near as it can be");

  // The other one comes along the aisle. There is nowhere to let it pass, and the end is a wall.
  Reservations comes = clear(stage);
  for (int step = 0; step <= kLong; ++step) comes.stay(1, stage.cell({0, step < 5 ? step : 5}), step, step);
  check(!look(stage, comes, {.horizon = 5}).found, "without a way out there is no way");
}

void it_stays_where_nobody_will_come() {
  // Robot 1 will pass over the goal in the sixth step: to arrive before and be thrown out is not to arrive.
  Stage stage(6, kAisle, {fetching({0, 2}, Heading::kWest, {0, 0})});
  Reservations table = clear(stage);
  table.stay(1, stage.cell({0, 0}), 6, 6);
  const Looked short_stay = look(stage, table, {.horizon = kLong, .arrives = true, .rests = 2});
  check(short_stay.found && short_stay.way.size() == 2, "it has time to do its work before the other one comes");
  const Looked long_stay = look(stage, table, {.horizon = kLong, .arrives = true, .rests = 10});
  check(long_stay.found && long_stay.way.size() == 7, "it does not, and arrives after it");
}

void a_loaded_robot_goes_around_the_shelves() {
  const std::vector<Actor> actors{
      {.place = {1, 0}, .heading = Heading::kEast, .task = Task::kDeliver, .goal = {1, 2}, .loaded = true}};
  Stage stage(3, "....XG...", actors);
  const Looked around = look(stage, clear(stage), {.horizon = kLong, .arrives = true});
  check(around.found && around.way.size() == 7, "there is a shelf in the middle: four cells and three turns");
}

void the_limit_is_in_nodes() {
  Stage stage(6, kAisle, {fetching({0, 5}, Heading::kEast, {0, 0})});
  const Reservations table = clear(stage);
  const End end{.horizon = kLong, .arrives = true};
  const Looked whole = look(stage, table, end);
  check(whole.found && whole.opened > 5, "it needs some nodes");
  check(look(stage, table, end, whole.opened).found, "with as many it is found");
  const Looked cut = look(stage, table, end, whole.opened - 1);
  check(!cut.found && cut.opened == whole.opened - 1, "with one less it is not, and it opens no more than allowed");
}

void the_order_is_by_task() {
  const auto actor = [](int column, Task task, int goal, bool loaded) {
    return Actor{.place = {0, column}, .task = task, .goal = {1, goal}, .loaded = loaded};
  };
  Stage stage(8,
              "........"
              "XXXXC.GG",
              {actor(0, Task::kIdle, 0, false), actor(1, Task::kFetch, 1, false), actor(2, Task::kStow, 2, true),
               actor(4, Task::kDeliver, 7, true), actor(7, Task::kDeliver, 7, true), actor(5, Task::kCharge, 4, false),
               actor(3, Task::kFetch, 3, false)});
  stage.busy[6] = 1;
  std::vector<int> order;
  order_by_task(stage.look(), order);
  check(order == std::vector<int>{6, 5, 4, 3, 2, 1, 0},
        "who cannot leave, charge, deliver from nearby, deliver from far away, stow, fetch and nothing");
}

}  // namespace

int main() {
  a_table_knows_the_rules();
  alone_it_takes_the_shortest_way();
  it_waits_for_others_to_pass();
  it_stays_where_nobody_will_come();
  a_loaded_robot_goes_around_the_shelves();
  the_limit_is_in_nodes();
  the_order_is_by_task();
  return swarmops::test::result();
}
