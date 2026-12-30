// Python looks at the rules first. Whoever comes in through C++ finds the same limits, because an index out of its
// array is not an error that somebody can see.
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "games.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/grid.hpp"

using namespace swarmops;

namespace {

struct Plan {
  engine::Rules rules{.robots = 2, .open_orders = 2};
  engine::Batch batch;
  std::vector<test::Drawing> maps{{"XXXX.", ".#..G"}};
  int border = 1;

  engine::Engine build() const { return {rules, batch, test::floors(maps, border)}; }
};

void what_nobody_can_play() {
  using Change = void (*)(Plan&);
  const std::vector<std::pair<std::string, Change>> refused{
      {"no warehouses", [](Plan& plan) { plan.batch.envs = 0; }},
      {"numbers over 64 bits",
       [](Plan& plan) { plan.batch = {.envs = 2, .first_env = std::numeric_limits<std::uint64_t>::max()}; }},
      {"no threads", [](Plan& plan) { plan.batch.threads = 0; }},
      {"no maps", [](Plan& plan) { plan.maps.clear(); }},
      {"no robots", [](Plan& plan) { plan.rules.robots = 0; }},
      {"more robots than marks", [](Plan& plan) { plan.rules.robots = 256; }},
      {"more robots than cells", [](Plan& plan) { plan.rules.robots = 10; }},
      {"no orders", [](Plan& plan) { plan.rules.open_orders = 0; }},
      {"more orders than numbers", [](Plan& plan) { plan.rules.open_orders = 65'536; }},
      {"more orders than shelves", [](Plan& plan) { plan.rules.open_orders = 3; }},
      {"thresholds that go down", [](Plan& plan) { plan.rules.arrivals = std::vector<std::uint64_t>{2, 1}; }},
      {"an episode without steps", [](Plan& plan) { plan.rules.episode_steps = 0; }},
      {"an episode without end", [](Plan& plan) { plan.rules.episode_steps = 100'001; }},
      {"energy below zero", [](Plan& plan) { plan.rules.energy.capacity = -1; }},
      {"too much energy", [](Plan& plan) { plan.rules.energy.capacity = 1'000'000'001; }},
      {"a step that gives energy", [](Plan& plan) { plan.rules.energy.move = -1; }},
      {"too much charge", [](Plan& plan) { plan.rules.energy.charge = 10'001; }},
      {"a lift that takes no time", [](Plan& plan) { plan.rules.lift_steps = 0; }},
      {"a lift over 16 bits", [](Plan& plan) { plan.rules.lift_steps = 65'537; }},
      {"a station before its time", [](Plan& plan) { plan.rules.service_steps = -1; }},
      {"a fault that takes no time", [](Plan& plan) { plan.rules.fault_steps = 0; }},
      {"a border narrower than the sensor", [](Plan& plan) { plan.rules.sensor_range = 2; }},
  };
  for (const auto& [what, change] : refused) {
    Plan plan;
    change(plan);
    test::check_throws<std::invalid_argument>([&plan] { plan.build(); }, what);
  }
  Plan plan;
  plan.rules.robots = 8;
  plan.rules.arrivals = std::vector<std::uint64_t>{};
  test::check(plan.build().state().cells.size() == 8, "they fit in the first map");
  plan.maps.push_back({"XG.", "..."});
  test::check_throws<std::invalid_argument>([&plan] { plan.build(); }, "and all of them have to have room");
}

void maps_of_different_layouts() {
  std::vector<FloorPlan> maps = test::floors({{"XXXG."}}, 1);
  maps.push_back(test::floors({{"XXXG.."}}, 1).front());
  test::check_throws<std::invalid_argument>(
      [&maps] { const engine::Engine engine({.robots = 1, .open_orders = 1}, {.envs = 2}, std::move(maps)); },
      "the cells of a batch are numbered in the same way in all of its maps");
}

void questions_about_what_is_not_there() {
  engine::Engine engine = Plan{}.build();
  test::check_throws<std::runtime_error>([&] { engine.step(std::vector<std::uint8_t>(2, 0), {}); }, "not started");
  engine.reset({}, {});
  const int inside = engine.game().layout.cell(0, 0), outside = engine.game().layout.cells();
  for (const int goal : {-1, 0, inside - 1, outside - 1, outside, 1'000'000}) {
    test::check_throws<std::invalid_argument>([&] { engine.distances(0, goal, {}); }, "the border is no goal");
    test::check_throws<std::invalid_argument>([&] { engine.distances_now(0, goal, {}); }, "nor now");
  }
  for (const int env : {-1, 1}) {
    test::check_throws<std::out_of_range>([&] { engine.restart(env, 0); }, "restart");
    test::check_throws<std::out_of_range>([&] { engine.orders(env); }, "orders");
    test::check_throws<std::out_of_range>([&] { engine.digest(env); }, "digest");
    test::check_throws<std::out_of_range>([&] { engine.snapshot(env); }, "snapshot");
    test::check_throws<std::out_of_range>([&] { engine.restore(env, {}); }, "restore");
    test::check_throws<std::out_of_range>([&] { engine.distances_now(env, inside, {}); }, "distances");
    test::check_throws<std::out_of_range>([&] { engine.distances(env, inside, {}); }, "a map");
  }
  test::check_throws<std::invalid_argument>([&] { engine.set_priority({}); }, "nobody would read the keys");
}

// There is no number after the last episode, and going back to the first one would repeat it without telling anybody.
void the_last_episode() {
  engine::Engine engine = Plan{}.build();
  engine.restart(0, std::numeric_limits<std::uint32_t>::max());
  test::check_throws<std::invalid_argument>([&] { engine.reset({}, {}); }, "there is no other episode");
  engine.step(std::vector<std::uint8_t>(2, 0), {});
}

}  // namespace

int main() {
  what_nobody_can_play();
  maps_of_different_layouts();
  questions_about_what_is_not_there();
  the_last_episode();
  return test::result();
}
