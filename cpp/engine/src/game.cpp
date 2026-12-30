#include "swarmops/engine/game.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "swarmops/grid.hpp"

namespace swarmops::engine {

namespace {

// The limits of contracts/simulation.py. Python has already looked at them, with better words; here they are what keeps
// every index inside its array.
Rules checked(Rules rules, const Batch& batch, const std::vector<FloorPlan>& maps) {
  const auto require = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
  };
  require(!maps.empty() && batch.envs >= 1, "a batch takes at least one map and one warehouse");
  require(batch.first_env <= UINT64_MAX - static_cast<std::uint64_t>(batch.envs - 1),
          "the warehouses are numbered with 64 bits");
  require(rules.robots >= 1 && rules.robots <= kMostRobots, "a warehouse has between 1 and 255 robots");
  require(rules.open_orders >= 1 && rules.open_orders <= kNone, "open_orders goes from 1 to 65535");
  require(rules.episode_steps >= 1 && rules.episode_steps <= 100'000, "an episode has between 1 and 100000 steps");
  require(!rules.arrivals || std::ranges::is_sorted(*rules.arrivals), "the thresholds of the arrivals go upwards");

  const Energy& energy = rules.energy;
  constexpr std::int32_t kMostEnergy = 1'000'000'000, kMostCost = 10'000;
  require(energy.capacity >= 0 && energy.capacity <= kMostEnergy, "the capacity goes from 0 to 1000000000");
  for (const std::int32_t cost :
       {energy.wait, energy.move, energy.move_loaded, energy.turn, energy.toggle, energy.charge})
    require(cost >= 0 && cost <= kMostCost, "a cost goes from 0 to 10000");
  constexpr int kLongest = 60'000;
  require(rules.lift_steps >= 1 && rules.lift_steps <= kLongest, "lift_steps goes from 1 to 60000");
  require(rules.service_steps >= 0 && rules.service_steps <= kLongest, "service_steps goes from 0 to 60000");
  require(rules.fault_steps >= 1 && rules.fault_steps <= kLongest, "fault_steps goes from 1 to 60000");

  const Layout& layout = maps.front().layout();
  require(layout.border == rules.sensor_range, "the border has to be as wide as the sensor reaches");
  for (const FloorPlan& map : maps) {
    const Layout& other = map.layout();
    require(other.height == layout.height && other.width == layout.width && other.border == layout.border,
            "the maps of a batch share one layout");
    const auto walls = std::ranges::count(map.flags(), std::uint8_t{cell::kWall});
    require(rules.robots <= layout.cells() - walls, "the robots do not fit in the map");
    // A delivery opens another request at once, and there has to be a shelf to ask for.
    const int spare = rules.reissue_lifted ? 1 : rules.robots;
    require(rules.arrivals || rules.open_orders + spare <= std::ssize(map.storage()),
            "a closed loop needs more shelves than orders");
  }
  return rules;
}

Game::Costs costs(const Energy& energy) {
  return {{{energy.wait, energy.move, energy.turn, energy.turn, energy.toggle},
           {energy.wait, energy.move_loaded, energy.turn, energy.turn, energy.toggle}}};
}

}  // namespace

Game::Game(Rules asked, const Batch& numbers, std::vector<FloorPlan> plans)
    : rules(checked(std::move(asked), numbers, plans)),
      batch(numbers),
      maps(std::move(plans)),
      layout(maps.front().layout()),
      cost(costs(rules.energy)) {
  for (const FloorPlan& map : maps) {
    shelves = std::max(shelves, static_cast<int>(map.storage().size()));
    std::vector<std::uint16_t>& cells = free.emplace_back();
    for (std::size_t id = 0; id < map.flags().size(); ++id)
      if (map.flags()[id] != cell::kWall) cells.push_back(static_cast<std::uint16_t>(id));
  }
}

}  // namespace swarmops::engine
