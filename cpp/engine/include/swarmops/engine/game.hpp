// What decides an episode: the rules, the seeds and the maps. The names and the units are those of
// swarmops/contracts/simulation.py, with every probability as a threshold for a draw of 64 bits.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "swarmops/grid.hpp"

namespace swarmops::engine {

inline constexpr int kRulesVersion = 1;  // goes up when the same inputs give another episode
inline constexpr int kMostRobots = 255;  // each one shows the others a number from 1 to 255

enum class Tie : std::uint8_t { kRandom, kIndex, kGiven };

struct Energy {
  std::int32_t capacity = 0, wait = 0, move = 2, move_loaded = 3, turn = 1, toggle = 2, charge = 20;
};

struct Rules {
  int robots = 1;
  int open_orders = 1;
  // As many orders come in as thresholds the draw of the step reaches. Without them the loop is closed.
  std::optional<std::vector<std::uint64_t>> arrivals = std::nullopt;
  bool reissue_lifted = false;
  int episode_steps = 500;
  int sensor_range = 1;
  bool following = true;
  Tie tie = Tie::kRandom;
  Energy energy{};
  int lift_steps = 1;
  int service_steps = 0;
  std::uint64_t fault = 0;  // a robot breaks down when its draw is below
  int fault_steps = 1;
  std::uint64_t dropout = 0;  // a cell comes out unseen when its draw is below

  std::size_t side() const noexcept { return 2 * static_cast<std::size_t>(sensor_range) + 1; }  // of a window, in cells
};

struct Batch {
  int envs = 1;
  std::uint64_t first_env = 0, seed = 0, demand_seed = 0;
  int threads = 1;
};

// All that the warehouses of a batch share. Nobody writes in it once it is built, so the threads read it without locks.
struct Game {
  // Takes the maps over instead of copying them. All of them have the same layout, whose border is as wide as the
  // sensor reaches. Throws std::invalid_argument when nobody could play the game.
  Game(Rules asked, const Batch& numbers, std::vector<FloorPlan> plans);

  const FloorPlan& floor(std::uint64_t number) const noexcept { return maps[number % maps.size()]; }

  using Costs = std::array<std::array<std::int32_t, 5>, 2>;  // [is it loaded][action]

  Rules rules;
  Batch batch;
  std::vector<FloorPlan> maps;
  Layout layout;
  Costs cost;
  std::vector<std::vector<std::uint16_t>> free;  // of each map, the cells without a wall in reading order
  int shelves = 0;                               // of the map that has the most
};

}  // namespace swarmops::engine
