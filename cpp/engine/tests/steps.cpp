// Plays one warehouse of RWARE for as many steps as it is told. benchmarks/engine/instructions.py runs it inside
// callgrind, which only counts from `Engine::step` inwards. Without arguments it plays a few steps of each kind, so
// that CTest notices the day when it stops working.
//
//   engine_steps <rows of shelves> <columns of shelves> <robots> <sensor range> <nothing|window|rware> <steps>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "games.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/grid.hpp"

using namespace swarmops;

namespace {

struct Warehouse {
  int rows = 1, columns = 3;  // of blocks of shelves
  int robots = 4, sensor_range = 1;
};

// The floor plan that RWARE draws from its parameters.
FloorPlan rware_plan(const Warehouse& size) {
  constexpr int kBlock = 8;  // shelves in each column of a block
  const int height = (kBlock + 1) * size.rows + 2, width = 3 * size.columns + 1;
  std::vector<std::uint8_t> flags;
  for (int row = 0; row < height; ++row) {
    for (int column = 0; column < width; ++column) {
      const bool gate = column == width / 2 - 1 || column == width / 2;
      const bool aisle =
          column % 3 == 0 || row % (kBlock + 1) == 0 || row == height - 1 || (row > height - (kBlock + 3) && gate);
      const std::uint8_t mark = row == height - 1 && gate ? cell::kStation : std::uint8_t{0};
      flags.push_back(aisle ? mark : cell::kStorage);
    }
  }
  return {flags, height, width, Layout{.height = height, .width = width, .border = size.sensor_range}};
}

// Returns how many times a robot has entered another cell, so that nobody can say that nothing was played.
std::uint32_t play(const Warehouse& size, std::string_view output, int steps) {
  const engine::Rules rules{.robots = size.robots, .open_orders = size.robots, .sensor_range = size.sensor_range};
  std::vector<FloorPlan> maps;
  maps.push_back(rware_plan(size));
  engine::Engine engine(rules, {.seed = 1, .demand_seed = 2}, std::move(maps));
  test::Memory memory(engine.game());
  engine::Outputs out;  // what the caller asks for: nothing, what a policy learns from, or what RWARE gives
  if (output != "nothing") out = memory.lend();
  if (output == "window") out.rware = {};
  if (output == "rware") out.window = {};
  std::uint32_t moved = 0;
  while (steps > 0) {
    engine.reset({}, out);
    for (int step = 0; step < rules.episode_steps && steps > 0; ++step, --steps)
      engine.step(test::choose(engine, 3), out);
    for (std::size_t robot = 0; robot < static_cast<std::size_t>(rules.robots); ++robot)
      moved += engine.state().counters[robot * kCounters + static_cast<std::size_t>(Counter::kMovedEmpty)];
  }
  return moved;
}

}  // namespace

int main(int count, char** values) {
  const std::vector<std::string> asked(values + 1, values + count);
  if (asked.size() == 6) {
    const Warehouse size{std::stoi(asked[0]), std::stoi(asked[1]), std::stoi(asked[2]), std::stoi(asked[3])};
    std::cout << play(size, asked[4], std::stoi(asked[5])) << " cells entered\n";
    return 0;
  }
  for (const std::string_view output : {"nothing", "window", "rware"})
    if (play({}, output, 50) == 0) return 1;
  return 0;
}
