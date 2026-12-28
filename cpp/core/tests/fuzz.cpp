// The bytes draw a map and choose a goal. Whatever they say, a distance has to agree with those around it.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/routes.hpp"

using namespace swarmops;

namespace {

void require(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", what);
  std::abort();
}

// Bellman's equation: one action, taken well, brings the robot one step closer. It knows nothing about searches.
void check_table(const FloorPlan& plan, int goal, Walk walk, const std::vector<std::uint8_t>& resting) {
  const std::vector<std::uint16_t> steps = distances(plan, goal, walk, resting);
  const Layout& box = plan.layout();
  const auto flags = plan.flags();
  const auto blocked = [&](int cell) {
    const auto c = static_cast<std::size_t>(cell);
    const bool shelf = resting.empty() ? (flags[c] & cell::kStorage) != 0 : resting[c] != 0;
    return (flags[c] & cell::kWall) != 0 || (walk.loaded && shelf && cell != goal);
  };
  for (int cell = 0; cell < box.cells(); ++cell) {
    for (unsigned h = 0; h < 4; ++h) {
      const auto value = [&](int c, unsigned heading) -> int {
        return steps[static_cast<std::size_t>(c) * 4 + heading];
      };
      if (flags[static_cast<std::size_t>(cell)] & cell::kWall) {
        require(value(cell, h) == kNone, "a wall has a distance");
        continue;
      }
      if (cell == goal) {
        require(value(cell, h) == 0, "the goal is not at zero");
        continue;
      }
      int best = kNone;
      const auto consider = [&best](int d) { best = d == kNone ? best : std::min(best, d + 1); };
      if (walk.turns) {
        consider(value(cell, (h + 1) % 4));
        consider(value(cell, (h + 3) % 4));
      }
      for (unsigned way = 0; way < 4; ++way) {  // without turns, every way is as good as straight on
        if (walk.turns && way != h) continue;
        const int ahead = cell + box.step(static_cast<Heading>(way));
        if (!blocked(ahead)) consider(value(ahead, way));
      }
      require(value(cell, h) == best, "a distance does not follow from its neighbours");
    }
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  std::size_t at = 0;
  const auto next = [&](unsigned options) -> unsigned { return at < size ? data[at++] % options : 0U; };
  const auto length = [&](unsigned options) { return static_cast<int>(next(options)); };

  const int height = 1 + length(7), width = 1 + length(7);
  const Layout box{height + length(3), width + length(3), 1 + length(2)};
  constexpr std::array<std::uint8_t, 8> kMarks{
      0, 0, 0, cell::kStorage, cell::kStorage, cell::kWall, cell::kStation, cell::kCharger};
  std::vector<std::uint8_t> flags(static_cast<std::size_t>(height * width));
  for (auto& flag : flags) flag = kMarks[next(kMarks.size())];
  if (next(32) == 31) flags[0] = static_cast<std::uint8_t>(next(256));  // now and then, a mark that may not exist
  const int goal = length(static_cast<unsigned>(box.cells() + 1));      // the last value is outside the map
  std::vector<std::uint8_t> resting(static_cast<std::size_t>(box.cells()));
  for (auto& shelf : resting) shelf = next(4) == 3;

  try {
    const FloorPlan plan(flags, height, width, box);
    for (const Walk walk : {Walk{false, true}, Walk{false, false}, Walk{true, true}, Walk{true, false}}) {
      check_table(plan, goal, walk, {});
      check_table(plan, goal, walk, resting);
    }
  } catch (const std::invalid_argument&) {
    return 0;  // a map that is not a warehouse, or a goal outside it: saying so is the right answer
  }
  return 0;
}
