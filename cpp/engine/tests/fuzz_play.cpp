// The bytes draw the maps, the rules and what each robot does. Whatever they say, nobody shares a cell nor goes through
// anybody, and a copy goes on by itself in the same way as the warehouse that it was taken from.
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "bytes.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/grid.hpp"

using namespace swarmops;
using test::require;

namespace {

void nobody_meets(std::span<const std::uint16_t> before, std::span<const std::uint16_t> now) {
  for (std::size_t one = 0; one < now.size(); ++one) {
    for (std::size_t other = 0; other < one; ++other) {
      require(now[one] != now[other], "two robots share a cell");
      require(now[one] != before[other] || now[other] != before[one], "two robots go through each other");
    }
  }
}

}  // namespace

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  test::Bytes bytes({data, size});
  const auto game = test::start(bytes);
  if (!game) return 0;

  // The second warehouse of the batch, and another engine where it is alone. From a copy it goes on in there.
  constexpr int kEnvs = 3;
  engine::Engine batch(game->rules, {.envs = kEnvs, .first_env = 7, .seed = game->seed}, game->maps);
  engine::Engine alone(game->rules, {.first_env = 8, .seed = game->seed}, game->maps);
  const auto robots = static_cast<std::size_t>(game->rules.robots);
  std::vector<std::uint8_t> actions(kEnvs * robots);
  std::vector<std::uint32_t> keys(kEnvs * robots);
  batch.reset({}, {});
  const engine::State &state = batch.state(), &copied = alone.state();
  for (int step = 0; step < game->rules.episode_steps && !bytes.empty(); ++step) {
    for (auto& action : actions) action = static_cast<std::uint8_t>(bytes.next(8) < 4 ? 1 : bytes.next(6));
    const std::span<const std::uint8_t> mine = std::span(actions).subspan(robots, robots);
    if (game->rules.tie == engine::Tie::kGiven) {
      for (auto& key : keys) key = bytes.next(3);
      batch.set_priority(keys);
      alone.set_priority(std::span(keys).subspan(robots, robots));
    }
    const std::vector<std::uint32_t> copy = batch.snapshot(1);
    alone.restore(0, copy);
    require(alone.snapshot(0) == copy, "a copy loses something on the way");

    const std::vector<std::uint16_t> before = state.cells;
    batch.step(actions, {});
    alone.step(mine, {});
    for (std::size_t env = 0; env < kEnvs; ++env)
      nobody_meets(std::span(before).subspan(env * robots, robots),
                   std::span(state.cells).subspan(env * robots, robots));
    require(batch.digest(1) == alone.digest(0), "alone, a warehouse does something else");
    const std::size_t cells = copied.codes.size();
    require(std::vector(state.codes.begin() + static_cast<std::ptrdiff_t>(cells),
                        state.codes.begin() + static_cast<std::ptrdiff_t>(2 * cells)) == copied.codes,
            "alone, a warehouse looks different");
  }
  return 0;
}
