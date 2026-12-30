// Games for the native tests: maps as drawings, robots that draw what to do, and memory for all that comes out.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "drawing.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"

namespace swarmops::test {

using Drawing = std::vector<std::string_view>;  // one text for each row

// The plans of a batch, in the layout that holds them all.
inline std::vector<FloorPlan> floors(const std::vector<Drawing>& drawings, int border) {
  Layout layout{.height = 0, .width = 0, .border = border};
  for (const Drawing& rows : drawings) {
    layout.height = std::max(layout.height, static_cast<int>(rows.size()));
    layout.width = std::max(layout.width, static_cast<int>(rows.front().size()));
  }
  std::vector<FloorPlan> plans;
  for (const Drawing& rows : drawings) {
    std::vector<std::uint8_t> flags;
    for (const std::string_view row : rows)
      for (const char mark : row) flags.push_back(flag_of(mark));
    plans.emplace_back(flags, static_cast<int>(rows.size()), static_cast<int>(rows.front().size()), layout);
  }
  return plans;
}

// Memory for all that a step writes.
struct Memory {
  explicit Memory(const engine::Game& game) {
    const auto envs = static_cast<std::size_t>(game.batch.envs);
    const std::size_t robots = envs * static_cast<std::size_t>(game.rules.robots);
    const auto side = static_cast<std::size_t>(2 * game.rules.sensor_range + 1);
    window.resize(robots * side * side);
    allowed.resize(robots);
    events.resize(robots);
    reward.resize(robots);
    wait.resize(robots);
    truncated = std::make_unique<bool[]>(envs);  // there is no `bool` inside a std::vector<bool>
    ends = {truncated.get(), envs};
    rware.resize(robots * (8 + 7 * side * side));
  }

  engine::Outputs lend() {
    return {.window = window,
            .allowed = allowed,
            .events = events,
            .reward = reward,
            .wait = wait,
            .truncated = ends,
            .rware = rware};
  }

  std::vector<std::uint16_t> window;
  std::vector<std::uint8_t> allowed;
  std::vector<std::uint32_t> events, wait;
  std::vector<float> reward, rware;
  std::unique_ptr<bool[]> truncated;
  std::span<bool> ends;
};

// What each robot tries now. Half of the time it advances: robots that turn where they are never meet anybody.
inline std::vector<std::uint8_t> choose(const engine::Engine& engine, std::uint64_t seed) {
  constexpr std::array<std::uint8_t, 16> kActions{1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 3, 4, 4, 0, 5};  // 5 is no action
  const engine::Game& game = engine.game();
  const auto robots = static_cast<std::uint32_t>(game.rules.robots);
  std::vector<std::uint8_t> actions;
  for (std::size_t env = 0; env < engine.state().clock.size(); ++env) {
    const Moment moment{
        .env = game.batch.first_env + env, .episode = engine.state().episode[env], .step = engine.state().clock[env]};
    Draws draws(seed, moment, Use::kPolicy);
    for (std::uint32_t robot = 0; robot < robots; ++robot) actions.push_back(kActions[draws[robot] % kActions.size()]);
  }
  return actions;
}

}  // namespace swarmops::test
