// A batch belongs to one thread at a time. ThreadSanitizer runs this program too, and it does see whether the second
// one reads anything before it is turned away.
#include <atomic>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

#include "check.hpp"
#include "games.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"

using namespace swarmops;

int main() {
  constexpr int kEnvs = 64, kTries = 100'000;
  const engine::Rules rules{.robots = 4, .open_orders = 2, .episode_steps = kTries};
  const test::Drawing drawing{"......", ".XXXX.", ".XXXX.", "..GG.."};
  engine::Engine engine(rules, {.envs = kEnvs, .threads = 2}, test::floors({drawing}, 1));
  engine.reset({}, {});

  std::atomic<bool> playing{true};
  std::atomic<int> refused{0};
  std::jthread other([&] {
    while (playing) {
      try {
        engine.digest(0);
      } catch (const std::runtime_error&) {
        ++refused;
      }
    }
  });
  std::uint32_t played = 0;
  const std::vector<std::uint8_t> actions(static_cast<std::size_t>(kEnvs) * 4, 1);
  for (int turn = 0; turn < kTries && (refused < 100 || played < 100); ++turn) {
    try {
      engine.step(actions, {});
      ++played;
    } catch (const std::runtime_error&) {
      std::this_thread::yield();  // the other one was looking at a warehouse
    }
  }
  playing = false;
  other.join();
  test::check(refused >= 100, "whoever comes in during a step is turned away");
  test::check(played >= 100, "and the step goes on");
  for (const std::uint32_t clock : engine.state().clock)
    test::check(clock == played, "a step that was refused played nothing");
  return test::result();
}
