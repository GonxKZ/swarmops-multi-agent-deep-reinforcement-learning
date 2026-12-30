// Four games played from beginning to end, and one number that sums up all that came out of each. It has to be the same
// with any compiler, with any options and with any number of threads: CMakeLists.txt builds this program several times.
//
// Whether the rules are right is not for this program to say: that is what the reference and RWARE are for. If a number
// changes, so does every recorded episode, and `kRulesVersion` has to go up.
#include <bit>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

#include "check.hpp"
#include "games.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"

using namespace swarmops;

namespace {

struct Played {
  std::uint64_t summary = 0;
  std::uint32_t events = 0;  // all that happened to somebody
};

template <class T>
void add(std::uint64_t& summary, std::span<const T> values) {
  for (const T value : values) {
    if constexpr (std::is_same_v<T, float>) {
      summary = engine::mix(summary, std::bit_cast<std::uint32_t>(value));
    } else {
      summary = engine::mix(summary, static_cast<std::uint64_t>(value));
    }
  }
}

Played play(const engine::Rules& rules, const std::vector<test::Drawing>& drawings, int threads) {
  constexpr int kEnvs = 9, kSteps = 500;
  const engine::Batch batch{.envs = kEnvs, .first_env = 5, .seed = 17, .demand_seed = 19, .threads = threads};
  engine::Engine engine(rules, batch, test::floors(drawings, rules.sensor_range));
  test::Memory memory(engine.game());
  const engine::Outputs out = memory.lend();
  Played played;
  engine.reset({}, out);
  for (int step = 0; step < kSteps; ++step) {
    if (rules.tie == engine::Tie::kGiven) {
      std::vector<std::uint32_t> keys(memory.events.size());
      for (std::size_t robot = 0; robot < keys.size(); ++robot)  // so few that some are equal
        keys[robot] = bounded(
            draw(29, {.step = static_cast<std::uint64_t>(step)}, Use::kPolicy, static_cast<std::uint32_t>(robot)), 3);
      engine.set_priority(keys);
    }
    engine.step(test::choose(engine, 23), out);
    if (memory.ends[0]) engine.reset(memory.ends, out);
    for (const std::uint32_t events : memory.events) played.events |= events;
    add<std::uint16_t>(played.summary, memory.window);
    add<std::uint8_t>(played.summary, memory.allowed);
    add<std::uint32_t>(played.summary, memory.events);
    add<float>(played.summary, memory.reward);
    add<std::uint32_t>(played.summary, memory.wait);
    add<bool>(played.summary, memory.ends);
    add<float>(played.summary, memory.rware);
    add<std::uint32_t>(played.summary, engine.state().counters);
    for (int env = 0; env < kEnvs; ++env) played.summary = engine::mix(played.summary, engine.digest(env));
  }
  return played;
}

struct Case {
  std::string name;
  engine::Rules rules;
  std::vector<test::Drawing> maps;
  std::uint64_t expected;
};

std::vector<Case> cases() {
  const test::Drawing aisles{"..........", ".XX.XX.XX.", ".XX.XX.XX.", "..........", "...GG.GG.."};
  const test::Drawing corner{"XGX.C", "G...G", "XG#.X"}, row{"GX.XG", ".CGX."}, wall{"XXXXXXXXXXX.", "..C..GG....."};

  const engine::Rules closed{.robots = 8, .open_orders = 4, .episode_steps = 200};
  engine::Rules crowded{.robots = 6, .open_orders = 2, .reissue_lifted = true, .episode_steps = 150};
  crowded.following = false;
  crowded.tie = engine::Tie::kIndex;
  engine::Rules open{.robots = 5,
                     .open_orders = 4,
                     .arrivals = std::vector<std::uint64_t>{1ULL << 63, 3ULL << 62},
                     .episode_steps = 120,
                     .sensor_range = 2,
                     .tie = engine::Tie::kGiven};
  open.energy = {.capacity = 120, .wait = 1, .charge = 30};
  open.lift_steps = 2;
  open.service_steps = 1;
  open.fault = 1ULL << 58;
  open.fault_steps = 3;
  open.dropout = 1ULL << 61;
  engine::Rules wide = open;
  wide.arrivals.reset();
  wide.robots = 7;
  wide.sensor_range = 5;
  wide.tie = engine::Tie::kRandom;

  return {
      {"a closed loop", closed, {aisles}, 0x9BDE72CB0F16C1B5},
      {"nobody follows", crowded, {corner, row}, 0x7FEB491F77D26BDA},
      {"an open loop with everything", open, {corner, row}, 0x427088C97CB1CBE2},
      {"a wide sensor and a closed loop with everything", wide, {aisles, wall}, 0xA5B3B2C492D5EAE4},
  };
}

}  // namespace

int main() {
  std::uint32_t events = 0;
  for (const Case& game : cases()) {
    for (const int threads : {1, 2, 3, 4}) {
      const Played played = play(game.rules, game.maps, threads);
      events |= played.events;
      if (played.summary == game.expected) continue;
      std::cerr << game.name << ", " << threads << " threads: 0x" << std::hex << played.summary << std::dec << '\n';
      test::check(false, "the summary is another one");
    }
  }
  test::check(events == 0xFFFF, "all that can happen to a robot has happened to somebody");
  return test::result();
}
