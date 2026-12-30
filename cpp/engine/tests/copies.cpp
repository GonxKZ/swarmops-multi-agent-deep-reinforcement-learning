// A copy that somebody has cut or changed: either it is refused and nothing changes, or it can be played to the end.
// AddressSanitizer runs this program too, and it does see whether anybody reads out of range on the way.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "games.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"

using namespace swarmops;
using test::check;

namespace {

constexpr int kSteps = 60;

engine::Engine warehouse(bool closed) {
  engine::Rules rules{.robots = 4, .open_orders = 3, .reissue_lifted = true, .episode_steps = kSteps};
  if (!closed) rules.arrivals = std::vector<std::uint64_t>{1ULL << 62, 1ULL << 63};
  rules.energy = {.capacity = 90, .charge = 25};
  rules.lift_steps = rules.fault_steps = 2;
  rules.service_steps = 1;
  rules.fault = 1ULL << 58;
  return {rules, {.first_env = 3}, test::floors({{"XGX.C", "G...G", "XG#.X"}}, 1)};
}

void play_to_the_end(engine::Engine& engine) {
  while (engine.state().clock[0] < kSteps) engine.step(test::choose(engine, 31), {});
}

void nothing_is_lost(bool closed) {
  engine::Engine one = warehouse(closed), other = warehouse(closed);
  one.reset({}, {});
  while (one.state().clock[0] < kSteps) {
    const std::vector<std::uint32_t> copy = one.snapshot(0);
    other.restore(0, copy);
    check(other.snapshot(0) == copy, "what goes in comes out");
    check(other.digest(0) == one.digest(0), "and it is the same warehouse");
    check(other.state().codes == one.state().codes, "which looks the same");
    check(other.state().since == one.state().since, "and has the same orders");
    one.step(test::choose(one, 31), {});
  }
  play_to_the_end(other);
  check(other.digest(0) == one.digest(0), "from any step, it goes on to the same end");
}

// Whether the engine takes the copy. When it does not, the warehouse stays as it was.
bool accepts(engine::Engine& engine, std::span<const std::uint32_t> copy) {
  const std::vector<std::uint32_t> before = engine.snapshot(0);
  try {
    engine.restore(0, copy);
    return true;
  } catch (const std::invalid_argument&) {
    check(engine.snapshot(0) == before, "a copy that is refused changes nothing");
    return false;
  }
}

void whatever_is_accepted_can_be_played(bool closed) {
  engine::Engine engine = warehouse(closed);
  engine.reset({}, {});
  while (engine.state().clock[0] < kSteps / 2) engine.step(test::choose(engine, 31), {});
  const std::vector<std::uint32_t> copy = engine.snapshot(0);

  for (std::size_t size = 0; size < copy.size(); ++size)
    check(!accepts(engine, std::span(copy).first(size)), "a copy that has been cut");
  std::vector<std::uint32_t> longer = copy;
  longer.push_back(0);
  check(!accepts(engine, longer), "a copy with something else behind");

  int accepted = 0;
  for (std::size_t word = 0; word < copy.size(); ++word) {
    for (const std::uint32_t value :
         {0U, 1U, copy[word] + 1, copy[word] - 1, copy[word] ^ 0x10000U, 0xFFFFU, 0xFFFFFFFFU}) {
      std::vector<std::uint32_t> changed = copy;
      changed[word] = value;
      if (!accepts(engine, changed)) continue;
      ++accepted;
      play_to_the_end(engine);
      engine.restore(0, copy);
    }
  }
  check(accepted > 0, "some changes do not break anything, such as another episode");
}

}  // namespace

int main() {
  for (const bool closed : {true, false}) {
    nothing_is_lost(closed);
    whatever_is_accepted_can_be_played(closed);
  }
  return test::result();
}
