// The bytes play a warehouse for a while and then change its copy. Either the engine refuses it, and nothing changes,
// or it can be played to the end.
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "bytes.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"

using namespace swarmops;

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  test::Bytes bytes({data, size});
  const auto game = test::start(bytes);
  if (!game) return 0;
  engine::Engine engine(game->rules, {.seed = game->seed}, game->maps);
  std::vector<std::uint8_t> actions(static_cast<std::size_t>(game->rules.robots));
  const auto last = static_cast<std::uint32_t>(game->rules.episode_steps);
  const auto play_until = [&](std::uint32_t clock) {
    while (engine.state().clock[0] < clock) {
      for (auto& action : actions) action = static_cast<std::uint8_t>(bytes.next(8) < 4 ? 1 : bytes.next(6));
      engine.step(actions, {});
    }
  };
  engine.reset({}, {});
  play_until(bytes.next(last + 1));

  const std::vector<std::uint32_t> before = engine.snapshot(0);
  std::vector<std::uint32_t> copy = before;
  for (int changes = bytes.number(1, 4); changes > 0; --changes) {
    const std::size_t place = bytes.word(2) % copy.size();
    switch (bytes.next(5)) {
      case 0:
        copy[place] = bytes.word();
        break;
      case 1:
        ++copy[place];
        break;
      case 2:
        --copy[place];
        break;
      case 3:  // what another part of the copy says
        copy[place] = copy[bytes.word(2) % copy.size()];
        break;
      default:
        copy.resize(place + 1);
    }
  }
  try {
    engine.restore(0, copy);
  } catch (const std::invalid_argument&) {
    test::require(engine.snapshot(0) == before, "a copy that is refused changes something");
    return 0;
  }
  test::require(engine.snapshot(0) == copy, "what comes out is not what went in");
  play_until(last);
  return 0;
}
