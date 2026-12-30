// What the two fuzzers share: a game out of random bytes, and the same words when something breaks.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/grid.hpp"

namespace swarmops::test {

inline void require(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "%s\n", what);
  std::abort();
}

// When there are none left it goes on with zeros, so any input is a game.
class Bytes {
 public:
  explicit Bytes(std::span<const std::uint8_t> data) : data_(data) {}

  unsigned next(unsigned options) { return at_ < data_.size() ? data_[at_++] % options : 0U; }
  int number(int first, int last) { return first + static_cast<int>(next(static_cast<unsigned>(last - first + 1))); }
  std::uint32_t word(int size = 4) {  // of so many bytes
    std::uint32_t value = 0;
    for (; size > 0; --size) value = value << 8 | next(256);
    return value;
  }
  bool empty() const { return at_ >= data_.size(); }

 private:
  std::span<const std::uint8_t> data_;
  std::size_t at_ = 0;
};

struct Start {
  engine::Rules rules;
  std::uint64_t seed = 0;
  std::vector<FloorPlan> maps;  // all of them in the same layout
};

// Nothing if the bytes say something that is not a warehouse, or that nobody can play.
inline std::optional<Start> start(Bytes& bytes) {
  constexpr std::array<std::uint8_t, 8> kMarks{
      0, 0, cell::kStorage, cell::kStorage, cell::kStation, cell::kWall, cell::kCharger, 0};
  Start game;
  engine::Rules& rules = game.rules;
  rules.robots = bytes.number(1, 12);
  rules.open_orders = bytes.number(1, 6);
  if (bytes.next(2) == 0) rules.arrivals = std::vector<std::uint64_t>{1ULL << 62, 1ULL << 63};
  rules.reissue_lifted = bytes.next(2) == 0;
  rules.episode_steps = bytes.number(1, 60);
  rules.sensor_range = bytes.number(1, 3);
  rules.following = bytes.next(4) != 0;
  rules.tie = static_cast<engine::Tie>(bytes.next(3));
  rules.energy.capacity = static_cast<int>(bytes.next(4)) * 20;
  rules.energy.wait = bytes.number(0, 1);
  rules.lift_steps = bytes.number(1, 3);
  rules.service_steps = bytes.number(0, 2);
  rules.fault = std::uint64_t{bytes.next(3)} << 60;
  rules.fault_steps = bytes.number(1, 3);
  rules.dropout = std::uint64_t{bytes.next(3)} << 60;
  game.seed = bytes.word();

  const Layout layout{bytes.number(1, 7), bytes.number(2, 7), rules.sensor_range};
  try {
    for (int k = bytes.number(1, 3); k > 0; --k) {
      const int height = bytes.number(1, layout.height), width = bytes.number(1, layout.width);
      std::vector<std::uint8_t> flags(static_cast<std::size_t>(height * width));
      for (auto& flag : flags) flag = kMarks[bytes.next(kMarks.size())];
      game.maps.emplace_back(flags, height, width, layout);
    }
    const engine::Game playable(rules, {}, game.maps);
  } catch (const std::invalid_argument&) {
    return std::nullopt;  // saying so is the right answer
  }
  return game;
}

}  // namespace swarmops::test
