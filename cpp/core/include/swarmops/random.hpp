// Random numbers as a pure function of (seed, warehouse, episode, step, purpose, index): Philox4x64-10.
#pragma once
#include <array>
#include <cstdint>
#include <span>

namespace swarmops {

using Block = std::array<std::uint64_t, 4>;
using Key = std::array<std::uint64_t, 2>;

Block philox4x64(Block counter, Key key) noexcept;
std::uint32_t bounded(std::uint64_t bits, std::uint32_t n) noexcept;  // [0, n), by the high half of the product

// What a draw is for, with the numbers of swarmops/contracts/grid.py. A new use takes a new number: renumbering would
// change every recorded episode.
enum class Use : std::uint64_t {
  kStart = 0,     // starting cell of each robot
  kHeading = 1,   // starting heading
  kRequest = 2,   // closed loop: sequence of requested shelves
  kArrivals = 3,  // open loop: how many orders come in
  kShelf = 4,     // open loop: which shelf each of them asks for
  kTie = 5,
  kFault = 6,
  kSensor = 7,
  kMark = 8,    // number that a robot shows during an episode
  kPolicy = 9,  // action that a policy samples when it is evaluated
};

struct Moment {
  std::uint64_t env = 0, episode = 0, step = 0;
};

std::uint64_t draw(std::uint64_t seed, const Moment& moment, Use use, std::uint32_t index) noexcept;

// The same numbers for whoever needs many of one use at one moment: four indices in a row cost one block, not four.
class Draws {
 public:
  Draws(std::uint64_t seed, const Moment& moment, Use use) noexcept;
  std::uint64_t operator[](std::uint32_t index) noexcept;

 private:
  Block first_;  // counter of the block that holds the first four
  Key key_;
  Block bits_{};                      // the last block that somebody has asked for,
  std::uint32_t block_ = 0xFFFFFFFF;  // and its number: an index of 32 bits does not reach this one
};

// Fills `out`, one number from 1 to 255 per robot and no two equal. Throws std::invalid_argument above 255 robots.
void marks(std::uint64_t seed, const Moment& moment, std::span<std::uint8_t> out);

}  // namespace swarmops
