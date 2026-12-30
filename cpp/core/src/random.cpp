#include "swarmops/random.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>

namespace swarmops {

namespace {

using Wide = unsigned __int128;

constexpr std::uint64_t high(Wide product) noexcept { return static_cast<std::uint64_t>(product >> 64); }
constexpr std::uint64_t low(Wide product) noexcept { return static_cast<std::uint64_t>(product); }

// Second word of every key: "SwarmOps" in ASCII. It keeps these numbers apart from those of any other program that uses
// the same generator with the same seed.
constexpr std::uint64_t kDomain = 0x537761726D4F7073;

constexpr std::uint32_t kMarks = 255;

}  // namespace

// Salmon et al., "Parallel random numbers: as easy as 1, 2, 3", SC 2011. The constants are theirs.
Block philox4x64(Block counter, Key key) noexcept {
  constexpr int kRounds = 10;
  for (int round = 0; round < kRounds; ++round) {
    const Wide first = Wide{0xD2E7470EE14C6C93} * counter[0], second = Wide{0xCA5A826395121157} * counter[2];
    counter = {high(second) ^ counter[1] ^ key[0], low(second), high(first) ^ counter[3] ^ key[1], low(first)};
    key[0] += 0x9E3779B97F4A7C15;
    key[1] += 0xBB67AE8584CAA73B;
  }
  return counter;
}

std::uint32_t bounded(std::uint64_t bits, std::uint32_t n) noexcept {
  return static_cast<std::uint32_t>(high(Wide{bits} * n));
}

std::uint64_t draw(std::uint64_t seed, const Moment& moment, Use use, std::uint32_t index) noexcept {
  return Draws(seed, moment, use)[index];
}

Draws::Draws(std::uint64_t seed, const Moment& moment, Use use) noexcept
    : first_{moment.step, moment.episode, moment.env, static_cast<std::uint64_t>(use) << 32}, key_{seed, kDomain} {}

std::uint64_t Draws::operator[](std::uint32_t index) noexcept {
  if (const std::uint32_t block = index / 4; block != block_) {
    bits_ = philox4x64({first_[0], first_[1], first_[2], first_[3] | block}, key_);
    block_ = block;
  }
  return bits_[index % 4];
}

void marks(std::uint64_t seed, const Moment& moment, std::span<std::uint8_t> out) {
  if (out.size() > kMarks) throw std::invalid_argument("a warehouse has at most 255 robots, one for each mark");
  std::array<std::uint8_t, kMarks> numbers{};
  std::iota(numbers.begin(), numbers.end(), std::uint8_t{1});
  // A mark lasts the whole episode.
  Draws choices(seed, {.env = moment.env, .episode = moment.episode, .step = 0}, Use::kMark);
  for (std::uint32_t robot = 0; robot < out.size(); ++robot) {  // Fisher-Yates shuffle, cut after the last robot
    const std::uint32_t chosen = robot + bounded(choices[robot], kMarks - robot);
    std::swap(numbers[robot], numbers[chosen]);
    out[robot] = numbers[robot];
  }
}

}  // namespace swarmops
