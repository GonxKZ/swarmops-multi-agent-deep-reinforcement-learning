// Philox against the answers published with Random123, and what the rest of the project expects from a draw.
#include "swarmops/random.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <vector>

#include "check.hpp"

using namespace swarmops;
using test::check;

namespace {

constexpr std::uint64_t kOnes = ~std::uint64_t{0};

// Lines "philox4x64 10" of tests/kat_vectors, https://github.com/DEShawResearch/random123
void known_answers() {
  check(philox4x64({0, 0, 0, 0}, {0, 0}) ==
            Block{0x16554d9eca36314cU, 0xdb20fe9d672d0fdcU, 0xd7e772cee186176bU, 0x7e68b68aec7ba23bU},
        "a counter and a key of zeros");
  check(philox4x64({kOnes, kOnes, kOnes, kOnes}, {kOnes, kOnes}) ==
            Block{0x87b092c3013fe90bU, 0x438c3c67be8d0224U, 0x9cc7d7c69cd777b6U, 0xa09caebf594f0ba0U},
        "a counter and a key of ones");
  check(philox4x64({0x243f6a8885a308d3U, 0x13198a2e03707344U, 0xa4093822299f31d0U, 0x082efa98ec4e6c89U},
                   {0x452821e638d01377U, 0xbe5466cf34e90c6cU}) ==
            Block{0xa528f45403e61d95U, 0x38c72dbd566e9788U, 0xa5a1610e72fd18b5U, 0x57bd43b5e52b7fe6U},
        "the digits of pi");
}

void bounded_covers_its_range() {
  check(bounded(0, 7) == 0 && bounded(kOnes, 7) == 6, "the smallest and the largest draw");
  check(bounded(kOnes / 2, 2) == 0 && bounded(kOnes / 2 + 1, 2) == 1, "two halves of the same size");
  check(bounded(kOnes, 1) == 0 && bounded(kOnes, kOnes >> 32) == (kOnes >> 32) - 1, "one value, and all that fit");
}

void every_coordinate_counts() {
  const Moment moment{.env = 5, .episode = 6, .step = 7};
  const std::set<std::uint64_t> draws{
      draw(1, moment, Use::kTie, 0),
      draw(2, moment, Use::kTie, 0),
      draw(1, {.env = 4, .episode = 6, .step = 7}, Use::kTie, 0),
      draw(1, {.env = 5, .episode = 5, .step = 7}, Use::kTie, 0),
      draw(1, {.env = 5, .episode = 6, .step = 6}, Use::kTie, 0),
      draw(1, moment, Use::kFault, 0),
      draw(1, moment, Use::kTie, 1),
      draw(1, moment, Use::kTie, 4),
  };
  check(draws.size() == 8, "changing one coordinate has to change the draw");
}

// The layout that any other implementation has to repeat: the reference simulator does it with NumPy.
void where_each_coordinate_goes() {
  const Block block = philox4x64({7, 6, 5, std::uint64_t{6} << 32 | 2}, {1, 0x537761726D4F7073});
  bool same = true;
  for (std::uint32_t k = 0; k < 4; ++k)
    same = same && draw(1, {.env = 5, .episode = 6, .step = 7}, Use::kFault, 8 + k) == block[k];
  check(same, "counter {step, episode, warehouse, use and block of four}, key {seed, \"SwarmOps\"}");
}

void many_draws_are_the_same_as_one_by_one() {
  const Moment moment{.env = 5, .episode = 6, .step = 7};
  Draws draws(1, moment, Use::kSensor);
  bool same = true;
  for (const std::uint32_t index : {0U, 1U, 2U, 3U, 4U, 9U, 8U, 1U, 0xFFFFFFFFU, 0xFFFFFFFCU, 0U})
    same = same && draws[index] == draw(1, moment, Use::kSensor, index);
  check(same, "whatever the order in which somebody asks for them");
}

void marks_tell_robots_apart() {
  std::array<std::uint8_t, 255> all{};
  marks(3, {.env = 9, .episode = 2}, all);
  std::array<std::uint8_t, 255> sorted = all;
  std::ranges::sort(sorted);
  bool complete = true;
  for (std::size_t k = 0; k < sorted.size(); ++k) complete = complete && sorted[k] == k + 1;
  check(complete, "255 robots take the 255 numbers");

  std::array<std::uint8_t, 12> few{}, later{}, next{}, other{};
  marks(3, {.env = 9, .episode = 2}, few);
  check(std::ranges::equal(few, std::span(all).first(few.size())), "a mark does not depend on how many robots follow");
  marks(3, {.env = 9, .episode = 2, .step = 40}, later);
  check(few == later, "a mark lasts the whole episode");
  marks(3, {.env = 9, .episode = 3}, next);
  marks(3, {.env = 10, .episode = 2}, other);
  check(few != next && few != other, "another episode and another warehouse bring other marks");

  std::vector<std::uint8_t> crowd(256);
  test::check_throws<std::invalid_argument>([&] { marks(3, {}, crowd); }, "there are only 255 marks");
}

}  // namespace

int main() {
  known_answers();
  bounded_covers_its_range();
  every_coordinate_counts();
  where_each_coordinate_goes();
  many_draws_are_the_same_as_one_by_one();
  marks_tell_robots_apart();
  return test::result();
}
