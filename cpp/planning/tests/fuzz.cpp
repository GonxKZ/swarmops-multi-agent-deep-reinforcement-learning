// The first byte chooses a planner, and the others draw the warehouse and what happens in it.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <span>
#include <string>

#include "crowd.hpp"

using namespace swarmops::planning;

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
  if (size == 0) return 0;
  const std::span<const std::uint8_t> rest(data + 1, size - 1);
  const auto play = [rest](unsigned chosen) {
    switch (chosen) {
      case 0:
        return test::rehearse(Method::kPrioritized, rest);
      case 1:
        return test::rehearse(Method::kCooperative, rest);
      case 2:
        return test::rehearse(Method::kInheritance, rest);
      case 3:
        return test::rehearse(std::nullopt, rest);
      default:
        return test::compare_ways(rest);
    }
  };
  const std::string wrong = play(data[0] % 5U);
  if (wrong.empty()) return 0;
  std::fprintf(stderr, "%s\n", wrong.c_str());
  std::abort();
}
