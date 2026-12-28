// Floor plans written as drawings, with the marks of swarmops/contracts/maps.py.
#pragma once
#include <cstdint>
#include <string_view>
#include <vector>

#include "swarmops/grid.hpp"

namespace swarmops::test {

inline std::uint8_t flag_of(char mark) {
  switch (mark) {
    case '#':
      return cell::kWall;
    case 'X':
      return cell::kStorage;
    case 'G':
      return cell::kStation;
    case 'C':
      return cell::kCharger;
    default:
      return 0;
  }
}

// Rows go one after another, all of the same width.
inline FloorPlan plan(int width, std::string_view marks) {
  std::vector<std::uint8_t> flags;
  flags.reserve(marks.size());
  for (const char mark : marks) flags.push_back(flag_of(mark));
  const int height = static_cast<int>(marks.size()) / width;
  return {flags, height, width, Layout{height, width, 1}};
}

inline constexpr std::string_view kDemo =
    ".........."
    ".XX....XX."
    ".XX....XX."
    ".........."
    "....GG....";
inline constexpr int kDemoWidth = 10;

}  // namespace swarmops::test
