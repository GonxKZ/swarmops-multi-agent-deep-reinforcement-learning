// A floor plan keeps the cells in reading order, puts walls around them and rejects what is not a warehouse.
#include "swarmops/grid.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "drawing.hpp"

using namespace swarmops;
using test::check;

namespace {

void a_small_map_in_a_larger_box() {
  //  X.G
  //  .CX   in a box of 3 x 5 cells with a border of 2
  const std::vector<std::uint8_t> flags{cell::kStorage, 0, cell::kStation, 0, cell::kCharger, cell::kStorage};
  const Layout box{3, 5, 2};
  const FloorPlan plan(flags, 2, 3, box);
  check(static_cast<int>(plan.flags().size()) == box.cells(), "one flag per cell of the box, border included");

  bool walls = true;
  for (int c = 0; c < box.cells(); ++c) {
    const int row = box.row(c), column = box.column(c);
    const bool inside = row >= 0 && row < 2 && column >= 0 && column < 3;
    const auto place = static_cast<std::size_t>(row) * 3 + static_cast<std::size_t>(column);
    const auto expected = inside ? flags[place] : std::uint8_t{cell::kWall};
    walls = walls && plan.flags()[static_cast<std::size_t>(c)] == expected;
  }
  check(walls, "the cells of the map stay in place and everything else is a wall");

  const auto are = [&box](std::span<const std::uint16_t> cells, std::vector<int> expected) {
    return std::ranges::equal(cells, expected, {}, {}, [&box](int at) { return box.cell(at / 10, at % 10); });
  };
  check(are(plan.storage(), {0, 12}), "storage cells in reading order");
  check(are(plan.stations(), {2}) && are(plan.chargers(), {11}), "stations and chargers");
}

void rejects(const char* what, std::vector<std::uint8_t> flags, int height, int width, Layout box) {
  test::check_throws<std::invalid_argument>([&] { FloorPlan(flags, height, width, box); }, what);
}

void impossible_maps() {
  const std::uint8_t shelf = cell::kStorage, station = cell::kStation;
  rejects("no cells", {}, 0, 0, {1, 2, 1});
  rejects("fewer flags than cells", {shelf}, 1, 2, {1, 2, 1});
  rejects("a map that does not fit in the box", {shelf, station}, 1, 2, {1, 1, 1});
  rejects("a box without a border: a search would leave the array", {shelf, station}, 1, 2, {1, 2, 0});
  rejects("a mark that does not exist", {shelf, station, 16}, 1, 3, {1, 3, 1});
  rejects("two marks in one cell", {shelf, station, shelf | station}, 1, 3, {1, 3, 1});
  rejects("no storage cells", {0, station}, 1, 2, {1, 2, 1});
  rejects("no stations", {shelf, 0}, 1, 2, {1, 2, 1});
  rejects("256 x 256 cells: the last one would be called kNone", {shelf, station}, 1, 2, {254, 254, 1});
  const std::vector<std::uint8_t> pair{shelf, station};
  check(FloorPlan(pair, 1, 2, {253, 255, 1}).flags().size() == kNone, "255 x 257 cells still have a number each");
}

}  // namespace

int main() {
  a_small_map_in_a_larger_box();
  impossible_maps();
  return test::result();
}
