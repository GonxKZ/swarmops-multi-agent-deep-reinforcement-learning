// Distances counted by hand on the drawing of the demo, and the tables built from them.
#include "swarmops/routes.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "drawing.hpp"

using namespace swarmops;
using test::check;

namespace {

constexpr Heading kEveryHeading[] = {Heading::kNorth, Heading::kEast, Heading::kSouth, Heading::kWest};

int at(const std::vector<std::uint16_t>& steps, int cell, Heading heading) {
  return steps[static_cast<std::size_t>(cell) * 4 + static_cast<std::size_t>(heading)];
}

void counted_by_hand() {
  const FloorPlan plan = test::plan(test::kDemoWidth, test::kDemo);
  const Layout& box = plan.layout();
  const int corner = box.cell(0, 0), beside = box.cell(0, 1), shelf = box.cell(1, 1), station = box.cell(4, 4);

  const auto to_corner = distances(plan, corner, {});
  check(at(to_corner, beside, Heading::kWest) == 1, "one step ahead");
  check(at(to_corner, beside, Heading::kNorth) == 2, "a turn to the left and a step");
  check(at(to_corner, beside, Heading::kSouth) == 2, "a turn to the right and a step");
  check(at(to_corner, beside, Heading::kEast) == 3, "two turns and a step");
  bool arrived = true;
  for (const Heading heading : kEveryHeading) arrived = arrived && at(to_corner, corner, heading) == 0;
  check(arrived, "the heading on arrival does not count");

  // Empty: down under the shelf below, a turn and along the last row. Loaded: around the block, in eight cells.
  check(at(distances(plan, station, {}), shelf, Heading::kSouth) == 7, "an empty robot passes under the shelves");
  check(at(distances(plan, station, {.loaded = true}), shelf, Heading::kWest) == 10, "a loaded one goes around them");
  check(at(distances(plan, shelf, {.loaded = true}), beside, Heading::kSouth) == 1,
        "and its goal may be a storage cell");
  const auto cells = distances(plan, station, {.loaded = true, .turns = false});
  bool same = true;
  for (const Heading heading : kEveryHeading) same = same && at(cells, shelf, heading) == 8;
  check(same, "without turns the result counts cells, whatever the heading");

  std::vector<std::uint8_t> resting(plan.flags().size(), 0);
  resting[static_cast<std::size_t>(box.cell(1, 2))] = 1;
  check(at(distances(plan, station, {.loaded = true}, resting), shelf, Heading::kSouth) == 7,
        "only the shelves at rest are in the way");
}

void no_way() {
  // The robot in the last column is walled in, and nobody walks into a wall.
  const FloorPlan plan = test::plan(5, "XG.#.");
  const Layout& box = plan.layout();
  const auto steps = distances(plan, box.cell(0, 2), {});
  check(at(steps, box.cell(0, 4), Heading::kWest) == kNone, "a robot walled in never arrives");
  check(at(steps, box.cell(0, 3), Heading::kWest) == kNone, "nobody stands on a wall");
  const auto to_wall = distances(plan, box.cell(0, 3), {});
  check(std::ranges::all_of(to_wall, [](std::uint16_t d) { return d == kNone; }), "a wall is not a goal");

  test::check_throws<std::invalid_argument>([&] { distances(plan, box.cells(), {}); }, "a goal outside the map");
  test::check_throws<std::invalid_argument>([&] { distances(plan, -1, {}); }, "a negative goal");
  const std::vector<std::uint8_t> short_list(3, 0);
  test::check_throws<std::invalid_argument>([&] { distances(plan, box.cell(0, 2), {.loaded = true}, short_list); },
                                            "one mark per cell says where the shelves rest");
}

// Staircases side by side, joined at alternate ends into one long way from corner to corner. Every cell costs a step
// and a turn, so the way is longer than 65,535.
void a_way_too_long_for_16_bits() {
  constexpr int kSide = 253;
  std::vector<std::uint8_t> flags;
  for (int row = 0; row < kSide; ++row)
    for (int column = 0; column < kSide; ++column)
      flags.push_back((column - row + kSide) % 3 == 2 ? cell::kWall : std::uint8_t{0});
  const auto mark = [&flags](int row, int column) -> std::uint8_t& {
    return flags[static_cast<std::size_t>(row) * kSide + static_cast<std::size_t>(column)];
  };
  bool top = true;
  for (int wall = 2 - kSide; wall < kSide; wall += 3, top = !top) {  // each wall is a diagonal, column - row == wall
    const int row = top ? std::max(0, -wall) : std::min(kSide, kSide - wall) - 1;
    mark(row, row + wall) = 0;
  }
  mark(kSide - 1, 0) = cell::kStation;
  mark(0, kSide - 1) = cell::kStorage;

  const FloorPlan plan(flags, kSide, kSide, {kSide, kSide, 1});
  const auto steps = distances(plan, plan.stations()[0], {});
  int longest = 0;
  for (const std::uint16_t d : steps) longest = d == kNone ? longest : std::max(longest, int{d});
  check(longest == kNone - 1, "distances go up to the last number that is not kNone");
  check(at(steps, plan.storage()[0], Heading::kNorth) == kNone, "and what is farther counts as out of reach");
}

void one_table_per_goal() {
  const FloorPlan plan = test::plan(test::kDemoWidth, test::kDemo);
  const Layout& box = plan.layout();
  for (const Walk walk : {Walk{}, Walk{.loaded = true}, Walk{.loaded = true, .turns = false}}) {
    const RouteTables tables(plan, walk);
    bool same = true;
    for (const auto goals : {plan.storage(), plan.stations(), plan.chargers()})
      for (const std::uint16_t goal : goals)
        same = same && std::ranges::equal(tables.to(goal), distances(plan, goal, walk));
    check(same, "a table is the distance to its goal");
    check(tables.to(box.cell(0, 0)).empty(), "an aisle cell is never a goal");
    check(tables.to(-1).empty() && tables.to(box.cells()).empty(), "nor is anything outside the map");
    const std::size_t numbers = 10 * static_cast<std::size_t>(box.cells()) * 4;
    check(tables.bytes() >= numbers * 2 && tables.bytes() < numbers * 2 + 1024, "eight shelves and two stations");
  }
}

}  // namespace

int main() {
  counted_by_hand();
  no_way();
  a_way_too_long_for_16_bits();
  one_table_per_goal();
  return test::result();
}
