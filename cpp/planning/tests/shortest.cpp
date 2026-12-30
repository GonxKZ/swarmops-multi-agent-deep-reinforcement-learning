// Dijkstra and A* on the plane: the same ways, and fewer places opened.
#include "swarmops/planning/shortest.hpp"

#include <cstdint>
#include <string_view>

#include "check.hpp"
#include "drawing.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/planning/scene.hpp"

using namespace swarmops;
using namespace swarmops::planning;
using swarmops::test::check;

namespace {

void both_find_the_way_and_astar_opens_less() {
  const FloorPlan demo = swarmops::test::plan(swarmops::test::kDemoWidth, swarmops::test::kDemo);
  const Layout& box = demo.layout();
  const Robot robot{.cell = box.cell(0, 0), .heading = static_cast<unsigned>(Heading::kNorth)};
  const int goal = box.cell(4, 4);
  Shortest shortest;
  std::int64_t blind = 0, guided = 0;
  const auto one = shortest.find(demo, robot, goal, false, blind);
  const auto other = shortest.find(demo, robot, goal, true, guided);
  check(one && one->steps == 10, "four cells down, four to the right and two turns");
  check(other && other->steps == 10, "with a guide, the same");
  check(guided < blind, "and fewer places opened");
  check(guided >= 11, "but all those of the way");
}

void it_goes_around_the_shelves_with_a_load() {
  const FloorPlan floor = swarmops::test::plan(3, "....XG...");
  const Layout& box = floor.layout();
  Robot robot{.cell = box.cell(1, 0), .heading = static_cast<unsigned>(Heading::kEast)};
  std::int64_t opened = 0;
  Shortest shortest;
  const auto under = shortest.find(floor, robot, box.cell(1, 2), true, opened);
  check(under && under->steps == 2 && under->first == Action::kForward, "an empty robot passes under the shelf");
  robot.loaded = true;
  const auto around = shortest.find(floor, robot, box.cell(1, 2), true, opened);
  check(around && around->steps == 7 && around->first != Action::kForward, "a loaded one goes around it");
  const auto here = shortest.find(floor, robot, robot.cell, true, opened);
  check(here && here->steps == 0 && here->first == Action::kWait, "whoever is there waits");
}

void a_place_may_be_out_of_reach() {
  const FloorPlan floor = swarmops::test::plan(3, "X#G");
  std::int64_t opened = 0;
  const Robot robot{.cell = floor.layout().cell(0, 0)};
  check(!Shortest().find(floor, robot, floor.layout().cell(0, 2), true, opened), "there is no way through a wall");
  check(opened == 4, "it looks at the four headings of its cell and gives up");
}

}  // namespace

int main() {
  both_find_the_way_and_astar_opens_less();
  it_goes_around_the_shelves_with_a_load();
  a_place_may_be_out_of_reach();
  return swarmops::test::result();
}
