// The only definition of distance: the engine, the planners, the guide, the potential and the detector use it.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/grid.hpp"

namespace swarmops {

struct Walk {
  bool loaded = false;  // a loaded robot starts and ends under a shelf, but does not cross the others
  bool turns = true;    // count turns as steps; without them the result counts cells
};

// Breadth-first search backwards from `goal`: steps from every cell and heading, [layout.cells() * 4]. It gives kNone
// when there is no way, and also when the way is so long that 16 bits cannot say it.
// `resting` marks the cells with a shelf on the floor, [layout.cells()]; when it is empty, every storage cell counts.
std::vector<std::uint16_t> distances(const FloorPlan& plan, int goal, Walk walk,
                                     std::span<const std::uint8_t> resting = {});

// Every table that a map needs, computed once: goals are storage cells, stations and chargers.
class RouteTables {
 public:
  RouteTables(const FloorPlan& plan, Walk walk);

  // [cells * 4] for that goal; an empty span when the cell is never a goal.
  std::span<const std::uint16_t> to(int goal) const noexcept;
  std::size_t bytes() const noexcept;

 private:
  std::size_t row_ = 0;               // cells * 4
  std::vector<std::uint16_t> index_;  // [cells] row of the table, or kNone
  std::vector<std::uint16_t> steps_;  // [goals * row_]
};

}  // namespace swarmops
