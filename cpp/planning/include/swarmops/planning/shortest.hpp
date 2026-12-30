// The shortest way of one robot on a floor without the others, looked for from scratch: Dijkstra opens the places in
// order of distance, and A* those that point towards the goal first. Both find ways as short; A* opens fewer places.
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/planning/scene.hpp"
#include "swarmops/planning/search.hpp"

namespace swarmops::planning {

class Shortest {
 public:
  struct Found {
    int steps = 0;                 // turns included
    Action first = Action::kWait;  // of the way; waiting, for a robot that is already there
  };

  // Nothing when there is no way. `opened` grows with the places that have been opened. A loaded robot goes around the
  // places of the shelves, as in the tables of distances.
  std::optional<Found> find(const FloorPlan& plan, const Robot& robot, int goal, bool guided, std::int64_t& opened);

 private:
  struct Node {
    std::uint32_t search = 0;
    int steps = 0;
    Action first = Action::kWait;
    bool opened = false;
  };

  std::vector<Node> nodes_;  // [cells, headings]
  std::uint32_t searches_ = 0;
  Frontier frontier_;
};

}  // namespace swarmops::planning
