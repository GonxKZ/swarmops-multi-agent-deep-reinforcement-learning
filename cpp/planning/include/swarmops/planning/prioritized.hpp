// Classical prioritized planning (Erdmann and Lozano-Perez, 1987): the robots plan one after another, each all the way
// to its goal, and those that come later keep clear of the ways of the first ones.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/planning/cooperative.hpp"
#include "swarmops/planning/scene.hpp"
#include "swarmops/planning/search.hpp"

namespace swarmops::planning {

// The plans of a warehouse, which last until something is not as they said.
struct Itinerary {
  struct Leg {
    Robot start;              // as it was when it planned
    bool ends = false;        // after its last action it will have another goal; if not, it waits there
    std::vector<Action> way;  // empty for a robot that found none
  };

  void forget() noexcept { legs.clear(); }

  std::uint32_t made = 0;  // step
  std::vector<Leg> legs;   // [robots]; empty while there is no plan
};

class Prioritized {
 public:
  struct Settings {
    int horizon = 256;             // steps that a plan may last
    std::int64_t nodes = 100'000;  // that may be opened in one decision
  };

  // Follows the plans, and makes them again when a goal changes, when a robot is not where its plan says or when one of
  // them is over. A robot without a way waits where it is, in front of whoever had planned to pass.
  void decide(const Scene& scene, const Settings& settings, std::uint32_t step, Itinerary& plans,
              std::span<std::uint8_t> actions, Effort& effort);

 private:
  void plan(const Scene& scene, const Settings& settings, Itinerary& plans, Effort& effort);

  Search search_;
  Reservations table_;
  std::vector<int> order_;
};

}  // namespace swarmops::planning
