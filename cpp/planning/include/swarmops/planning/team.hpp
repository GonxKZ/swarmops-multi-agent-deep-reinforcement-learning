// The planners of a batch of warehouses: what they remember of each one, and the threads that they share.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/planning/cooperative.hpp"
#include "swarmops/planning/inheritance.hpp"
#include "swarmops/planning/prioritized.hpp"
#include "swarmops/planning/scene.hpp"
#include "swarmops/planning/shortest.hpp"
#include "swarmops/pool.hpp"

namespace swarmops::planning {

enum class Method : std::uint8_t {
  kDijkstra,  // each robot on its own, by the shortest way
  kAstar,
  kPrioritized,
  kCooperative,
  kInheritance
};

struct Settings {
  Method method = Method::kCooperative;
  Cooperative::Settings cooperative{};
  bool inherits = true;  // without a plan, priority inheritance decides the step; otherwise nobody moves
  Prioritized::Settings prioritized{};
};

// Counts of the current episode.
struct Notes {
  std::int64_t failed = 0;     // plans of one robot that were not found
  std::int64_t inherited = 0;  // steps without a plan for everybody, which priority inheritance decided
  std::int64_t opened = 0;     // nodes
};

// The arrays of StateView and of Goals, one warehouse after another. `tasks` and `goals` may be missing.
struct Batch {
  std::span<const std::uint32_t> episode, step;  // [envs]
  Arrays robots;                                 // [envs, robots], and `codes`, [envs, cells]
};

class Team {
 public:
  struct Setup {
    std::vector<FloorPlan> maps;  // all in the same layout
    std::vector<int> map_of;      // [envs]
    int robots = 1;
    Rules rules{};
    Settings settings{};
    std::uint64_t seed = 0, first_env = 0;
    int threads = 1;
  };

  // Throws std::invalid_argument when something is out of its limits, like the other functions.
  explicit Team(Setup setup);

  int envs() const noexcept { return static_cast<int>(memories_.size()); }
  int robots() const noexcept { return robots_; }
  int cells() const noexcept { return floors_.front().plan.layout().cells(); }

  void forget(int env);  // everything about the episode of that warehouse
  void act(const Batch& now, std::span<std::uint8_t> actions);

  // Priority inheritance with the scores of somebody else, [envs, robots, kActions], instead of the distances.
  void choose(const Batch& now, std::span<const double> scores, std::span<std::uint8_t> actions);

  Notes notes(int env) const;

 private:
  struct Memory {
    bool empty = true;
    std::uint32_t episode = 0, step = 0;  // the last ones that it saw
    std::vector<std::uint8_t> marks;      // [robots]
    std::vector<std::uint16_t> loads;     // [robots]
    std::vector<std::uint32_t> since;     // [robots] step in which each one last lifted a shelf or put it down
    Itinerary plans;
    Notes notes;
  };
  struct Worker {  // what a thread needs to think
    explicit Worker(int cells) : scene(cells), inheritance(cells) {}

    Scene scene;
    Inheritance inheritance;
    Cooperative cooperative;
    Prioritized prioritized;
    Shortest shortest;
    std::vector<double> scores;
    std::vector<std::uint32_t> waited;
  };

  void check(const Batch& now) const;
  bool remember(int env, const Batch& now);  // false if it has already been asked about this step
  void decide(Worker& worker, int env, const Batch& now, std::span<const double> scores,
              std::span<std::uint8_t> actions);
  void inherit(Worker& worker, const Memory& memory, std::span<const double> scores, std::span<std::uint8_t> actions);

  std::vector<Floor> floors_;
  std::vector<int> floor_of_;
  int robots_;
  Rules rules_;
  Settings settings_;
  std::uint64_t seed_, first_env_;
  std::vector<Memory> memories_;
  std::vector<Worker> workers_;
  Pool pool_;
};

}  // namespace swarmops::planning
