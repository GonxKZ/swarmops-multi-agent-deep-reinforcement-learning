// Who gives way to whom, one step at a time: priority inheritance with backtracking (PIBT, Okumura et al., 2019),
// for robots that have to turn before they can leave.
#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/planning/scene.hpp"

namespace swarmops::planning {

inline constexpr int kActions = 5;

// Fills [robots * kActions], in the order of Action: minus the steps to the goal once the action is done.
void score_by_distance(const Scene& scene, std::span<double> scores);

class Inheritance {
 public:
  explicit Inheritance(int cells) : owner_(static_cast<std::size_t>(cells), kNobody) {}

  // Turns the scores of [robots * kActions] actions, the higher the better, into actions that nobody cancels. Minus
  // infinity stands for what a robot cannot do. `waited` says for how long each one has been after the same thing.
  //
  // The score of an action goes to the cell that it leads to: that of advancing, to the one ahead; that of a turn, to
  // the one on that side. A turn towards a cell that the robot cannot enter is a way of staying, like waiting or
  // lifting. The cell behind comes last. A robot that is pushed away looks first at how many turns each exit takes.
  void decide(const Scene& scene, std::span<const double> scores, std::span<const std::uint32_t> waited,
              std::span<std::uint8_t> actions);

 private:
  struct Way {
    int cell = 0;
    int turns = 0;  // before it can go there
    double score = 0;
    bool free = false;
  };
  struct Wish {
    std::array<Way, kActions> ways;  // from best to worst: its own cell and those around
    int count = 0;
    Action still = Action::kWait;  // what it does if it stays
  };
  struct Turn {
    int rank = 0;
    std::uint32_t waited = 0;
    std::uint8_t mark = 0;
    int robot = 0;
  };

  void weigh(const Scene& scene, int robot, std::span<const double> score);
  int rank(const Scene& scene, int robot) const;
  bool settle(const Scene& scene, int robot, int pusher);

  std::vector<Wish> wishes_;
  std::vector<Turn> order_;
  std::vector<int> next_;   // [robots] the cell that each one gets, or kNobody while it has none
  std::vector<int> owner_;  // [cells] the robot that gets each one
};

}  // namespace swarmops::planning
