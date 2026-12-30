// A* in space, heading and time: a way for one robot among others that already have theirs.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/planning/scene.hpp"

namespace swarmops::planning {

// Nodes that wait to be opened. Of those as promising, the last one in is the first one out: a floor has many ways as
// good, and a search that follows one of them to its end opens far fewer nodes than one that keeps all side by side.
class Frontier {
 public:
  void clear() noexcept {
    heap_.clear();
    pushed_ = 0;
  }
  bool empty() const noexcept { return heap_.empty(); }
  void push(int estimate, int node);
  int pop();

 private:
  struct Entry {
    int estimate = 0;
    std::uint32_t order = 0;
    int node = 0;
  };
  static bool later(const Entry& a, const Entry& b) noexcept {
    return a.estimate != b.estimate ? a.estimate > b.estimate : a.order < b.order;
  }

  std::vector<Entry> heap_;
  std::uint32_t pushed_ = 0;
};

// Who is in each cell at each step of a plan. Step 0 is now.
class Reservations {
 public:
  void clear(int steps, int cells, bool following);
  void stay(int robot, int cell, int first, int last);  // both steps included
  void leave(int cell, int first, int last);
  bool open(int robot, int cell, int first, int last) const noexcept;  // to that robot, in all those steps

  // Whether nobody is in the way of a robot that goes from one cell to another between `step` and the next one, or
  // that stays. Two robots do not swap their cells either, and without `following` nobody enters a cell that another
  // one leaves in the same step.
  bool allows(int robot, int step, int from, int to) const noexcept;

 private:
  int who(int step, int cell) const noexcept {  // 0 is nobody
    return who_[static_cast<std::size_t>(step) * static_cast<std::size_t>(cells_) + static_cast<std::size_t>(cell)];
  }

  int cells_ = 0;
  bool following_ = true;
  std::vector<std::uint8_t> who_;  // [steps + 1, cells] number of the robot, plus one
};

// Where a plan ends: after so many steps, or as soon as the robot can stay at its goal for a while.
struct End {
  int horizon = 0;       // no plan is longer
  bool arrives = false;  // it ends at the goal, and a robot without a goal ends where nobody will disturb it
  int rests = 0;         // steps that it stays there; those beyond the horizon do not count
};

class Search {
 public:
  // The way that spends the fewest steps away from the goal. `way` gets one action per step, and is empty for a robot
  // that is already where it ends. False when there is no way or when `budget`, the nodes that may still be opened,
  // runs out.
  bool find(const Scene& scene, const Reservations& table, int robot, const End& end, std::int64_t& budget,
            std::vector<Action>& way);

 private:
  struct Node {
    std::uint32_t search = 0;  // the last one that reached it: what the others wrote does not count
    int cost = 0;
    Action by = Action::kWait;  // the action that leads to it
    bool opened = false;
  };

  std::vector<Node> nodes_;  // [horizon + 1, cells, headings]
  std::uint32_t searches_ = 0;
  Frontier frontier_;
};

// Whom to plan for first: whoever cannot leave its cell; then those that go to charge, deliver, put a shelf down, fetch
// one and nowhere; of two, the one that is nearer to its goal.
void order_by_task(const Scene& scene, std::vector<int>& order);

}  // namespace swarmops::planning
