#include "swarmops/planning/inheritance.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <tuple>

#include "swarmops/grid.hpp"

namespace swarmops::planning {

namespace {

constexpr double kNever = -std::numeric_limits<double>::infinity();

constexpr std::size_t at(int robot, Action action) noexcept {
  return static_cast<std::size_t>(robot) * kActions + static_cast<std::size_t>(action);
}

}  // namespace

void score_by_distance(const Scene& scene, std::span<double> scores) {
  int number = 0;
  for (const Robot& robot : scene.robots()) {
    const auto left = [&](int cell, unsigned heading) {
      return robot.left.empty() ? 0.0 : static_cast<double>(robot.left[place(cell, heading)]);
    };
    const int ahead = scene.ahead(robot.cell, robot.heading);
    const bool arrived = robot.left.empty() || robot.cell == robot.goal;
    scores[at(number, Action::kWait)] = arrived ? 0.0 : -1.0 - left(robot.cell, robot.heading);
    scores[at(number, Action::kForward)] = scene.enters(robot, ahead) ? -1.0 - left(ahead, robot.heading) : kNever;
    for (const Action side : {Action::kLeft, Action::kRight})
      scores[at(number, side)] = robot.turns ? -1.0 - left(robot.cell, turned(robot.heading, side)) : kNever;
    scores[at(number, Action::kToggle)] = robot.lifts ? 1.0 : kNever;
    ++number;
  }
}

void Inheritance::decide(const Scene& scene, std::span<const double> scores, std::span<const std::uint32_t> waited,
                         std::span<std::uint8_t> actions) {
  const std::span<const Robot> robots = scene.robots();
  const int count = static_cast<int>(robots.size());
  wishes_.resize(robots.size());
  next_.assign(robots.size(), kNobody);
  order_.clear();
  for (int robot = 0; robot < count; ++robot) {
    weigh(scene, robot, scores.subspan(at(robot, Action::kWait), kActions));
    order_.push_back({rank(scene, robot), waited[robot], robots[robot].mark, robot});
  }
  std::ranges::sort(order_, [](const Turn& a, const Turn& b) {
    return std::tuple(a.rank, b.waited, a.mark) < std::tuple(b.rank, a.waited, b.mark);
  });
  for (const Turn& turn : order_)
    if (next_[turn.robot] == kNobody) settle(scene, turn.robot, kNobody);

  for (int robot = 0; robot < count; ++robot) {
    const Robot& me = robots[robot];
    Action action = wishes_[robot].still;
    if (next_[robot] == scene.ahead(me.cell, me.heading)) {
      action = Action::kForward;
    } else if (next_[robot] == scene.ahead(me.cell, turned(me.heading, Action::kLeft))) {
      action = Action::kLeft;
    } else if (next_[robot] == scene.ahead(me.cell, turned(me.heading, Action::kRight))) {
      action = Action::kRight;
    } else if (next_[robot] != me.cell) {  // behind: whichever way round it prefers
      action = scores[at(robot, Action::kLeft)] >= scores[at(robot, Action::kRight)] ? Action::kLeft : Action::kRight;
    }
    actions[robot] = static_cast<std::uint8_t>(action);
  }

  hold_back(scene, actions);  // a robot that has to turn before it leaves makes those behind wait
  for (const int cell : next_) owner_[cell] = kNobody;
}

// What the robot would do in each of its cells, and how much it likes each one.
void Inheritance::weigh(const Scene& scene, int robot, std::span<const double> score) {
  const Robot& me = scene.robots()[robot];
  Wish& wish = wishes_[robot];
  wish.count = 0;
  wish.still = Action::kWait;
  const auto go = [&](int cell, int turns, double value) {  // of two as good, first the one with nobody on it
    const Way way{cell, turns, value, scene.standing(cell) == kNobody};
    int k = wish.count++;
    for (; k > 0; --k) {
      const Way& before = wish.ways[k - 1];
      if (before.score > way.score || (before.score == way.score && (before.free || !way.free))) break;
      wish.ways[k] = before;
    }
    wish.ways[k] = way;
  };
  const auto stay = [&](Action action) {
    if (score[static_cast<std::size_t>(action)] > score[static_cast<std::size_t>(wish.still)]) wish.still = action;
  };

  const bool leaves = me.stays == 0;
  const int ahead = scene.ahead(me.cell, me.heading);
  if (leaves && scene.enters(me, ahead)) go(ahead, 0, score[static_cast<std::size_t>(Action::kForward)]);
  stay(Action::kToggle);
  for (const Action side : {Action::kLeft, Action::kRight}) {
    if (!me.turns) continue;  // whatever they say of it
    const int beside = scene.ahead(me.cell, turned(me.heading, side));
    if (leaves && scene.enters(me, beside)) {
      go(beside, 1, score[static_cast<std::size_t>(side)]);
    } else {
      stay(side);
    }
  }
  go(me.cell, 0, score[static_cast<std::size_t>(wish.still)]);
  const int behind = scene.ahead(me.cell, (me.heading + 2) % kHeadings);
  if (leaves && me.turns && scene.enters(me, behind)) go(behind, 2, kNever);
}

// The lower, the earlier it chooses. Whoever wants to stay where it is has the least to lose by being pushed away.
int Inheritance::rank(const Scene& scene, int robot) const {
  const Robot& me = scene.robots()[robot];
  const Wish& wish = wishes_[robot];
  const bool remains = wish.ways[0].cell == me.cell;
  if (me.stays > 0 || (remains && wish.still == Action::kToggle)) return 0;
  if (remains && wish.still == Action::kWait) return 3;
  return me.loaded && scene.flag(me.cell) == cell::kStorage ? 1 : 2;  // between shelves there is only one way out
}

// Gives a cell to the robot, and pushes away whoever stands there. False when it does not leave its own.
bool Inheritance::settle(const Scene& scene, int robot, int pusher) {
  const std::span<const Robot> robots = scene.robots();
  const std::span<Way> ways = std::span(wishes_[robot].ways).first(static_cast<std::size_t>(wishes_[robot].count));
  // After a turn, the best way of all is often another turn. Whoever is pushed would spin and never let the other pass.
  if (pusher != kNobody) std::ranges::stable_sort(ways, {}, &Way::turns);
  for (const Way& way : ways) {
    const int cell = way.cell;
    if (owner_[cell] != kNobody || (pusher != kNobody && cell == robots[pusher].cell)) continue;
    owner_[cell] = robot;
    next_[robot] = cell;
    if (cell == robots[robot].cell) return false;
    const int there = scene.standing(cell);
    if (there == kNobody || next_[there] != kNobody || settle(scene, there, robot)) return true;
  }
  owner_[robots[robot].cell] = robot;
  next_[robot] = robots[robot].cell;
  return false;
}

}  // namespace swarmops::planning
