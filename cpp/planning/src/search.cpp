#include "swarmops/planning/search.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <vector>

#include "swarmops/grid.hpp"

namespace swarmops::planning {

namespace {

// The last one goes first when they are as good: straight on, then turning, then waiting.
constexpr Action kActionsToTry[] = {Action::kWait, Action::kRight, Action::kLeft, Action::kForward};

int urgency(Task task) noexcept {
  switch (task) {
    case Task::kCharge:  // it has the energy to arrive, and not much more
      return 0;
    case Task::kDeliver:
      return 1;
    case Task::kStow:
      return 2;
    case Task::kFetch:
      return 3;
    default:
      return 4;
  }
}

}  // namespace

void Frontier::push(int estimate, int node) {
  heap_.push_back({estimate, pushed_++, node});
  std::ranges::push_heap(heap_, later);
}

int Frontier::pop() {
  std::ranges::pop_heap(heap_, later);
  const int node = heap_.back().node;
  heap_.pop_back();
  return node;
}

void Reservations::clear(int steps, int cells, bool following) {
  cells_ = cells;
  following_ = following;
  who_.assign(static_cast<std::size_t>(steps + 1) * static_cast<std::size_t>(cells), 0);
}

void Reservations::stay(int robot, int cell, int first, int last) {
  for (int step = first; step <= last; ++step)
    who_[static_cast<std::size_t>(step) * static_cast<std::size_t>(cells_) + static_cast<std::size_t>(cell)] =
        static_cast<std::uint8_t>(robot + 1);
}

void Reservations::leave(int cell, int first, int last) { stay(kNobody, cell, first, last); }

bool Reservations::open(int robot, int cell, int first, int last) const noexcept {
  for (int step = first; step <= last; ++step)
    if (who(step, cell) != 0 && who(step, cell) != robot + 1) return false;
  return true;
}

bool Reservations::allows(int robot, int step, int from, int to) const noexcept {
  if (!open(robot, to, step + 1, step + 1)) return false;
  if (from == to) return true;
  if (!following_) return open(robot, to, step, step);
  const int there = who(step, to);
  return there == 0 || there != who(step + 1, from);
}

bool Search::find(const Scene& scene, const Reservations& table, int robot, const End& end, std::int64_t& budget,
                  std::vector<Action>& way) {
  const Robot& me = scene.robots()[static_cast<std::size_t>(robot)];
  const int cells = scene.cells();
  const auto index = [cells](int step, int cell, unsigned heading) {
    return (step * cells + cell) * static_cast<int>(kHeadings) + static_cast<int>(heading);
  };
  nodes_.resize(static_cast<std::size_t>(index(end.horizon + 1, 0, 0)));
  if (++searches_ == 0) {  // it has gone round: what was written 2^32 searches ago would look new
    for (Node& node : nodes_) node.search = 0;
    searches_ = 1;
  }
  frontier_.clear();
  const auto reach = [&](int step, int cell, unsigned heading, int cost, Action by) {
    const int left = me.left.empty() ? 0 : me.left[place(cell, heading)];
    if (left == kNone) return;
    Node& node = nodes_[static_cast<std::size_t>(index(step, cell, heading))];
    if (node.search == searches_ && node.cost <= cost) return;
    node = {searches_, cost, by, false};
    frontier_.push(cost + left, index(step, cell, heading));
  };

  const int start = std::min(me.stays, end.horizon);
  reach(start, me.cell, me.heading, 0, Action::kWait);
  while (!frontier_.empty()) {
    const int id = frontier_.pop();
    Node& node = nodes_[static_cast<std::size_t>(id)];
    if (node.opened) continue;
    if (budget == 0) return false;
    --budget;
    node.opened = true;
    const auto heading = static_cast<unsigned>(id) % kHeadings;
    const int cell = id / static_cast<int>(kHeadings) % cells, step = id / static_cast<int>(kHeadings) / cells;
    const bool home = me.goal == kNobody || cell == me.goal;

    const int until = std::min(end.horizon, step + end.rests);
    if (end.arrives ? home && table.open(robot, cell, step, until) : step == end.horizon) {
      way.assign(static_cast<std::size_t>(step), Action::kWait);
      int c = cell;
      unsigned h = heading;
      for (int t = step; t > start; --t) {
        const Action by = nodes_[static_cast<std::size_t>(index(t, c, h))].by;
        way[static_cast<std::size_t>(t - 1)] = by;
        if (by == Action::kForward) c -= scene.ahead(0, h);
        if (by == Action::kRight) h = turned(h, Action::kLeft);
        if (by == Action::kLeft) h = turned(h, Action::kRight);
      }
      return true;
    }
    if (step == end.horizon) continue;

    for (const Action action : kActionsToTry) {
      const bool turn = action == Action::kLeft || action == Action::kRight;
      if (turn && step == 0 && !me.turns) continue;
      const int to = action == Action::kForward ? scene.ahead(cell, heading) : cell;
      if (to != cell && !scene.enters(me, to)) continue;
      if (!table.allows(robot, step, cell, to)) continue;
      reach(step + 1, to, turned(heading, action), node.cost + (home && action == Action::kWait ? 0 : 1), action);
    }
  }
  return false;
}

void order_by_task(const Scene& scene, std::vector<int>& order) {
  const std::span<const Robot> robots = scene.robots();
  order.resize(robots.size());
  for (std::size_t k = 0; k < order.size(); ++k) order[k] = static_cast<int>(k);
  const auto key = [&](int robot) {
    const Robot& me = robots[static_cast<std::size_t>(robot)];
    const int left = me.left.empty() ? 0 : me.left[place(me.cell, me.heading)];
    return std::tuple(me.stays == 0, urgency(me.task), left, me.mark);
  };
  std::ranges::sort(order, {}, key);
}

}  // namespace swarmops::planning
