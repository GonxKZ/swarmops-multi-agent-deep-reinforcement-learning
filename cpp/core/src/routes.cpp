#include "swarmops/routes.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace swarmops {

namespace {

constexpr unsigned kHeadings = 4;

std::size_t state(int cell, unsigned heading) noexcept { return static_cast<std::size_t>(cell) * kHeadings + heading; }

}  // namespace

std::vector<std::uint16_t> distances(const FloorPlan& plan, int goal, Walk walk,
                                     std::span<const std::uint8_t> resting) {
  const Layout& layout = plan.layout();
  const std::span<const std::uint8_t> flags = plan.flags();
  if (goal < 0 || goal >= layout.cells()) throw std::invalid_argument("the goal is outside the map");
  if (!resting.empty() && resting.size() != flags.size())
    throw std::invalid_argument("resting needs one mark per cell of the layout");

  const auto wall = [flags](int cell) { return (flags[static_cast<std::size_t>(cell)] & cell::kWall) != 0; };
  const auto closed = [&](int cell) {  // to a robot that would only pass through
    const auto c = static_cast<std::size_t>(cell);
    return walk.loaded && cell != goal && (resting.empty() ? flags[c] == cell::kStorage : resting[c] != 0);
  };

  std::vector<std::uint16_t> steps(flags.size() * kHeadings, kNone);
  if (wall(goal)) return steps;
  std::vector<std::size_t> queue;
  queue.reserve(steps.size());
  const auto reach = [&](int cell, unsigned heading, std::uint16_t distance) {
    std::uint16_t& known = steps[state(cell, heading)];
    if (known != kNone) return;
    known = distance;
    queue.push_back(state(cell, heading));
  };

  for (unsigned heading = 0; heading < kHeadings; ++heading) reach(goal, heading, 0);
  for (std::size_t next = 0; next < queue.size(); ++next) {
    const int cell = static_cast<int>(queue[next] / kHeadings);
    const auto heading = static_cast<unsigned>(queue[next] % kHeadings);
    const auto distance = static_cast<std::uint16_t>(steps[queue[next]] + 1);
    if (distance == kNone) break;  // the queue is in order: everything left is as far or farther
    if (walk.turns) {
      reach(cell, (heading + 1) % kHeadings, distance);
      reach(cell, (heading + 3) % kHeadings, distance);
    }
    const int behind = cell - layout.step(static_cast<Heading>(heading));
    if (closed(cell) || wall(behind)) continue;
    if (walk.turns) {
      reach(behind, heading, distance);
    } else {
      for (unsigned any = 0; any < kHeadings; ++any) reach(behind, any, distance);
    }
  }
  return steps;
}

RouteTables::RouteTables(const FloorPlan& plan, Walk walk)
    : row_(plan.flags().size() * kHeadings), index_(plan.flags().size(), kNone) {
  const std::array goals{plan.storage(), plan.stations(), plan.chargers()};
  steps_.reserve(row_ * (plan.storage().size() + plan.stations().size() + plan.chargers().size()));
  std::uint16_t rows = 0;
  for (const std::span<const std::uint16_t> kind : goals) {
    for (const std::uint16_t goal : kind) {
      const std::vector<std::uint16_t> table = distances(plan, goal, walk);
      steps_.insert(steps_.end(), table.begin(), table.end());
      index_[goal] = rows++;
    }
  }
}

std::span<const std::uint16_t> RouteTables::to(int goal) const noexcept {
  if (goal < 0 || static_cast<std::size_t>(goal) >= index_.size()) return {};
  const std::uint16_t row = index_[static_cast<std::size_t>(goal)];
  if (row == kNone) return {};
  return std::span(steps_).subspan(row * row_, row_);
}

std::size_t RouteTables::bytes() const noexcept { return (index_.size() + steps_.size()) * sizeof(std::uint16_t); }

}  // namespace swarmops
