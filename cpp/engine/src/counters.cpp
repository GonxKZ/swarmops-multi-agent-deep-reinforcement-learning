// The totals of each robot: every step counts in one column.
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "phases.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"

namespace swarmops::engine {

namespace {

// What can come out of a step. A robot has one of these events at most, whatever others go with it.
constexpr std::array kOutcomes{
    std::pair{event::kTurned, Counter::kTurned},     std::pair{event::kLifted, Counter::kToggled},
    std::pair{event::kStowed, Counter::kToggled},    std::pair{event::kHitWall, Counter::kHitWall},
    std::pair{event::kHitShelf, Counter::kHitShelf}, std::pair{event::kLostRace, Counter::kLostRace},
    std::pair{event::kSwap, Counter::kSwap},         std::pair{event::kQueued, Counter::kQueued},
    std::pair{event::kDepleted, Counter::kDepleted}, std::pair{event::kBusy, Counter::kBusy},
    std::pair{event::kDragged, Counter::kDragged},   std::pair{event::kMoved, Counter::kMovedEmpty},
};

constexpr std::uint32_t kAnyOutcome = [] {
  std::uint32_t events = 0;
  for (const auto& [bit, column] : kOutcomes) events |= bit;
  return events;
}();

constexpr std::array<Counter, 32> kColumn = [] {  // by the number of the bit
  std::array<Counter, 32> columns{};
  for (const auto& [bit, column] : kOutcomes) columns[static_cast<std::size_t>(std::countr_zero(bit))] = column;
  return columns;
}();

}  // namespace

void count(const Writer& row, const Notes& notes) noexcept {
  for (std::size_t robot = 0; robot < row.cells.size(); ++robot) {
    const std::uint32_t events = notes.events[robot], outcome = events & kAnyOutcome;
    Counter column = Counter::kWaited;
    if (outcome != 0) column = kColumn[static_cast<std::size_t>(std::countr_zero(outcome))];
    if (column == Counter::kMovedEmpty && row.loads[robot] != kNone) column = Counter::kMovedLoaded;
    const auto totals = row.counters.subspan(robot * kCounters, kCounters);
    ++totals[static_cast<std::size_t>(column)];
    if ((events & event::kDelivered) != 0) ++totals[static_cast<std::size_t>(Counter::kDelivered)];
  }
}

}  // namespace swarmops::engine
