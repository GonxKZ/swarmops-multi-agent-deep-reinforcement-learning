// The orders of a warehouse: how they come in, where they wait and how they are served.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>

#include "phases.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"

namespace swarmops::engine {

void clear_orders(const Writer& row) noexcept {
  row.pending = 0;
  std::ranges::fill(row.since, kNever);
  std::ranges::fill(row.oldest, kNone);
  std::ranges::fill(row.newest, kNone);
  std::iota(row.next.begin(), row.next.end(), std::uint16_t{1});  // every place is free, one after another
  row.next.back() = kNone;
  row.vacant = 0;
}

void open(const Writer& row, std::uint16_t shelf, std::uint32_t born) noexcept {
  const std::uint16_t place = row.vacant;
  row.vacant = row.next[place];
  row.next[place] = kNone;
  row.born[place] = born;
  if (row.oldest[shelf] == kNone) {
    row.oldest[shelf] = place;
    row.since[shelf] = born;
  } else {
    row.next[row.newest[shelf]] = place;
  }
  row.newest[shelf] = place;
  ++row.pending;
  ++row.created;
  paint(row, row.shelf_cells[shelf]);
}

namespace {

// Takes the oldest order of a shelf away, and says when it appeared.
std::uint32_t serve(const Writer& row, std::uint16_t shelf) noexcept {
  const std::uint16_t place = row.oldest[shelf], following = row.next[place];
  row.next[place] = row.vacant;
  row.vacant = place;
  row.oldest[shelf] = following;
  row.since[shelf] = following == kNone ? kNever : row.born[following];
  --row.pending;
  ++row.delivered;
  paint(row, row.shelf_cells[shelf]);
  return row.born[place];
}

// The next shelf of the sequence of the episode, without those that nobody can ask for now. There is always one left:
// a closed loop has more shelves than orders, counting those that the robots may carry.
std::uint16_t next_request(const Game& game, const Writer& row, Draws& sequence) noexcept {
  const auto shelves = static_cast<std::uint32_t>(row.shelf_cells.size());
  while (true) {
    const auto shelf = static_cast<std::uint16_t>(bounded(sequence[row.drawn++], shelves));
    const bool lifted = row.shelf_at[row.shelf_cells[shelf]] != shelf;
    if (row.oldest[shelf] == kNone && (game.rules.reissue_lifted || !lifted)) return shelf;
  }
}

}  // namespace

void open_first_orders(const Game& game, const Writer& row) noexcept {
  Draws sequence = draws(game, row, Use::kRequest);
  for (int order = 0; order < game.rules.open_orders; ++order) open(row, next_request(game, row, sequence), 0);
}

// Each station, in reading order, takes the oldest order of the shelf that it has in front.
void deliver(const Game& game, const Writer& row, Notes& notes) noexcept {
  Draws sequence = draws(game, row, Use::kRequest);
  for (const std::uint16_t station : row.floor.stations()) {
    const std::uint16_t robot = row.robot_at[station];
    if (robot == kNone || row.busy[robot] != 0) continue;
    const std::uint16_t shelf = row.loads[robot];
    if (shelf == kNone || row.oldest[shelf] == kNone) continue;
    // The next request is drawn while the shelf still has its order, so that it is not asked for again at once.
    const std::uint16_t request = game.rules.arrivals ? kNone : next_request(game, row, sequence);
    notes.wait[robot] = row.clock + 1 - serve(row, shelf);
    notes.events[robot] |= event::kDelivered;
    row.busy[robot] = static_cast<std::uint16_t>(game.rules.service_steps);
    if (request != kNone) open(row, request, row.clock + 1);
  }
}

// What comes in depends on the step and never on the robots. An order that finds the list full is lost, and counted.
void receive(const Game& game, const Writer& row, std::span<const std::uint64_t> thresholds) noexcept {
  const std::uint64_t many = draws(game, row, Use::kArrivals)[0];
  Draws which = draws(game, row, Use::kShelf);
  const auto shelves = static_cast<std::uint32_t>(row.shelf_cells.size());
  for (std::uint32_t order = 0; order < thresholds.size() && many >= thresholds[order]; ++order) {
    if (row.vacant == kNone) {
      ++row.created;
      ++row.rejected;
    } else {
      open(row, static_cast<std::uint16_t>(bounded(which[order], shelves)), row.clock + 1);
    }
  }
}

}  // namespace swarmops::engine
