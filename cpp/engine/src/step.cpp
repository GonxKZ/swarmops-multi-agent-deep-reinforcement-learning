// One step of one warehouse. The order of its phases is part of the rules: with the orders that come in before the
// deliveries, a shelf that waits at a station would serve one that nobody has waited for.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "phases.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"

namespace swarmops::engine {

namespace {

constexpr std::uint32_t kChanged = event::kMoved | event::kTurned | event::kLifted | event::kStowed;

// What each robot sets out to do. It does not obey while it is busy, broken down or out of energy. Says whether
// somebody wants to enter another cell.
bool listen(const Game& game, const Writer& row, std::span<const std::uint8_t> actions, Notes& notes) noexcept {
  const Rules& rules = game.rules;
  Draws faults = draws(game, row, Use::kFault);
  bool somebody = false;
  for (std::uint32_t robot = 0; robot < row.cells.size(); ++robot) {
    const bool loaded = row.loads[robot] != kNone;
    auto action = static_cast<Action>(actions[robot]);
    std::uint32_t events = 0;
    if (action > Action::kToggle) {
      action = Action::kWait;
      events = event::kInvalid;
    }
    if (rules.fault != 0 && row.busy[robot] == 0 && faults[robot] < rules.fault) {
      row.busy[robot] = static_cast<std::uint16_t>(rules.fault_steps);
      events |= event::kFault;
    }
    if (row.busy[robot] != 0) {
      --row.busy[robot];
      action = Action::kWait;
      events |= event::kBusy;
    } else if (action != Action::kWait && rules.energy.capacity > 0 &&
               row.energy[robot] < game.cost[loaded][static_cast<std::size_t>(action)]) {
      action = Action::kWait;
      events |= event::kDepleted;
    }

    notes.wanted[robot] = kNone;
    if (action == Action::kForward) {
      const auto heading = static_cast<Heading>(row.headings[robot]);
      const auto ahead = static_cast<std::uint16_t>(row.cells[robot] + game.layout.step(heading));
      if (row.floor.flags()[ahead] == cell::kWall) {
        events |= event::kHitWall;
      } else if (loaded && row.shelf_at[ahead] != kNone) {
        events |= event::kHitShelf;
      } else {
        notes.wanted[robot] = ahead;
        somebody = true;
      }
    }
    notes.tried[robot] = action;
    notes.events[robot] = events;
    notes.wait[robot] = 0;
    notes.from[robot] = row.cells[robot];
    notes.moves[robot] = false;
  }
  return somebody;
}

// Everybody at once: first they leave their cells and then they enter the new ones.
void move(const Game& game, const Writer& row, Notes& notes) noexcept {
  const std::size_t robots = row.cells.size();
  for (std::size_t robot = 0; robot < robots; ++robot)
    if (notes.moves[robot]) row.robot_at[row.cells[robot]] = kNone;
  for (std::size_t robot = 0; robot < robots; ++robot) {
    if (!notes.moves[robot]) continue;
    row.cells[robot] = notes.wanted[robot];
    row.robot_at[row.cells[robot]] = static_cast<std::uint16_t>(robot);
    if (row.loads[robot] != kNone) row.shelf_cells[row.loads[robot]] = row.cells[robot];
    notes.events[robot] |= event::kMoved;
  }
  // And whoever has stayed learns why, from who is now in the cell that it wanted.
  for (std::size_t robot = 0; robot < robots; ++robot) {
    if (notes.wanted[robot] == kNone || notes.moves[robot] || (notes.events[robot] & event::kSwap) != 0) continue;
    const std::uint16_t other = row.robot_at[notes.wanted[robot]];
    if (other != kNone && notes.moves[other]) {
      notes.events[robot] |= event::kLostRace;
    } else {
      const bool dragged = game.rules.following && other != kNone && notes.wanted[other] != kNone;
      notes.events[robot] |= dragged ? event::kDragged : event::kQueued;
    }
  }
}

// Lifts the shelf that it has underneath, or puts down its own where there is room for one. Under a loaded robot there
// is never another shelf: it could not have entered.
void toggle(const Game& game, const Writer& row, std::size_t robot, Notes& notes) noexcept {
  const std::uint16_t at = row.cells[robot];
  if (row.loads[robot] == kNone) {
    if (row.shelf_at[at] == kNone) return;
    row.loads[robot] = row.shelf_at[at];
    row.shelf_at[at] = kNone;
    notes.events[robot] |= event::kLifted;
  } else {
    if (row.floor.flags()[at] != cell::kStorage) return;
    row.shelf_at[at] = row.loads[robot];
    row.loads[robot] = kNone;
    notes.events[robot] |= event::kStowed;
  }
  row.busy[robot] = static_cast<std::uint16_t>(game.rules.lift_steps - 1);
}

// It pays for what it has done and not for what it was told: whoever could not advance has waited, but a lift that
// finds no shelf has gone up all the same.
void pay(const Game& game, const Writer& row, std::size_t robot, bool loaded, Notes& notes) noexcept {
  const Action tried = notes.tried[robot];
  const bool stopped = tried == Action::kForward && !notes.moves[robot];
  const Action done = stopped ? Action::kWait : tried;
  std::uint32_t* const totals = row.counters.subspan(robot * kCounters, kCounters).data();
  const std::int32_t spent = std::min(game.cost[loaded][static_cast<std::size_t>(done)], row.energy[robot]);
  row.energy[robot] -= spent;
  totals[static_cast<std::size_t>(Counter::kEnergySpent)] += static_cast<std::uint32_t>(spent);
  if (tried == Action::kWait && row.floor.flags()[row.cells[robot]] == cell::kCharger) {
    const std::int32_t gained = std::min(game.rules.energy.charge, game.rules.energy.capacity - row.energy[robot]);
    row.energy[robot] += gained;
    totals[static_cast<std::size_t>(Counter::kEnergyCharged)] += static_cast<std::uint32_t>(gained);
    notes.events[robot] |= event::kCharging;
  }
}

// Turn, lift, put down and pay.
void work(const Game& game, const Writer& row, Notes& notes) noexcept {
  for (std::size_t robot = 0; robot < row.cells.size(); ++robot) {
    const bool loaded = row.loads[robot] != kNone;
    const Action action = notes.tried[robot];
    if (action == Action::kLeft || action == Action::kRight) {
      row.headings[robot] = static_cast<std::uint16_t>((row.headings[robot] + (action == Action::kRight ? 1 : 3)) % 4);
      notes.events[robot] |= event::kTurned;
    } else if (action == Action::kToggle) {
      toggle(game, row, robot, notes);
    }
    if (game.rules.energy.capacity > 0) pay(game, row, robot, loaded, notes);
    if ((notes.events[robot] & kChanged) != 0) {
      paint(row, notes.from[robot]);
      paint(row, row.cells[robot]);
    }
  }
}

}  // namespace

void play(const Game& game, const Writer& row, std::span<const std::uint8_t> actions,
          std::span<const std::uint32_t> keys, Notes& notes) noexcept {
  if (listen(game, row, actions, notes)) {
    settle(game, row, keys, notes);
    move(game, row, notes);
  }
  work(game, row, notes);
  deliver(game, row, notes);
  if (game.rules.arrivals) receive(game, row, *game.rules.arrivals);
  ++row.clock;
  count(row, notes);
}

}  // namespace swarmops::engine
