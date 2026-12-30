// The parts of a step, one file for each. A part takes the warehouse as the one before it left it.
#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"

namespace swarmops::engine {

// Each worker has its own, in cache lines where nobody else writes.
struct alignas(64) Notes {
  explicit Notes(const Game& game);

  template <class T>
  using PerRobot = std::array<T, kMostRobots>;

  PerRobot<Action> tried{};  // what each robot sets out to do, once it is known who obeys
  PerRobot<std::uint32_t> events{};
  PerRobot<std::uint32_t> wait{};    // steps that the order it delivers had waited
  PerRobot<std::uint16_t> from{};    // cell before the step
  PerRobot<std::uint16_t> wanted{};  // cell that it wants to enter, or kNone
  PerRobot<bool> moves{};
  std::vector<std::uint16_t> cells;  // [cells] at hand for whoever needs a number per cell; it goes back to kNone
};

void start(const Game& game, const Writer& row, std::uint32_t episode, Notes& notes) noexcept;
void play(const Game& game, const Writer& row, std::span<const std::uint8_t> actions,
          std::span<const std::uint32_t> keys, Notes& notes) noexcept;

// Decides who enters the cell that it wants: it fills `moves`, and gives kSwap to those who stand face to face.
void settle(const Game& game, const Writer& row, std::span<const std::uint32_t> keys, Notes& notes) noexcept;
void clear_orders(const Writer& row) noexcept;
// Puts an order at the end of the list of its shelf. Whoever calls knows that there is room for it.
void open(const Writer& row, std::uint16_t shelf, std::uint32_t born) noexcept;
void open_first_orders(const Game& game, const Writer& row) noexcept;
void deliver(const Game& game, const Writer& row, Notes& notes) noexcept;
void receive(const Game& game, const Writer& row, std::span<const std::uint64_t> thresholds) noexcept;
void count(const Writer& row, const Notes& notes) noexcept;

void report(const Game& game, const Reader& row, const Notes& notes, const Outputs& out, int env) noexcept;
void observe(const Game& game, const Reader& row, const Outputs& out, int env) noexcept;

std::vector<std::uint32_t> save(const Game& game, const Reader& row);
void load(const Game& game, const Writer& row, std::span<const std::uint32_t> copy);

// The draws of one use at this moment of this warehouse.
template <bool kReads>
Draws draws(const Game& game, const Row<kReads>& row, Use use) noexcept {
  const bool demand = use == Use::kRequest || use == Use::kArrivals || use == Use::kShelf;
  // The n-th request of an episode does not depend on when it is needed, so every controller is asked for the same.
  const std::uint64_t step = use == Use::kRequest ? 0 : row.clock;
  return {demand ? game.batch.demand_seed : game.batch.seed,
          {.env = row.number, .episode = row.episode, .step = step},
          use};
}

// Writes again what there is in a cell: its mark, its shelf and its robot.
inline void paint(const Writer& row, std::uint16_t cell) noexcept {
  unsigned code = row.floor.flags()[cell];
  std::uint16_t shelf = row.shelf_at[cell];
  if (const std::uint16_t robot = row.robot_at[cell]; robot != kNone) {
    code |= cell::kRobot | unsigned{row.headings[robot]} << cell::kHeadingShift;
    if (row.loads[robot] != kNone) {
      code |= cell::kLoaded;
      shelf = row.loads[robot];
    }
  }
  if (shelf != kNone) code |= row.since[shelf] == kNever ? cell::kShelf : cell::kShelf | cell::kRequested;
  row.codes[cell] = static_cast<std::uint16_t>(code);
}

}  // namespace swarmops::engine
