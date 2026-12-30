// What each robot sees, what it can do and what has become of it.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include "phases.hpp"
#include "swarmops/engine/engine.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"

namespace swarmops::engine {

namespace {

// The part of an array that belongs to a warehouse.
template <class T>
std::span<T> part_of(std::span<T> array, int env, std::size_t size) {
  return array.subspan(static_cast<std::size_t>(env) * size, size);
}

// The codes around each robot, one row of the window after another.
void write_windows(const Game& game, const Reader& row, std::span<std::uint16_t> windows) noexcept {
  const auto side = static_cast<std::size_t>(2 * game.rules.sensor_range + 1);
  const auto stride = static_cast<std::size_t>(game.layout.stride());
  std::size_t at = 0;
  for (const std::uint16_t cell : row.cells) {
    const std::size_t corner = cell - side / 2 * (stride + 1);
    for (std::size_t line = 0; line < side; ++line, at += side)
      std::ranges::copy(row.codes.subspan(corner + line * stride, side), windows.subspan(at, side).begin());
  }
}

// A sensor may miss any cell but the one in the middle: a robot knows what it has underneath.
void miss_some(const Game& game, const Reader& row, std::span<std::uint16_t> windows) noexcept {
  const std::size_t around = windows.size() / row.cells.size();
  Draws misses = draws(game, row, Use::kSensor);
  for (std::size_t at = 0; at < windows.size(); ++at)
    if (at % around != around / 2 && misses[static_cast<std::uint32_t>(at)] < game.rules.dropout)
      windows[at] = cell::kUnseen;
}

// Bit k is set when action k would do something if nobody got in the way.
void write_allowed(const Game& game, const Reader& row, std::span<std::uint8_t> allowed) noexcept {
  const auto bit = [](Action action) { return 1U << static_cast<unsigned>(action); };
  for (std::size_t robot = 0; robot < row.cells.size(); ++robot) {
    unsigned works = bit(Action::kWait);
    if (row.busy[robot] == 0) {
      const std::uint16_t at = row.cells[robot];
      const auto ahead = static_cast<std::size_t>(at + game.layout.step(static_cast<Heading>(row.headings[robot])));
      const bool loaded = row.loads[robot] != kNone;
      works |= bit(Action::kLeft) | bit(Action::kRight);
      if (row.floor.flags()[ahead] != cell::kWall && (!loaded || row.shelf_at[ahead] == kNone))
        works |= bit(Action::kForward);
      if (loaded ? row.floor.flags()[at] == cell::kStorage : row.shelf_at[at] != kNone) works |= bit(Action::kToggle);
      for (const Action action : {Action::kForward, Action::kLeft, Action::kRight, Action::kToggle})
        if (game.rules.energy.capacity > 0 && row.energy[robot] < game.cost[loaded][static_cast<std::size_t>(action)])
          works &= ~bit(action);
    }
    allowed[robot] = static_cast<std::uint8_t>(works);
  }
}

constexpr std::array<std::size_t, 4> kRwareHeading{0, 3, 1, 2};  // RWARE counts up, down, left and right
constexpr std::size_t kPerCell = 7, kItself = 8;

// The seven numbers with which RWARE describes a cell, by the bits of its code that they depend on: a shelf, a request
// and a robot, and its heading. A cell without a robot counts as one that looks up.
constexpr auto kRwareCell = [] {
  std::array<std::array<float, kPerCell>, 32> cells{};
  for (std::size_t bits = 0; bits < cells.size(); ++bits) {
    cells[bits][0] = (bits & 4) != 0 ? 1.0F : 0.0F;
    cells[bits][1 + kRwareHeading[bits >> 3]] = 1.0F;
    cells[bits][5] = (bits & 1) != 0 ? 1.0F : 0.0F;
    cells[bits][6] = (bits & 2) != 0 ? 1.0F : 0.0F;
  }
  return cells;
}();
static_assert(cell::kRequested == cell::kShelf << 1 && cell::kRobot == cell::kShelf << 2);

constexpr std::size_t rware_bits(std::uint16_t code) noexcept {
  return (code / cell::kShelf & 7U) | (code >> cell::kHeadingShift & 3U) << 3;
}

// The vector of RWARE 2.0.0. It takes nothing from the sensor that fails, which RWARE does not have.
void write_rware(const Game& game, const Reader& row, std::span<float> vectors) noexcept {
  const auto side = static_cast<std::size_t>(2 * game.rules.sensor_range + 1);
  const auto stride = static_cast<std::size_t>(game.layout.stride());
  auto to = vectors.begin();
  for (std::size_t robot = 0; robot < row.cells.size(); ++robot) {
    const std::uint16_t at = row.cells[robot];
    std::array<float, kItself> itself{static_cast<float>(game.layout.column(at)),
                                      static_cast<float>(game.layout.row(at)), row.loads[robot] != kNone ? 1.0F : 0.0F};
    itself[3 + kRwareHeading[row.headings[robot]]] = 1.0F;
    itself[7] = row.floor.flags()[at] == cell::kStorage ? 0.0F : 1.0F;
    to = std::ranges::copy(itself, to).out;
    const std::size_t corner = at - side / 2 * (stride + 1);
    for (std::size_t line = 0; line < side; ++line)
      for (const std::uint16_t code : row.codes.subspan(corner + line * stride, side))
        to = std::ranges::copy(kRwareCell[rware_bits(code)], to).out;
  }
}

}  // namespace

void report(const Game& game, const Reader& row, const Notes& notes, const Outputs& out, int env) noexcept {
  const std::size_t robots = row.cells.size();
  const std::span<const std::uint32_t> events = std::span(notes.events).first(robots);
  if (!out.events.empty()) std::ranges::copy(events, part_of(out.events, env, robots).begin());
  if (!out.reward.empty())
    std::ranges::transform(events, part_of(out.reward, env, robots).begin(),
                           [](std::uint32_t had) { return (had & event::kDelivered) != 0 ? 1.0F : 0.0F; });
  if (!out.wait.empty()) std::ranges::copy(std::span(notes.wait).first(robots), part_of(out.wait, env, robots).begin());
  if (!out.truncated.empty())
    out.truncated[static_cast<std::size_t>(env)] = row.clock == static_cast<std::uint32_t>(game.rules.episode_steps);
}

void observe(const Game& game, const Reader& row, const Outputs& out, int env) noexcept {
  const std::size_t robots = row.cells.size();
  const auto side = static_cast<std::size_t>(2 * game.rules.sensor_range + 1);
  if (!out.window.empty()) {
    const std::span<std::uint16_t> windows = part_of(out.window, env, robots * side * side);
    write_windows(game, row, windows);
    if (game.rules.dropout != 0) miss_some(game, row, windows);
  }
  if (!out.allowed.empty()) write_allowed(game, row, part_of(out.allowed, env, robots));
  if (!out.rware.empty()) write_rware(game, row, part_of(out.rware, env, robots * (kItself + kPerCell * side * side)));
}

}  // namespace swarmops::engine
