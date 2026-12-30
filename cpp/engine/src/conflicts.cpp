// Who enters the cell that it wants, in a time that only grows with the number of robots.
//
// Draw an arrow from each robot that wants to advance to whoever stands in the cell that it wants. No robot has more
// than one, so there are only two kinds of knot: lines, whose head wants a free cell or runs into somebody who stays,
// and rings. A line can have others behind it, at each of its robots, and so can a ring.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include "phases.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"

namespace swarmops::engine {

void settle(const Game& game, const Writer& row, std::span<const std::uint32_t> keys, Notes& notes) noexcept {
  const std::size_t robots = row.cells.size();
  const auto wants = [&](std::size_t robot) { return notes.wanted[robot] != kNone; };
  const auto ahead = [&](std::size_t robot) { return row.robot_at[notes.wanted[robot]]; };  // who stands there

  std::optional<std::uint64_t> drawn;  // one draw for all the ties of the step, and only if there is any
  const auto key = [&](std::size_t robot) -> std::uint64_t {
    if (game.rules.tie == Tie::kIndex) return robot;
    if (game.rules.tie == Tie::kGiven) return keys[robot];
    if (!drawn) drawn = draws(game, row, Use::kTie)[0];
    return mix(*drawn, robot);
  };
  Notes::PerRobot<std::uint16_t> line{};  // how many would advance if this one did, itself included
  const auto goes_first = [&](std::size_t one, std::size_t other) {
    if (line[one] != line[other]) return line[one] > line[other];
    const std::uint64_t mine = key(one), its = key(other);
    return mine != its ? mine < its : one < other;
  };

  // From the last of each line to its head: by the time that a robot compares itself with those that want the same
  // cell, it is known how many it has behind. `first` keeps the best one for each cell.
  const std::span<std::uint16_t> first = notes.cells;
  Notes::PerRobot<std::uint8_t> behind{};  // robots that want its cell and have not had their turn
  for (std::size_t robot = 0; robot < robots; ++robot)
    if (wants(robot) && ahead(robot) != kNone) ++behind[ahead(robot)];
  Notes::PerRobot<std::uint16_t> ready{};
  std::size_t left = 0;
  for (std::size_t robot = 0; robot < robots; ++robot) {
    if (!wants(robot)) continue;
    line[robot] = 1;
    if (behind[robot] == 0) ready[left++] = static_cast<std::uint16_t>(robot);
  }
  while (left > 0) {
    const std::uint16_t robot = ready[--left];
    std::uint16_t& best = first[notes.wanted[robot]];
    if (best == kNone || goes_first(robot, best)) best = robot;
    const std::uint16_t other = ahead(robot);
    if (other == kNone || !wants(other)) continue;
    line[other] = std::max(line[other], static_cast<std::uint16_t>(line[robot] + 1));
    if (--behind[other] == 0) ready[left++] = other;
  }

  // Whoever still has somebody behind goes round in a ring. Two would go through each other, so they stay; three or
  // more turn together.
  for (std::size_t robot = 0; robot < robots; ++robot) {
    if (!wants(robot) || behind[robot] == 0) continue;
    int length = 0;
    for (std::size_t other = robot; length == 0 || other != robot; other = ahead(other)) ++length;
    for (std::size_t other = robot; behind[other] != 0; other = ahead(other)) {
      behind[other] = 0;
      if (length == 2) {
        notes.events[other] |= event::kSwap;
      } else {
        notes.moves[other] = game.rules.following;
      }
    }
  }

  // Into each free cell goes its best robot; into the one that it leaves, the best of those that want it; and so on.
  for (std::size_t robot = 0; robot < robots; ++robot) {
    if (!wants(robot) || ahead(robot) != kNone || first[notes.wanted[robot]] != robot) continue;
    for (std::size_t next = robot; next != kNone; next = game.rules.following ? first[row.cells[next]] : kNone)
      notes.moves[next] = true;
  }
  for (std::size_t robot = 0; robot < robots; ++robot)
    if (wants(robot)) first[notes.wanted[robot]] = kNone;
}

}  // namespace swarmops::engine
