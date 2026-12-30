#include "swarmops/engine/state.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <tuple>
#include <vector>

#include "phases.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/random.hpp"

namespace swarmops::engine {

namespace {

// `all` is a State, constant or not, and so is what comes out.
template <bool kReads, class All>
Row<kReads> row_of(All& all, const Game& game, int env) {
  const auto at = static_cast<std::size_t>(env);
  const auto part = [at](auto& array, std::size_t size) { return std::span(array).subspan(at * size, size); };
  const std::uint64_t number = game.batch.first_env + at;
  const FloorPlan& floor = game.floor(number);
  const auto robots = static_cast<std::size_t>(game.rules.robots);
  const auto most = static_cast<std::size_t>(game.shelves);
  const auto places = static_cast<std::size_t>(game.rules.open_orders);
  const std::size_t shelves = floor.storage().size(), cells = floor.flags().size();
  return {
      .floor = floor,
      .number = number,
      .episode = all.episode[at],
      .clock = all.clock[at],
      .drawn = all.drawn[at],
      .created = all.created[at],
      .delivered = all.delivered[at],
      .rejected = all.rejected[at],
      .pending = all.pending[at],
      .cells = part(all.cells, robots),
      .headings = part(all.headings, robots),
      .loads = part(all.loads, robots),
      .busy = part(all.busy, robots),
      .energy = part(all.energy, robots),
      .counters = part(all.counters, robots * kCounters),
      .shelf_cells = part(all.shelf_cells, most).first(shelves),
      .since = part(all.since, most).first(shelves),
      .oldest = part(all.oldest, most).first(shelves),
      .newest = part(all.newest, most).first(shelves),
      .born = part(all.born, places),
      .next = part(all.next, places),
      .vacant = all.vacant[at],
      .robot_at = part(all.robot_at, cells),
      .shelf_at = part(all.shelf_at, cells),
      .codes = part(all.codes, cells),
  };
}

}  // namespace

State::State(const Game& game) {
  const auto envs = static_cast<std::size_t>(game.batch.envs);
  const std::size_t robots = envs * static_cast<std::size_t>(game.rules.robots);
  const std::size_t shelves = envs * static_cast<std::size_t>(game.shelves);
  const std::size_t places = envs * static_cast<std::size_t>(game.rules.open_orders);
  const std::size_t floor = envs * static_cast<std::size_t>(game.layout.cells());
  for (auto* array : {&episode, &clock, &drawn, &created, &delivered, &rejected, &pending}) array->assign(envs, 0);
  for (auto* array : {&cells, &headings, &loads, &busy}) array->assign(robots, 0);
  energy.assign(robots, 0);
  counters.assign(robots * kCounters, 0);
  for (auto* array : {&shelf_cells, &oldest, &newest}) array->assign(shelves, kNone);
  since.assign(shelves, kNever);
  born.assign(places, 0);
  next.assign(places, 0);
  vacant.assign(envs, 0);
  for (auto* array : {&robot_at, &shelf_at, &codes}) array->assign(floor, 0);
}

Reader State::read(const Game& game, int env) const { return row_of<true>(*this, game, env); }
Writer State::write(const Game& game, int env) { return row_of<false>(*this, game, env); }

// Every shelf in its place, and the robots wherever the draws of this episode put them.
void start(const Game& game, const Writer& row, std::uint32_t episode, Notes& notes) noexcept {
  row.episode = episode;
  row.clock = row.drawn = row.created = row.delivered = row.rejected = 0;
  std::ranges::fill(row.counters, 0U);
  clear_orders(row);
  std::ranges::fill(row.robot_at, kNone);
  std::ranges::fill(row.shelf_at, kNone);
  const std::span<const std::uint16_t> storage = row.floor.storage();
  for (std::size_t shelf = 0; shelf < storage.size(); ++shelf) {
    row.shelf_cells[shelf] = storage[shelf];
    row.shelf_at[storage[shelf]] = static_cast<std::uint16_t>(shelf);
  }

  // Fisher-Yates shuffle of the free cells that stops when every robot has its own.
  const std::vector<std::uint16_t>& free = game.free[row.number % game.maps.size()];
  std::ranges::copy(free, notes.cells.begin());
  Draws places = draws(game, row, Use::kStart), turns = draws(game, row, Use::kHeading);
  const auto choices = static_cast<std::uint32_t>(free.size());
  for (std::uint32_t robot = 0; robot < row.cells.size(); ++robot) {
    std::swap(notes.cells[robot], notes.cells[robot + bounded(places[robot], choices - robot)]);
    row.cells[robot] = notes.cells[robot];
    row.headings[robot] = static_cast<std::uint16_t>(bounded(turns[robot], 4));
    row.loads[robot] = kNone;
    row.busy[robot] = 0;
    row.energy[robot] = game.rules.energy.capacity;
    row.robot_at[row.cells[robot]] = static_cast<std::uint16_t>(robot);
  }
  std::fill_n(notes.cells.begin(), free.size(), kNone);

  for (std::size_t id = 0; id < row.codes.size(); ++id) paint(row, static_cast<std::uint16_t>(id));
  if (!game.rules.arrivals) open_first_orders(game, row);
}

std::vector<Order> orders(const Reader& row) {
  std::vector<Order> list;
  list.reserve(row.pending);
  for (std::uint32_t shelf = 0; shelf < row.oldest.size(); ++shelf)
    for (std::uint16_t place = row.oldest[shelf]; place != kNone; place = row.next[place])
      list.push_back({.shelf = shelf, .born = row.born[place]});
  std::ranges::sort(list, {}, [](const Order& order) { return std::tuple(order.born, order.shelf); });
  return list;
}

std::uint64_t digest(const Layout& layout, const Reader& row) noexcept {
  // Row and column, because the number of a cell depends on the size of the other maps of the batch.
  const auto place = [&layout](std::uint16_t id) {
    return static_cast<std::uint64_t>(layout.row(id)) << 16 | static_cast<std::uint64_t>(layout.column(id));
  };
  std::uint64_t value = mix(0, row.clock);
  for (std::size_t robot = 0; robot < row.cells.size(); ++robot) {
    const std::uint64_t load = row.loads[robot] == kNone ? 0 : row.loads[robot] + 1U;
    value = mix(value, place(row.cells[robot]) | std::uint64_t{row.headings[robot]} << 32 | load << 40);
    value = mix(value, static_cast<std::uint64_t>(row.energy[robot]) | std::uint64_t{row.busy[robot]} << 32);
  }
  for (std::size_t shelf = 0; shelf < row.shelf_cells.size(); ++shelf) {
    std::uint64_t many = 0;
    for (std::uint16_t at = row.oldest[shelf]; at != kNone; at = row.next[at]) ++many;
    value = mix(value, place(row.shelf_cells[shelf]) | many << 32);
    for (std::uint16_t at = row.oldest[shelf]; at != kNone; at = row.next[at])
      value = mix(value, std::uint64_t{1} + row.born[at]);
  }
  value = mix(value, row.created | std::uint64_t{row.delivered} << 32);
  value = mix(value, row.rejected | std::uint64_t{row.pending} << 32);
  return mix(value, row.drawn);
}

}  // namespace swarmops::engine
