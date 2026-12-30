// The memory of a batch, in whole numbers. Every array goes on from one warehouse to the next, so NumPy and the other
// native modules read it as [E, ...] where it is, and a warehouse is one row of each. There is not a pointer in them:
// an order hangs from its shelf by its index.
#pragma once
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

#include "swarmops/engine/game.hpp"
#include "swarmops/grid.hpp"

namespace swarmops::engine {

inline constexpr std::uint32_t kNever = 0xFFFFFFFF;  // `since` of a shelf that nobody has asked for

// One warehouse. Whoever only looks takes a Reader, and the compiler does not let it change anything.
template <bool kReads>
struct Row {
  template <class T>
  using Item = std::conditional_t<kReads, const T, T>;
  template <class T>
  using Items = std::span<Item<T>>;

  const FloorPlan& floor;
  std::uint64_t number;  // the same in any batch
  Item<std::uint32_t>&episode, &clock;
  Item<std::uint32_t>& drawn;  // places of the sequence of requests already used; after the last one comes the first
  Item<std::uint32_t>&created, &delivered, &rejected, &pending;
  Items<std::uint16_t> cells, headings, loads, busy;  // [A]
  Items<std::int32_t> energy;                         // [A]
  Items<std::uint32_t> counters;                      // [A * kCounters]
  Items<std::uint16_t> shelf_cells;                   // [S] a carried shelf is where its robot is
  Items<std::uint32_t> since;                         // [S] step of its oldest order, or kNever
  Items<std::uint16_t> oldest, newest;                // [S] ends of its list of orders
  Items<std::uint32_t> born;                          // [Q] step in which each order appeared
  Items<std::uint16_t> next;                          // [Q] the order that follows, or the next place that is free
  Item<std::uint16_t>& vacant;                        // first of the places that are free
  Items<std::uint16_t> robot_at;                      // [cells]
  Items<std::uint16_t> shelf_at;                      // [cells] shelves on the floor: a carried one is not here
  Items<std::uint16_t> codes;                         // [cells] what a robot sees there
};
using Reader = Row<true>;
using Writer = Row<false>;

struct State {
  explicit State(const Game& game);  // room for every warehouse; none of them has started

  Reader read(const Game& game, int env) const;
  Writer write(const Game& game, int env);

  std::vector<std::uint32_t> episode, clock, drawn, created, delivered, rejected, pending;  // [E]
  std::vector<std::uint16_t> cells, headings, loads, busy;                                  // [E, A]
  std::vector<std::int32_t> energy;                                                         // [E, A]
  std::vector<std::uint32_t> counters;                                                      // [E, A, kCounters]
  std::vector<std::uint16_t> shelf_cells;                // [E, S] kNone after the last shelf of a map with fewer
  std::vector<std::uint32_t> since;                      // [E, S] and kNever
  std::vector<std::uint16_t> oldest, newest;             // [E, S]
  std::vector<std::uint32_t> born;                       // [E, Q]
  std::vector<std::uint16_t> next;                       // [E, Q]
  std::vector<std::uint16_t> vacant;                     // [E]
  std::vector<std::uint16_t> robot_at, shelf_at, codes;  // [E, cells of the layout]
};

// The orders of a warehouse, shelf and step in which each one appeared, the oldest first.
struct Order {
  std::uint32_t shelf = 0, born = 0;
};
std::vector<Order> orders(const Reader& row);

// 64 bits that sum up a warehouse, the same ones in any batch and in any other simulator.
std::uint64_t digest(const Layout& layout, const Reader& row) noexcept;

// Take one more value into a hash of 64 bits, with the constants of SplitMix64.
constexpr std::uint64_t mix(std::uint64_t state, std::uint64_t value) noexcept {
  state ^= value + 0x9E3779B97F4A7C15;
  state = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9;
  state = (state ^ (state >> 27)) * 0x94D049BB133111EB;
  return state ^ (state >> 31);
}

}  // namespace swarmops::engine
