// Many warehouses that play at once. What it promises is in the `Simulator` of swarmops/contracts/simulation.py.
#pragma once
#include <atomic>
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/pool.hpp"
#include "swarmops/routes.hpp"

namespace swarmops::engine {

// Memory that the caller lends. An empty span is an array that nobody wants; V is the side of a window. The binding
// looks at the size of all that comes from Python, and the engine does not look again.
struct Outputs {
  std::span<std::uint16_t> window;  // [E, A, V, V]
  std::span<std::uint8_t> allowed;  // [E, A]
  std::span<std::uint32_t> events;  // [E, A]
  std::span<float> reward;          // [E, A]
  std::span<std::uint32_t> wait;    // [E, A]
  std::span<bool> truncated;        // [E]
  std::span<float> rware;           // [E, A, 8 + 7 * V * V]
};

struct Notes;  // what a worker writes down during a step

// Whoever plays a warehouse or looks at it takes the batch for itself in the meantime: a second thread that comes in
// gets a std::runtime_error, and nothing changes. A warehouse that does not exist is a std::out_of_range.
class Engine {
 public:
  Engine(Rules rules, const Batch& batch, std::vector<FloorPlan> maps);
  ~Engine();
  Engine(const Engine&) = delete;  // its threads know where it is
  Engine& operator=(const Engine&) = delete;

  const Game& game() const noexcept { return game_; }
  const State& state() const noexcept { return state_; }

  void reset(std::span<const bool> mask, const Outputs& out);  // without a mask, all of them
  void step(std::span<const std::uint8_t> actions, const Outputs& out);
  void restart(int env, std::uint32_t episode);
  void set_priority(std::span<const std::uint32_t> keys);

  std::vector<Order> orders(int env) const;
  std::uint64_t digest(int env) const;
  // [cells * 4]: with every shelf in its place, or with those that rest on the floor of a warehouse now.
  std::vector<std::uint16_t> distances(int map, int goal, Walk walk) const;
  std::vector<std::uint16_t> distances_now(int env, int goal, Walk walk) const;

  std::vector<std::uint32_t> snapshot(int env) const;
  // Throws std::invalid_argument, and changes nothing, unless the copy could be of this very warehouse.
  void restore(int env, std::span<const std::uint32_t> copy);

 private:
  class Turn;
  void require(int env) const;

  const Game game_;
  State state_;
  std::vector<std::uint8_t> started_;  // [E]
  std::vector<std::uint32_t> keys_;    // [E, A] who goes first when the priority is given
  std::vector<Notes> notes_;           // one per worker
  mutable std::atomic_flag taken_;
  Pool pool_;
};

}  // namespace swarmops::engine
