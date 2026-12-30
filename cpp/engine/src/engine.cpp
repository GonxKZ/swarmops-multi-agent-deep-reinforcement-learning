#include "swarmops/engine/engine.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "phases.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"
#include "swarmops/pool.hpp"
#include "swarmops/routes.hpp"

namespace swarmops::engine {

// The batch belongs to one thread at a time. A second one does not wait: what it would find is not what it expects.
class Engine::Turn {
 public:
  explicit Turn(std::atomic_flag& taken) : taken_(taken) {
    if (taken_.test_and_set(std::memory_order_acquire))
      throw std::runtime_error("another thread is using these warehouses");
  }
  ~Turn() { taken_.clear(std::memory_order_release); }
  Turn(const Turn&) = delete;
  Turn& operator=(const Turn&) = delete;

 private:
  std::atomic_flag& taken_;
};

namespace {

void require_goal(const Layout& layout, int goal) {
  const int row = layout.row(goal), column = layout.column(goal);
  if (row < 0 || row >= layout.height || column < 0 || column >= layout.width)
    throw std::invalid_argument("cell " + std::to_string(goal) + " is not on the map");
}

}  // namespace

Notes::Notes(const Game& game) : cells(static_cast<std::size_t>(game.layout.cells()), kNone) {}

Engine::Engine(Rules rules, const Batch& batch, std::vector<FloorPlan> maps)
    : game_(std::move(rules), batch, std::move(maps)),
      state_(game_),
      started_(static_cast<std::size_t>(batch.envs), 0),
      keys_(state_.cells.size(), 0),
      pool_(batch.threads) {
  notes_.reserve(static_cast<std::size_t>(pool_.size()));
  for (int worker = 0; worker < pool_.size(); ++worker) notes_.emplace_back(game_);
  // There is something to look at from the beginning, although nobody can play it before `reset`.
  pool_.split(batch.envs, [this](int first, int last, int worker) {
    for (int env = first; env < last; ++env)
      start(game_, state_.write(game_, env), 0, notes_[static_cast<std::size_t>(worker)]);
  });
}

Engine::~Engine() = default;

void Engine::reset(std::span<const bool> mask, const Outputs& out) {
  const Turn turn(taken_);
  const auto chosen = [mask](std::size_t env) { return mask.empty() || mask[env]; };
  for (std::size_t env = 0; env < started_.size(); ++env) {
    if (started_[env] == 0 && !chosen(env))
      throw std::runtime_error("the first `reset` cannot leave out any warehouse");
    if (started_[env] != 0 && chosen(env) && state_.episode[env] == UINT32_MAX)
      throw std::invalid_argument("there is no episode after number " + std::to_string(UINT32_MAX));
  }
  pool_.split(game_.batch.envs, [&](int first, int last, int worker) {
    for (int env = first; env < last; ++env) {
      const auto at = static_cast<std::size_t>(env);
      if (chosen(at)) {
        const std::uint32_t episode = started_[at] == 0 ? 0 : state_.episode[at] + 1;
        start(game_, state_.write(game_, env), episode, notes_[static_cast<std::size_t>(worker)]);
        started_[at] = 1;
      }
      observe(game_, state_.read(game_, env), out, env);
    }
  });
}

void Engine::step(std::span<const std::uint8_t> actions, const Outputs& out) {
  const Turn turn(taken_);
  for (std::size_t env = 0; env < started_.size(); ++env) {
    if (started_[env] == 0)
      throw std::runtime_error("warehouse " + std::to_string(env) + " has not started: call `reset`");
    if (state_.clock[env] == static_cast<std::uint32_t>(game_.rules.episode_steps))
      throw std::runtime_error("the episode of warehouse " + std::to_string(env) + " is over: call `reset`");
  }
  const auto robots = static_cast<std::size_t>(game_.rules.robots);
  pool_.split(game_.batch.envs, [&](int first, int last, int worker) {
    Notes& notes = notes_[static_cast<std::size_t>(worker)];
    for (int env = first; env < last; ++env) {
      const std::size_t at = static_cast<std::size_t>(env) * robots;
      play(game_, state_.write(game_, env), actions.subspan(at, robots), std::span(keys_).subspan(at, robots), notes);
      const Reader now = state_.read(game_, env);
      report(game_, now, notes, out, env);
      observe(game_, now, out, env);
    }
  });
}

void Engine::restart(int env, std::uint32_t episode) {
  require(env);
  const Turn turn(taken_);
  start(game_, state_.write(game_, env), episode, notes_.front());
  started_[static_cast<std::size_t>(env)] = 1;
}

void Engine::set_priority(std::span<const std::uint32_t> keys) {
  if (game_.rules.tie != Tie::kGiven)
    throw std::invalid_argument("nobody would read these keys: the rules do not say that the priority is given");
  if (keys.size() != keys_.size()) throw std::invalid_argument("it takes one key for each robot");
  const Turn turn(taken_);
  keys_.assign(keys.begin(), keys.end());
}

std::vector<Order> Engine::orders(int env) const {
  require(env);
  const Turn turn(taken_);
  return engine::orders(state_.read(game_, env));
}

std::uint64_t Engine::digest(int env) const {
  require(env);
  const Turn turn(taken_);
  return engine::digest(game_.layout, state_.read(game_, env));
}

std::vector<std::uint16_t> Engine::distances(int map, int goal, Walk walk) const {
  require_goal(game_.layout, goal);
  if (map < 0 || map >= std::ssize(game_.maps)) throw std::out_of_range("there is no map " + std::to_string(map));
  return swarmops::distances(game_.maps[static_cast<std::size_t>(map)], goal, walk);
}

std::vector<std::uint16_t> Engine::distances_now(int env, int goal, Walk walk) const {
  require_goal(game_.layout, goal);
  require(env);
  const Turn turn(taken_);
  const Reader row = state_.read(game_, env);
  std::vector<std::uint8_t> resting(row.shelf_at.size());
  for (std::size_t id = 0; id < resting.size(); ++id) resting[id] = row.shelf_at[id] != kNone ? 1 : 0;
  return swarmops::distances(row.floor, goal, walk, resting);
}

std::vector<std::uint32_t> Engine::snapshot(int env) const {
  require(env);
  const Turn turn(taken_);
  return save(game_, state_.read(game_, env));
}

void Engine::restore(int env, std::span<const std::uint32_t> copy) {
  require(env);
  const Turn turn(taken_);
  load(game_, state_.write(game_, env), copy);
  started_[static_cast<std::size_t>(env)] = 1;
}

void Engine::require(int env) const {
  if (env < 0 || env >= game_.batch.envs)
    throw std::out_of_range("there is no warehouse " + std::to_string(env) + " in a batch of " +
                            std::to_string(game_.batch.envs));
}

}  // namespace swarmops::engine
