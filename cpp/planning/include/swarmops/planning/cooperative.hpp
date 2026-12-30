// Windowed cooperative A* (Silver, 2005): in every step, each robot in its turn gets a way through the next few steps
// that keeps clear of the ways of those before it, and only its first action is used.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

#include "swarmops/planning/scene.hpp"
#include "swarmops/planning/search.hpp"

namespace swarmops::planning {

struct Effort {
  std::int64_t failed = 0;  // plans of one robot that were not found
  std::int64_t opened = 0;  // nodes
};

class Cooperative {
 public:
  struct Settings {
    int window = 10;               // steps
    int reserve = 3;               // steps that a cell can be kept for a robot that has no plan yet
    std::int64_t nodes = 100'000;  // that may be opened in one decision
  };

  // False when no order gives everybody a way, or when the nodes run out: then nothing is written.
  //
  // A robot that finds no way goes to the front and all begin again. That is not enough for robots that turn: one that
  // plans before its neighbour may take its cell before it has had time to turn and leave, and the same happens the
  // other way round. So, if no order works, nobody may enter the cell of a robot without a plan during the first step,
  // the first two, and so on.
  bool decide(const Scene& scene, const Settings& settings, std::span<std::uint8_t> actions, Effort& effort);

 private:
  int plan(const Scene& scene, const Settings& settings, int reserve, std::span<std::uint8_t> actions,
           std::int64_t& budget);

  Search search_;
  Reservations table_;
  std::vector<int> order_, turns_;
  std::vector<Action> way_;
};

}  // namespace swarmops::planning
