// One warehouse just before a step, as a planner sees it.
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "swarmops/grid.hpp"
#include "swarmops/routes.hpp"

namespace swarmops::planning {

inline constexpr unsigned kHeadings = 4;
inline constexpr int kNobody = -1;
inline constexpr int kForever = 1 << 20;  // in steps: longer than any episode

// Where a robot is in the tables of distances.
constexpr std::size_t place(int cell, unsigned heading) noexcept {
  return static_cast<std::size_t>(cell) * kHeadings + heading;
}

constexpr unsigned turned(unsigned heading, Action action) noexcept {
  const unsigned quarters = action == Action::kRight ? 1 : action == Action::kLeft ? 3 : 0;
  return (heading + quarters) % kHeadings;
}

// What a plan has to know of swarmops.contracts.simulation.Rules. Without batteries every cost is 0.
struct Rules {
  bool following = true;
  int lift_steps = 1;
  int service_steps = 0;
  std::int32_t move = 0, move_loaded = 0, turn = 0, toggle = 0;
};

// A map, with the steps from anywhere to everything in it.
struct Floor {
  explicit Floor(FloorPlan drawn) : plan(std::move(drawn)), empty(plan, {}), loaded(plan, {.loaded = true}) {}

  FloorPlan plan;
  RouteTables empty, loaded;
};

// One row of StateView and of Goals. Without `tasks` and `goals` nobody says where the robots go.
struct Arrays {
  std::span<const std::uint16_t> cells, headings, loads, busy, codes;
  std::span<const std::int32_t> energy;
  std::span<const std::uint8_t> tasks;
  std::span<const std::uint16_t> goals;
};

struct Robot {
  int cell = 0;
  unsigned heading = 0;
  bool loaded = false;
  std::uint8_t mark = 0;
  Task task = Task::kIdle;
  int goal = kNobody;
  // Actions to its goal from every place. Empty without a goal, or when there is no way to it.
  std::span<const std::uint16_t> left{};
  bool lifts = false;  // it is at its goal, and there it has to lift a shelf or put one down
  bool turns = true;   // it can turn in this step: it obeys, and has the energy
  int stays = 0;       // for how many steps nothing will get it out of its cell
};

class Scene {
 public:
  explicit Scene(int cells) : standing_(static_cast<std::size_t>(cells), kNobody) {}

  // Whoever calls has checked the arrays, and lends them for as long as it asks about the scene.
  void look(const Floor& floor, const Rules& rules, const Arrays& now, std::span<const std::uint8_t> marks);

  const Rules& rules() const noexcept { return *rules_; }
  std::span<const Robot> robots() const noexcept { return robots_; }
  std::uint8_t flag(int cell) const noexcept { return floor_->plan.flags()[static_cast<std::size_t>(cell)]; }
  int cells() const noexcept { return static_cast<int>(standing_.size()); }
  int standing(int cell) const noexcept { return standing_[static_cast<std::size_t>(cell)]; }  // a robot, or kNobody
  int ahead(int cell, unsigned heading) const noexcept {
    return cell + floor_->plan.layout().step(static_cast<Heading>(heading));
  }

  // Neither a wall nor, for a loaded robot, a shelf on the floor stops it there. The other robots are another matter.
  bool enters(const Robot& robot, int cell) const noexcept {
    const unsigned code = codes_[static_cast<std::size_t>(cell)];
    const bool rests = (code & (cell::kShelf | cell::kLoaded)) == cell::kShelf;
    return flag(cell) != cell::kWall && !(robot.loaded && rests);
  }

 private:
  const Floor* floor_ = nullptr;
  const Rules* rules_ = nullptr;
  std::span<const std::uint16_t> codes_;
  std::vector<Robot> robots_;
  std::vector<int> standing_;  // [cells]
};

// Turns into waits the advances into the cell of a robot that does not leave it in this step. The rules would cancel
// them. A whole circle of robots can advance at once.
void hold_back(const Scene& scene, std::span<std::uint8_t> actions);

}  // namespace swarmops::planning
