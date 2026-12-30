// A warehouse as a list of numbers, and back. A copy may come from a file that anybody has touched, so nothing in it is
// taken for granted: whatever it says, a warehouse that accepts it can be played to the end.
//
//   episode, clock, drawn, created, delivered, rejected, pending
//   of each robot: place, heading, load, busy, energy and its totals
//   of each shelf: place, and how many orders it has
//   the step in which each order appeared: shelf after shelf, the oldest first
//
// A place is row << 16 | column of the map, because the number of a cell depends on the other maps of the batch.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "phases.hpp"
#include "swarmops/engine/game.hpp"
#include "swarmops/engine/state.hpp"
#include "swarmops/grid.hpp"

namespace swarmops::engine {

namespace {

constexpr std::size_t kHead = 7, kOfRobot = 5 + kCounters, kOfShelf = 2;

// The parts of a copy, once it is known that they are all there.
struct Copy {
  struct Robot {
    std::uint32_t place, heading, load, busy, energy;
    std::span<const std::uint32_t> totals;

    std::uint32_t total(Counter column) const { return totals[static_cast<std::size_t>(column)]; }
  };

  std::uint32_t episode, clock, drawn, created, delivered, rejected;
  std::vector<Robot> robots;
  std::vector<std::uint32_t> places;                   // of each shelf
  std::vector<std::span<const std::uint32_t>> orders;  // of each shelf
};

void require(bool holds, const char* mistake) {
  if (!holds) throw std::invalid_argument(std::string("the copy cannot be from a warehouse: ") + mistake);
}

Copy read(std::span<const std::uint32_t> words, std::size_t robots, std::size_t shelves) {
  constexpr const char* kMissing = "its robots or its shelves are not as many";
  const std::size_t fixed = kHead + robots * kOfRobot + shelves * kOfShelf;
  require(words.size() >= fixed, kMissing);
  require(words.size() == fixed + words[6], kMissing);
  Copy copy{.episode = words[0],
            .clock = words[1],
            .drawn = words[2],
            .created = words[3],
            .delivered = words[4],
            .rejected = words[5],
            .robots = {},
            .places = {},
            .orders = {}};
  words = words.subspan(kHead);
  for (std::size_t robot = 0; robot < robots; ++robot, words = words.subspan(kOfRobot))
    copy.robots.push_back({words[0], words[1], words[2], words[3], words[4], words.subspan(5, kCounters)});
  std::span<const std::uint32_t> born = words.subspan(shelves * kOfShelf);
  for (std::size_t shelf = 0; shelf < shelves; ++shelf, words = words.subspan(kOfShelf)) {
    require(words[1] <= born.size(), kMissing);
    copy.places.push_back(words[0]);
    copy.orders.push_back(born.first(words[1]));
    born = born.subspan(words[1]);
  }
  require(born.empty(), kMissing);
  return copy;
}

// The cell of a place where somebody may stand, or kNone.
std::uint16_t cell_of(const Game& game, const FloorPlan& floor, std::uint32_t place) {
  const std::uint32_t row = place >> 16, column = place & 0xFFFFU;
  if (row >= static_cast<std::uint32_t>(game.layout.height)) return kNone;
  if (column >= static_cast<std::uint32_t>(game.layout.width)) return kNone;
  const int id = game.layout.cell(static_cast<int>(row), static_cast<int>(column));
  return floor.flags()[static_cast<std::size_t>(id)] == cell::kWall ? kNone : static_cast<std::uint16_t>(id);
}

// Whether every step of the robot has counted in one column, and its energy is what was left of it.
bool adds_up(const Energy& rules, const Copy::Robot& robot, std::uint32_t clock) {
  const auto steps = robot.totals.subspan(1, static_cast<std::size_t>(Counter::kEnergySpent) - 1);
  const auto spent = std::int64_t{robot.total(Counter::kEnergySpent)};
  const auto charged = std::int64_t{robot.total(Counter::kEnergyCharged)};
  return std::accumulate(steps.begin(), steps.end(), std::uint64_t{0}) == clock &&
         robot.total(Counter::kDelivered) <= clock && charged <= std::int64_t{clock} * rules.charge &&
         std::int64_t{robot.energy} == rules.capacity - spent + charged;
}

// What holds in every warehouse that has been played by the rules, with the words of the reference.
void check(const Game& game, const FloorPlan& floor, const Copy& copy) {
  const Rules& rules = game.rules;
  const auto every_robot = [&copy](auto holds) { return std::ranges::all_of(copy.robots, holds); };
  std::vector<std::uint16_t> robot_at(floor.flags().size(), kNone), shelf_at(floor.flags().size(), kNone);
  std::vector<bool> carried(copy.places.size(), false);

  for (std::size_t number = 0; number < copy.robots.size(); ++number) {
    const std::uint16_t at = cell_of(game, floor, copy.robots[number].place);
    require(at != kNone && robot_at[at] == kNone, "a robot is where it cannot be");
    robot_at[at] = static_cast<std::uint16_t>(number);
  }
  require(every_robot([](const Copy::Robot& robot) { return robot.heading < 4; }), "a robot looks nowhere");
  const auto capacity = static_cast<std::uint32_t>(rules.energy.capacity);
  require(every_robot([&](const Copy::Robot& robot) { return robot.energy <= capacity; }),
          "a robot has too much energy, or too little");
  const auto longest =
      static_cast<std::uint32_t>(std::max({rules.lift_steps - 1, rules.service_steps, rules.fault_steps - 1}));
  require(every_robot([&](const Copy::Robot& robot) { return robot.busy <= longest; }), "a robot is busy for too long");
  for (const Copy::Robot& robot : copy.robots) {
    if (robot.load == kNone) continue;
    require(robot.load < copy.places.size() && !carried[robot.load] && copy.places[robot.load] == robot.place,
            "a shelf is not with its robot");
    carried[robot.load] = true;
  }
  for (std::size_t shelf = 0; shelf < copy.places.size(); ++shelf) {
    if (carried[shelf]) continue;
    constexpr const char* kMisplaced = "a shelf rests where it cannot";
    const std::uint16_t at = cell_of(game, floor, copy.places[shelf]);
    require(at != kNone && floor.flags()[at] == cell::kStorage && shelf_at[at] == kNone, kMisplaced);
    shelf_at[at] = static_cast<std::uint16_t>(shelf);
    const std::uint16_t robot = robot_at[at];
    require(robot == kNone || copy.robots[robot].load == kNone, kMisplaced);
  }

  require(copy.clock <= static_cast<std::uint32_t>(rules.episode_steps), "the clock is wrong");
  require(every_robot([&](const Copy::Robot& robot) { return adds_up(rules.energy, robot, copy.clock); }),
          "the totals of a robot do not add up");
  std::uint64_t pending = 0, delivered = 0;
  for (const Copy::Robot& robot : copy.robots) delivered += robot.total(Counter::kDelivered);
  bool in_order = true;
  for (const std::span<const std::uint32_t> born : copy.orders) {
    pending += born.size();
    in_order = in_order && std::ranges::is_sorted(born) && (born.empty() || born.back() <= copy.clock);
  }
  require(in_order && copy.delivered == delivered &&
              copy.created == std::uint64_t{copy.delivered} + copy.rejected + pending,
          "the orders do not add up");
  const auto most = static_cast<std::uint64_t>(rules.open_orders);
  bool of_its_loop = false;
  if (rules.arrivals) {
    of_its_loop =
        pending <= most && copy.drawn == 0 && copy.rejected <= std::uint64_t{copy.clock} * rules.arrivals->size();
  } else {  // always as many, and each for another shelf
    const bool apart = std::ranges::all_of(copy.orders, [](const auto& born) { return born.size() <= 1; });
    of_its_loop = apart && pending == most && copy.rejected == 0;
  }
  require(of_its_loop, "the orders are not those of its loop");
}

}  // namespace

std::vector<std::uint32_t> save(const Game& game, const Reader& row) {
  const auto place = [&game](std::uint16_t id) {
    return static_cast<std::uint32_t>(game.layout.row(id)) << 16 | static_cast<std::uint32_t>(game.layout.column(id));
  };
  std::vector<std::uint32_t> copy{row.episode,   row.clock,    row.drawn,  row.created,
                                  row.delivered, row.rejected, row.pending};
  copy.reserve(kHead + row.cells.size() * kOfRobot + row.shelf_cells.size() * kOfShelf + row.pending);
  for (std::size_t robot = 0; robot < row.cells.size(); ++robot) {
    copy.insert(copy.end(), {place(row.cells[robot]), row.headings[robot], row.loads[robot], row.busy[robot],
                             static_cast<std::uint32_t>(row.energy[robot])});
    const auto totals = row.counters.subspan(robot * kCounters, kCounters);
    copy.insert(copy.end(), totals.begin(), totals.end());
  }
  std::vector<std::uint32_t> born;
  for (std::size_t shelf = 0; shelf < row.shelf_cells.size(); ++shelf) {
    const std::size_t before = born.size();
    for (std::uint16_t at = row.oldest[shelf]; at != kNone; at = row.next[at]) born.push_back(row.born[at]);
    copy.insert(copy.end(), {place(row.shelf_cells[shelf]), static_cast<std::uint32_t>(born.size() - before)});
  }
  copy.insert(copy.end(), born.begin(), born.end());
  return copy;
}

void load(const Game& game, const Writer& row, std::span<const std::uint32_t> words) {
  const Copy copy = read(words, row.cells.size(), row.shelf_cells.size());
  check(game, row.floor, copy);

  // From here on nothing fails, so whoever gets an error keeps the warehouse that it had.
  row.episode = copy.episode;
  row.clock = copy.clock;
  row.drawn = copy.drawn;
  std::ranges::fill(row.robot_at, kNone);
  std::ranges::fill(row.shelf_at, kNone);
  for (std::size_t robot = 0; robot < copy.robots.size(); ++robot) {
    const Copy::Robot& saved = copy.robots[robot];
    row.cells[robot] = cell_of(game, row.floor, saved.place);
    row.headings[robot] = static_cast<std::uint16_t>(saved.heading);
    row.loads[robot] = static_cast<std::uint16_t>(saved.load);
    row.busy[robot] = static_cast<std::uint16_t>(saved.busy);
    row.energy[robot] = static_cast<std::int32_t>(saved.energy);
    std::ranges::copy(saved.totals, row.counters.subspan(robot * kCounters, kCounters).begin());
    row.robot_at[row.cells[robot]] = static_cast<std::uint16_t>(robot);
  }
  for (std::size_t shelf = 0; shelf < copy.places.size(); ++shelf) {
    row.shelf_cells[shelf] = cell_of(game, row.floor, copy.places[shelf]);
    row.shelf_at[row.shelf_cells[shelf]] = static_cast<std::uint16_t>(shelf);
  }
  for (const std::uint16_t load : row.loads)  // a carried shelf is not on the floor
    if (load != kNone) row.shelf_at[row.shelf_cells[load]] = kNone;
  clear_orders(row);
  for (std::size_t shelf = 0; shelf < copy.orders.size(); ++shelf)
    for (const std::uint32_t born : copy.orders[shelf]) open(row, static_cast<std::uint16_t>(shelf), born);
  row.created = copy.created;
  row.delivered = copy.delivered;
  row.rejected = copy.rejected;
  for (std::size_t id = 0; id < row.codes.size(); ++id) paint(row, static_cast<std::uint16_t>(id));
}

}  // namespace swarmops::engine
