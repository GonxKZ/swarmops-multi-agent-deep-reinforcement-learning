#include "swarmops/planning/team.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "swarmops/random.hpp"

namespace swarmops::planning {

namespace {

void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(what);
}

template <class T>
std::span<T> row(std::span<T> all, int env, std::size_t width) {
  return all.empty() ? all : all.subspan(static_cast<std::size_t>(env) * width, width);
}

Arrays row(const Arrays& all, int env, std::size_t robots, std::size_t cells) {
  return {row(all.cells, env, robots), row(all.headings, env, robots), row(all.loads, env, robots),
          row(all.busy, env, robots),  row(all.codes, env, cells),     row(all.energy, env, robots),
          row(all.tasks, env, robots), row(all.goals, env, robots)};
}

}  // namespace

Team::Team(Setup setup)
    : floor_of_(std::move(setup.map_of)),
      robots_(setup.robots),
      rules_(setup.rules),
      settings_(setup.settings),
      seed_(setup.seed),
      first_env_(setup.first_env),
      pool_(setup.threads) {
  require(robots_ >= 1 && robots_ <= 255, "a warehouse has between 1 and 255 robots");
  require(!setup.maps.empty() && !floor_of_.empty(), "it needs a map and a warehouse");
  const int maps = static_cast<int>(setup.maps.size()), cells = setup.maps.front().layout().cells();
  require(std::ranges::all_of(floor_of_, [maps](int map) { return map >= 0 && map < maps; }),
          "a warehouse plays a map that is not there");
  require(std::ranges::all_of(setup.maps, [cells](const FloorPlan& map) { return map.layout().cells() == cells; }),
          "the maps have to be in the same layout");
  const auto fits = [](int steps, int least) { return steps >= least && steps < kNone; };  // `busy` has 16 bits
  require(fits(rules_.lift_steps, 1) && fits(rules_.service_steps, 0), "a delay is out of its limits");
  const auto& [method, cooperative, inherits, prioritized] = settings_;
  require(cooperative.window >= 1 && cooperative.window <= 255, "a window has between 1 and 255 steps");
  require(cooperative.reserve >= 0, "the steps that a cell is kept for cannot be negative");
  require(prioritized.horizon >= 1 && prioritized.horizon <= 4096, "a plan lasts between 1 and 4096 steps");
  require(cooperative.nodes >= 1 && prioritized.nodes >= 1, "a search opens at least one node");

  floors_.reserve(setup.maps.size());
  for (FloorPlan& map : setup.maps) floors_.emplace_back(std::move(map));
  memories_.resize(floor_of_.size());
  workers_.reserve(static_cast<std::size_t>(pool_.size()));
  for (int worker = 0; worker < pool_.size(); ++worker) workers_.emplace_back(cells);
}

void Team::forget(int env) {
  require(env >= 0 && env < envs(), "there is no such warehouse");
  Memory& memory = memories_[static_cast<std::size_t>(env)];
  memory.empty = true;
  memory.notes = {};
}

Notes Team::notes(int env) const {
  require(env >= 0 && env < envs(), "there is no such warehouse");
  return memories_[static_cast<std::size_t>(env)].notes;
}

void Team::act(const Batch& now, std::span<std::uint8_t> actions) {
  require(!now.robots.goals.empty() && !now.robots.tasks.empty(), "a planner needs to know where the robots go");
  check(now);
  pool_.split(envs(), [&](int first, int last, int worker) {
    for (int env = first; env < last; ++env)
      decide(workers_[static_cast<std::size_t>(worker)], env, now, {},
             row(actions, env, static_cast<std::size_t>(robots_)));
  });
}

void Team::choose(const Batch& now, std::span<const double> scores, std::span<std::uint8_t> actions) {
  check(now);
  require(std::ranges::none_of(scores, [](double score) { return std::isnan(score); }), "a score is not a number");
  const auto robots = static_cast<std::size_t>(robots_);
  pool_.split(envs(), [&](int first, int last, int worker) {
    for (int env = first; env < last; ++env)
      decide(workers_[static_cast<std::size_t>(worker)], env, now, row(scores, env, robots * kActions),
             row(actions, env, robots));
  });
}

// The arrays come from outside. What they say has to be somewhere on the map before any thread looks at it.
void Team::check(const Batch& now) const {
  const auto robots = static_cast<std::size_t>(robots_);
  std::vector<int> standing(static_cast<std::size_t>(cells()), kNobody);  // the warehouse that last used each cell
  for (int env = 0; env < envs(); ++env) {
    const Floor& floor = floors_[static_cast<std::size_t>(floor_of_[static_cast<std::size_t>(env)])];
    const Arrays mine = row(now.robots, env, robots, static_cast<std::size_t>(cells()));
    for (std::size_t robot = 0; robot < robots; ++robot) {
      const auto refuse = [&](const char* what) {
        throw std::invalid_argument("warehouse " + std::to_string(env) + ", robot " + std::to_string(robot) + ": " +
                                    what);
      };
      const std::size_t cell = mine.cells[robot];
      if (cell >= standing.size() || floor.plan.flags()[cell] == cell::kWall) refuse("it is not on the map");
      if (standing[cell] == env) refuse("there is another one in its cell");
      standing[cell] = env;
      if (mine.headings[robot] >= kHeadings) refuse("it looks nowhere");
      if (mine.goals.empty()) continue;
      if (mine.tasks[robot] > static_cast<std::uint8_t>(Task::kCharge)) refuse("its task does not exist");
      if (mine.goals[robot] != kNone && floor.empty.to(mine.goals[robot]).empty())
        refuse("its goal is neither a storage cell nor a station nor a charger");
    }
  }
}

bool Team::remember(int env, const Batch& now) {
  Memory& memory = memories_[static_cast<std::size_t>(env)];
  const std::uint32_t episode = now.episode[static_cast<std::size_t>(env)],
                      step = now.step[static_cast<std::size_t>(env)];
  const auto loads = row(now.robots.loads, env, static_cast<std::size_t>(robots_));
  const bool starts = memory.empty || episode != memory.episode || step < memory.step;
  const bool first = starts || step != memory.step;
  if (starts) {
    memory.marks.resize(loads.size());
    marks(seed_, {.env = first_env_ + static_cast<std::uint64_t>(env), .episode = episode}, memory.marks);
    memory.since.assign(loads.size(), step);
    memory.plans.forget();
    memory.notes = {};
    memory.empty = false;
  } else {
    for (std::size_t robot = 0; robot < loads.size(); ++robot)
      if (loads[robot] != memory.loads[robot]) memory.since[robot] = step;
  }
  memory.loads.assign(loads.begin(), loads.end());
  memory.episode = episode;
  memory.step = step;
  return first;
}

void Team::decide(Worker& worker, int env, const Batch& now, std::span<const double> scores,
                  std::span<std::uint8_t> actions) {
  const bool first = remember(env, now);
  Memory& memory = memories_[static_cast<std::size_t>(env)];
  const Floor& floor = floors_[static_cast<std::size_t>(floor_of_[static_cast<std::size_t>(env)])];
  Scene& scene = worker.scene;
  scene.look(floor, rules_, row(now.robots, env, actions.size(), static_cast<std::size_t>(cells())), memory.marks);
  if (!scores.empty()) return inherit(worker, memory, scores, actions);

  Effort effort;
  bool inherited = false;
  switch (settings_.method) {
    case Method::kDijkstra:
    case Method::kAstar:
      for (std::size_t robot = 0; robot < actions.size(); ++robot) {
        const Robot& me = scene.robots()[robot];
        Action action = Action::kWait;
        if (me.goal != kNobody && me.cell != me.goal) {
          const bool guided = settings_.method == Method::kAstar;
          const auto way = worker.shortest.find(floor.plan, me, me.goal, guided, effort.opened);
          if (way) action = way->first;
        } else if (me.task == Task::kFetch || me.task == Task::kStow) {
          action = Action::kToggle;
        }
        actions[robot] = static_cast<std::uint8_t>(action);
      }
      break;
    case Method::kPrioritized:
      worker.prioritized.decide(scene, settings_.prioritized, memory.step, memory.plans, actions, effort);
      break;
    case Method::kCooperative:
      if (worker.cooperative.decide(scene, settings_.cooperative, actions, effort)) break;
      if (settings_.inherits) {
        inherited = true;
        inherit(worker, memory, {}, actions);
      } else {
        for (std::size_t robot = 0; robot < actions.size(); ++robot)
          actions[robot] = static_cast<std::uint8_t>(scene.robots()[robot].lifts ? Action::kToggle : Action::kWait);
      }
      break;
    case Method::kInheritance:
      inherit(worker, memory, {}, actions);
      break;
  }
  if (first) {
    memory.notes.failed += effort.failed;
    memory.notes.inherited += inherited ? 1 : 0;
    memory.notes.opened += effort.opened;
  }
}

void Team::inherit(Worker& worker, const Memory& memory, std::span<const double> scores,
                   std::span<std::uint8_t> actions) {
  if (scores.empty()) {
    worker.scores.resize(actions.size() * kActions);
    score_by_distance(worker.scene, worker.scores);
    scores = worker.scores;
  }
  worker.waited.clear();
  for (const std::uint32_t since : memory.since) worker.waited.push_back(memory.step - since);
  worker.inheritance.decide(worker.scene, scores, worker.waited, actions);
}

}  // namespace swarmops::planning
