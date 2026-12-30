// Many warehouses at once: what is refused, what is remembered and what is counted.
#include "swarmops/planning/team.hpp"

#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "check.hpp"
#include "stage.hpp"

using namespace swarmops;
using namespace swarmops::planning;
using planning::test::Stage;
using swarmops::test::check;
using swarmops::test::check_throws;

namespace {

constexpr int kWidth = 8;
constexpr std::string_view kLoop =
    "C......C"
    ".######."
    "C......C"
    "#X####G#";

Stage face_to_face() {
  return {kWidth,
          kLoop,
          {{.place = {2, 3}, .heading = Heading::kEast, .task = Task::kCharge, .goal = {2, 7}},
           {.place = {2, 4}, .heading = Heading::kWest, .task = Task::kCharge, .goal = {2, 0}}}};
}

Team::Setup setup(const Settings& settings = {}) {
  return {.maps = {swarmops::test::plan(kWidth, kLoop)}, .map_of = {0}, .robots = 2, .settings = settings, .seed = 7};
}

struct Clock {
  std::vector<std::uint32_t> episode{0}, step{0};
};

std::vector<std::uint8_t> ask(Team& team, const Stage& stage, const Clock& clock) {
  std::vector<std::uint8_t> actions(stage.cells.size());
  team.act({clock.episode, clock.step, stage.arrays()}, actions);
  return actions;
}

void it_checks_what_it_is_given() {
  const auto refuses = [](const char* what, const std::function<void(Team::Setup&)>& spoil) {
    Team::Setup bad = setup();
    spoil(bad);
    check_throws<std::invalid_argument>([&] { const Team team(bad); }, what);
  };
  refuses("without robots", [](Team::Setup& s) { s.robots = 0; });
  refuses("without maps", [](Team::Setup& s) { s.maps.clear(); });
  refuses("a map that is not there", [](Team::Setup& s) { s.map_of = {1}; });
  refuses("maps of two sizes", [](Team::Setup& s) { s.maps.push_back(swarmops::test::plan(3, "X.G")); });
  refuses("a delay longer than a robot can remember", [](Team::Setup& s) { s.rules.service_steps = 1 << 30; });
  refuses("a window without steps", [](Team::Setup& s) { s.settings.cooperative.window = 0; });
  refuses("a search without nodes", [](Team::Setup& s) { s.settings.prioritized.nodes = 0; });

  Team team(setup());
  const auto throws = [&](const char* what, const std::function<void(Stage&)>& spoil) {
    Stage stage = face_to_face();
    spoil(stage);
    check_throws<std::invalid_argument>([&] { ask(team, stage, {}); }, what);
  };
  throws("a robot out of the map", [](Stage& s) { s.cells[0] = 60'000; });
  throws("a robot on a wall", [](Stage& s) { s.cells[0] = s.cell({1, 3}); });
  throws("two in a cell", [](Stage& s) { s.cells[0] = s.cells[1]; });
  throws("a heading that does not exist", [](Stage& s) { s.headings[1] = 4; });
  throws("a task that does not exist", [](Stage& s) { s.tasks[1] = 9; });
  throws("a goal that is no place to go to", [](Stage& s) { s.goals[1] = s.cell({0, 3}); });
  check_throws<std::invalid_argument>([&] { team.forget(1); }, "a warehouse that does not exist");
}

void it_counts_each_step_once() {
  const Stage stage = face_to_face();
  Team team(setup({.cooperative = {.reserve = 0}}));
  Clock clock;
  const auto first = ask(team, stage, clock), again = ask(team, stage, clock);
  check(first == again, "to ask twice in the same step gives the same");
  Notes notes = team.notes(0);
  check(notes.failed == 3 && notes.inherited == 1 && notes.opened > 0, "and counts as once");
  const std::int64_t opened = notes.opened;
  clock.step = {1};
  ask(team, stage, clock);
  notes = team.notes(0);
  check(notes.failed == 6 && notes.inherited == 2 && notes.opened == 2 * opened, "the next step is added");

  clock = {.episode = {1}, .step = {0}};
  ask(team, stage, clock);
  check(team.notes(0).inherited == 1, "a new episode starts from zero");
  team.forget(0);
  check(team.notes(0).inherited == 0, "and so does whoever is told to forget");
}

void without_a_plan_the_fallback_decides() {
  const Stage stage = face_to_face();
  Team inherits(setup({.cooperative = {.reserve = 0}}));
  Team waits(setup({.cooperative = {.reserve = 0}, .inherits = false}));
  Team pushes(setup({.method = Method::kInheritance}));
  const std::vector<std::uint8_t> nobody(2, static_cast<std::uint8_t>(Action::kWait));
  check(ask(waits, stage, {}) == nobody && waits.notes(0).inherited == 0, "nobody moves");
  check(ask(inherits, stage, {}) == ask(pushes, stage, {}), "or priority inheritance decides");
  check(ask(inherits, stage, {}) != nobody, "and somebody gives way");
}

}  // namespace

int main() {
  it_checks_what_it_is_given();
  it_counts_each_step_once();
  without_a_plan_the_fallback_decides();
  return swarmops::test::result();
}
