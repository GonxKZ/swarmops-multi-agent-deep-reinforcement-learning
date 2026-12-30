// Compiles every header on its own terms and exercises the constexpr parts.
#include <type_traits>

#include "swarmops/grid.hpp"
#include "swarmops/pool.hpp"
#include "swarmops/random.hpp"
#include "swarmops/routes.hpp"

using swarmops::Heading;
constexpr swarmops::Layout kLayout{5, 10, 1};
static_assert(kLayout.stride() == 12 && kLayout.cells() == 84);
static_assert(kLayout.cell(4, 9) == 70 && kLayout.row(70) == 4 && kLayout.column(70) == 9);
static_assert(kLayout.cell(2, 3) + kLayout.step(Heading::kNorth) == kLayout.cell(1, 3));
static_assert(kLayout.cell(2, 3) + kLayout.step(Heading::kWest) == kLayout.cell(2, 2));
static_assert(static_cast<int>(swarmops::Counter::kEnergyCharged) == swarmops::kCounters - 1);
static_assert(static_cast<int>(swarmops::Task::kCharge) == 4 && swarmops::event::kDragged == 0x8000U);

// A batch takes its maps and tables over instead of copying them, and a pool stays where its threads expect it.
static_assert(std::is_nothrow_move_constructible_v<swarmops::FloorPlan>);
static_assert(std::is_nothrow_move_constructible_v<swarmops::RouteTables>);
static_assert(!std::is_copy_constructible_v<swarmops::Pool> && !std::is_move_constructible_v<swarmops::Pool>);

int main() { return 0; }
