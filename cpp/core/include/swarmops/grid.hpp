// Vocabulary of the warehouse, with the numbers of swarmops/contracts/grid.py. A test compares both lists.
#pragma once
#include <cstdint>
#include <span>
#include <vector>

namespace swarmops {

inline constexpr std::uint16_t kNone = 0xFFFF;  // no shelf, no cell, unreachable

enum class Heading : std::uint8_t { kNorth, kEast, kSouth, kWest };
enum class Action : std::uint8_t { kWait, kForward, kLeft, kRight, kToggle };

namespace cell {  // bits of the code of a cell; bits 8 and 9 hold the heading of the robot on it
inline constexpr std::uint16_t kWall = 1, kStorage = 2, kStation = 4, kCharger = 8, kShelf = 16, kRequested = 32,
                               kRobot = 64, kLoaded = 128, kUnseen = 1024;
inline constexpr int kHeadingShift = 8;
}  // namespace cell

namespace event {  // what happened to a robot in one step; several bits may be set at once
inline constexpr std::uint32_t kMoved = 1U << 0, kTurned = 1U << 1, kLifted = 1U << 2, kStowed = 1U << 3,
                               kDelivered = 1U << 4, kHitWall = 1U << 5, kHitShelf = 1U << 6, kLostRace = 1U << 7,
                               kSwap = 1U << 8, kQueued = 1U << 9, kDepleted = 1U << 10, kCharging = 1U << 11,
                               kInvalid = 1U << 12, kBusy = 1U << 13, kFault = 1U << 14, kDragged = 1U << 15;
}  // namespace event

enum class Task : std::uint8_t { kIdle, kFetch, kDeliver, kStow, kCharge };

enum class Counter : std::uint8_t {  // columns of StateView.counters
  kDelivered,
  kMovedEmpty,
  kMovedLoaded,
  kTurned,
  kToggled,
  kWaited,
  kHitWall,
  kHitShelf,
  kLostRace,
  kSwap,
  kQueued,
  kDragged,
  kBusy,
  kDepleted,
  kEnergySpent,
  kEnergyCharged
};
inline constexpr int kCounters = 16;

// Same arithmetic as swarmops.contracts.simulation.Layout.
struct Layout {
  int height = 0, width = 0, border = 0;

  constexpr int stride() const noexcept { return width + 2 * border; }
  constexpr int cells() const noexcept { return stride() * (height + 2 * border); }
  constexpr int cell(int row, int column) const noexcept { return (row + border) * stride() + column + border; }
  constexpr int row(int cell) const noexcept { return cell / stride() - border; }
  constexpr int column(int cell) const noexcept { return cell % stride() - border; }
  constexpr int step(Heading heading) const noexcept {  // what to add to a cell to get the one ahead
    constexpr int kRow[] = {-1, 0, 1, 0}, kColumn[] = {0, 1, 0, -1};
    const auto h = static_cast<unsigned>(heading) & 3U;
    return kRow[h] * stride() + kColumn[h];
  }
};

// One map, read-only once built. A smaller map than the layout is filled up with walls.
class FloorPlan {
 public:
  // `flags` holds height * width marks, row by row. Throws std::invalid_argument when they make no warehouse or when
  // the layout has no border: whoever looks one cell ahead has to find a wall there.
  FloorPlan(std::span<const std::uint8_t> flags, int height, int width, Layout layout);

  const Layout& layout() const noexcept { return layout_; }
  std::span<const std::uint8_t> flags() const noexcept { return flags_; }  // [layout().cells()]
  std::span<const std::uint16_t> storage() const noexcept { return storage_; }
  std::span<const std::uint16_t> stations() const noexcept { return stations_; }
  std::span<const std::uint16_t> chargers() const noexcept { return chargers_; }

 private:
  Layout layout_;
  std::vector<std::uint8_t> flags_;
  std::vector<std::uint16_t> storage_, stations_, chargers_;
};

}  // namespace swarmops
