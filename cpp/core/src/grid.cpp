#include "swarmops/grid.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace swarmops {

FloorPlan::FloorPlan(std::span<const std::uint8_t> flags, int height, int width, Layout layout) : layout_(layout) {
  const auto require = [](bool ok, const char* what) {
    if (!ok) throw std::invalid_argument(what);
  };
  require(height > 0 && width > 0, "a map needs at least one row and one column");
  require(flags.size() == static_cast<std::size_t>(height) * static_cast<std::size_t>(width),
          "a map needs one mark per cell");
  require(layout.height >= height && layout.width >= width, "the map does not fit in the layout");
  require(layout.border >= 1, "the layout needs a border of walls: a search looks one cell beyond the map");
  const std::int64_t rows = std::int64_t{layout.height} + 2 * std::int64_t{layout.border};
  const std::int64_t columns = std::int64_t{layout.width} + 2 * std::int64_t{layout.border};
  require(rows <= kNone && columns <= kNone && rows * columns <= kNone, "a cell id has 16 bits, and 65535 means none");

  flags_.assign(static_cast<std::size_t>(rows * columns), std::uint8_t{cell::kWall});
  std::size_t next = 0;
  for (int row = 0; row < height; ++row) {
    for (int column = 0; column < width; ++column) {
      const std::uint8_t flag = flags[next++];
      require(flag <= cell::kCharger && std::popcount(flag) <= 1, "a cell takes one mark out of .#XGC");
      const auto id = static_cast<std::uint16_t>(layout_.cell(row, column));
      flags_[id] = flag;
      if (flag == cell::kStorage) storage_.push_back(id);
      if (flag == cell::kStation) stations_.push_back(id);
      if (flag == cell::kCharger) chargers_.push_back(id);
    }
  }
  require(!storage_.empty() && !stations_.empty(), "a map needs storage cells and at least one station");
}

}  // namespace swarmops
