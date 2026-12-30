// Hundreds of warehouses drawn at random, with every rule on and off: nobody runs into anybody or into anything.
#include "crowd.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "check.hpp"
#include "swarmops/random.hpp"

using namespace swarmops;
using namespace swarmops::planning;
using swarmops::test::check;

namespace {

std::vector<std::uint8_t> drawn(std::uint64_t seed) {
  std::vector<std::uint8_t> bytes(1500);
  for (std::uint32_t k = 0; k < bytes.size(); ++k)
    bytes[k] = static_cast<std::uint8_t>(draw(seed, {}, Use::kPolicy, k) >> 56);
  return bytes;
}

constexpr std::uint64_t kSeeds = 150;

void rehearse_many(std::string_view name, std::optional<Method> method) {
  for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
    const std::string wrong = planning::test::rehearse(method, drawn(seed));
    check(wrong.empty(), std::string(name) + ", seed " + std::to_string(seed) + ": " + wrong);
  }
}

}  // namespace

int main() {
  rehearse_many("prioritized", Method::kPrioritized);
  rehearse_many("cooperative", Method::kCooperative);
  rehearse_many("inheritance", Method::kInheritance);
  rehearse_many("the action rule", std::nullopt);
  for (std::uint64_t seed = 0; seed < kSeeds; ++seed) {
    const std::string wrong = planning::test::compare_ways(drawn(seed));
    check(wrong.empty(), "shortest, seed " + std::to_string(seed) + ": " + wrong);
  }
  return swarmops::test::result();
}
