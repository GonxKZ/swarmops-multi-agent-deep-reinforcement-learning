// The pool gives every item to one worker, always the same one. ThreadSanitizer runs this program too.
#include "swarmops/pool.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <thread>
#include <vector>

#include "check.hpp"

using namespace swarmops;
using test::check;

namespace {

struct Part {
  int first = 0, last = 0, calls = 0;
  std::thread::id thread;
};

// Which items each worker got.
std::vector<Part> parts_of(Pool& pool, int items) {
  std::vector<Part> parts(static_cast<std::size_t>(pool.size()));
  pool.split(items, [&parts](int first, int last, int worker) {
    Part& part = parts[static_cast<std::size_t>(worker)];
    part = {first, last, part.calls + 1, std::this_thread::get_id()};
  });
  return parts;
}

void equal_and_contiguous_parts() {
  for (const int workers : {1, 2, 3, 4, 7}) {
    Pool pool(workers);
    check(pool.size() == workers, "the pool has the workers it was asked for");
    for (const int items : {0, 1, 2, 5, 64, 1000}) {
      int next = 0, calls = 0, smallest = items, largest = 0;
      for (const Part& part : parts_of(pool, items)) {
        if (part.calls == 0) continue;
        check(part.first == next, "parts follow one another");
        next = part.last;
        calls += part.calls;
        smallest = std::min(smallest, part.last - part.first);
        largest = std::max(largest, part.last - part.first);
      }
      check(next == items, "every item belongs to somebody");
      check(calls == std::min(items, workers), "nobody is called without work");
      check(items < workers || largest - smallest <= 1, "parts differ in one item at most");
    }
  }
}

void one_worker_is_the_caller() {
  Pool pool(1);
  check(parts_of(pool, 5)[0].thread == std::this_thread::get_id(), "nobody else is woken up");
}

// Short rounds, one after another: what a warehouse step looks like. A round that began before the previous one ended,
// or that somebody missed, would lose a count.
void many_rounds() {
  constexpr int kItems = 97, kRounds = 3000;
  Pool pool(4);
  std::vector<std::int64_t> counts(kItems, 0);
  std::int64_t total = 0;
  for (int round = 0; round < kRounds; ++round) {
    pool.split(kItems, [&counts](int first, int last, int) {
      for (int item = first; item < last; ++item) ++counts[static_cast<std::size_t>(item)];
    });
    total += counts[static_cast<std::size_t>(round % kItems)];  // the caller reads right after the round
  }
  check(total == std::int64_t{kRounds} * (kRounds + 1) / 2, "the caller sees what the workers wrote");
}

void unused_and_impossible_pools() {
  {
    const Pool idle(4);
  }  // it has to end without having worked
  test::check_throws<std::invalid_argument>([] { const Pool none(0); }, "somebody has to do the work");
  test::check_throws<std::invalid_argument>([] { const Pool crowd(1000); }, "a thousand threads are a typing mistake");
}

}  // namespace

int main() {
  equal_and_contiguous_parts();
  one_worker_is_the_caller();
  many_rounds();
  unused_and_impossible_pools();
  return test::result();
}
