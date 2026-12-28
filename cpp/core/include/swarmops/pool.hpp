// A fixed set of threads. The engine, the dispatchers and the planners own one each and work in turns, so a process
// never has more busy threads than it was asked for.
#pragma once
#include <functional>
#include <memory>

namespace swarmops {

class Pool {
 public:
  explicit Pool(int workers);  // 1 runs everything in the calling thread
  ~Pool();
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  int size() const noexcept;

  // Calls body(first, last, worker) over [0, items) in equal, contiguous parts and returns when all are done. The split
  // depends only on `items` and size(). `body` must not throw, and may write only to its own items and worker slot.
  void split(int items, const std::function<void(int, int, int)>& body);

 private:
  struct State;
  std::unique_ptr<State> state_;
};

}  // namespace swarmops
