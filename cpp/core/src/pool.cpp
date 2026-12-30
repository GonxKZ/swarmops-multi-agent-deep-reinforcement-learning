#include "swarmops/pool.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

namespace swarmops {

namespace {

constexpr int kMostWorkers = 256;

}  // namespace

struct Pool::State {
  explicit State(int size) : workers(size) {}
  State(const State&) = delete;
  State& operator=(const State&) = delete;
  ~State() {
    ending.store(true, std::memory_order_relaxed);
    round.fetch_add(1, std::memory_order_release);
    round.notify_all();
  }

  // An exception here ends the program: past `split`, the other threads would go on reading a `body` that is gone.
  void do_part(int worker) const noexcept {
    const auto edge = [this](int w) { return static_cast<int>(std::int64_t{items} * w / workers); };
    const int first = edge(worker), last = edge(worker + 1);
    if (first < last) (*body)(first, last, worker);
  }

  // Sleeps until the number of the round changes, does its part and says so. The caller of `split` waits for all, so a
  // round never starts before the previous one is over.
  void work(int worker) {
    std::uint32_t seen = 0;
    while (true) {
      round.wait(seen, std::memory_order_acquire);
      seen = round.load(std::memory_order_acquire);
      if (ending.load(std::memory_order_relaxed)) return;
      do_part(worker);
      if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) pending.notify_one();
    }
  }

  const int workers;
  int items = 0;
  const std::function<void(int, int, int)>* body = nullptr;
  std::atomic<std::uint32_t> round{0};
  std::atomic<int> pending{0};
  std::atomic<bool> ending{false};
  std::vector<std::jthread> threads;  // the last member: they are joined while the rest still exists
};

Pool::Pool(int workers) {
  if (workers < 1 || workers > kMostWorkers) throw std::invalid_argument("a pool has between 1 and 256 workers");
  state_ = std::make_unique<State>(workers);
  state_->threads.reserve(static_cast<std::size_t>(workers - 1));
  for (int worker = 1; worker < workers; ++worker)
    state_->threads.emplace_back([state = state_.get(), worker] { state->work(worker); });
}

Pool::~Pool() = default;

int Pool::size() const noexcept { return state_->workers; }

void Pool::split(int items, const std::function<void(int, int, int)>& body) {
  State& state = *state_;
  state.items = items;
  state.body = &body;
  if (state.workers > 1) {
    state.pending.store(state.workers - 1, std::memory_order_relaxed);
    state.round.fetch_add(1, std::memory_order_release);
    state.round.notify_all();
  }
  state.do_part(0);  // the caller is worker 0
  for (int left = state.pending.load(std::memory_order_acquire); left != 0;
       left = state.pending.load(std::memory_order_acquire))
    state.pending.wait(left, std::memory_order_acquire);
}

}  // namespace swarmops
