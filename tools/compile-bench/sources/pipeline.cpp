// A realistic mid-sized sender pipeline: adaptors, a thread pool, when_all,
// let_value, bulk, and sync_wait.
#include <exec/static_thread_pool.hpp>
#include <stdexec/execution.hpp>

#include <vector>

namespace ex = STDEXEC;

int main()
{
  exec::static_thread_pool pool{2};
  auto                     sched = pool.get_scheduler();

  auto work = ex::starts_on(sched, ex::just(21)) | ex::then([](int i) { return i * 2; })
            | ex::let_value([sched](int i) { return ex::starts_on(sched, ex::just(i + 1)); });

  auto both = ex::when_all(std::move(work),
                           ex::just(std::vector<int>(8, 1))
                             | ex::bulk(ex::par, 8, [](int i, std::vector<int>& v) { v[i] += i; }));

  auto [n, v] = ex::sync_wait(std::move(both)).value();
  return n == 43 && v.size() == 8 ? 0 : 1;
}
