// GPU: nvexec stream scheduler with a few adaptors. Compiled only by nvcc and
// nvc++, and never run, so no GPU is needed.
#include <nvexec/stream_context.cuh>
#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

int main()
{
  nvexec::stream_context ctx{};
  auto sndr = ex::schedule(ctx.get_scheduler()) | ex::then([] __host__ __device__() { return 42; })
            | ex::bulk(ex::par, 16, [] __host__ __device__(int, int&) {})
            | ex::let_value([] __host__ __device__(int i) { return ex::just(i + 1); })
            | ex::then([] __host__ __device__(int i) { return i * 2; });
  auto [r] = ex::sync_wait(std::move(sndr)).value();
  return r == 86 ? 0 : 1;
}
