#include <cstdlib>
#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>

#include "common.cuh"
#include "exec/start_detached.hpp"
#include "nvexec/detail/cuda_atomic.cuh"  // IWYU pragma: keep
#include "nvexec/stream/common.cuh"
#include "nvexec/stream_context.cuh"

namespace ex = STDEXEC;

using nvexec::is_on_gpu;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_start_detached_test
{

  TEST_CASE("nvexec start_detached doesn't block", "[cuda][stream][consumers][start_detached]")
  {
    if (char const * env = std::getenv("CUDA_LAUNCH_BLOCKING"))
    {
      if (std::strlen(env) >= 1 && env[0] == '1')
      {
        return;  // This test is unable to run when the launch is blocking
      }
    }

    nvexec::stream_context stream_ctx{};

    int* host_flag{};
    int* device_flag{};
    STDEXEC_TRY_CUDA_API(cudaMallocHost(&host_flag, sizeof(int)));
    STDEXEC_TRY_CUDA_API(cudaMallocHost(&device_flag, sizeof(int)));
    *host_flag = *device_flag = 0;

    auto snd = ex::schedule(stream_ctx.get_scheduler())
             | ex::then(
                 [=] __host__ __device__()
                 {
                   if (is_on_gpu())
                   {
                     cuda::atomic_ref<int, cuda::thread_scope_system> host_flag_ref(*host_flag);
                     cuda::atomic_ref<int, cuda::thread_scope_system> device_flag_ref(*device_flag);

                     int iteration{1};
                     while (host_flag_ref.load(cuda::memory_order_relaxed) == 0)
                     {
                       iteration++;
                     }
                     device_flag_ref.store(iteration, cuda::memory_order_relaxed);
                   }
                 });

    // then won't complete until we set flag, so if the `start_detached` is
    // blocking, we'll deadlock
    exec::start_detached(std::move(snd));

    cuda::atomic_ref<int, cuda::thread_scope_system> host_flag_ref(*host_flag);
    cuda::atomic_ref<int, cuda::thread_scope_system> device_flag_ref(*device_flag);
    host_flag_ref.store(1, cuda::memory_order_relaxed);

    while (device_flag_ref.load(cuda::memory_order_relaxed) == 0)
      ;

    REQUIRE(device_flag_ref.load(cuda::memory_order_relaxed) > 0);

    STDEXEC_TRY_CUDA_API(cudaFreeHost(host_flag));
    STDEXEC_TRY_CUDA_API(cudaFreeHost(device_flag));
  }
}  // namespace nvexec_start_detached_test
