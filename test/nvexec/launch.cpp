/*
 * Copyright (c) 2022 NVIDIA Corporation
 *
 * Licensed under the Apache License Version 2.0 with LLVM Exceptions
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *   https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>
#include <test_common/type_helpers.hpp>

#include <type_traits>

#include "common.cuh"
#include "nvexec/stream_context.cuh"

#include <algorithm>
#include <numeric>
#include <vector>

#include <thrust/device_vector.h>
#include <thrust/reduce.h>

namespace ex = STDEXEC;

using nvexec::is_on_gpu;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_launch_test
{
  namespace
  {
    constexpr std::size_t N                 = 2ul * 1024;
    constexpr std::size_t THREAD_BLOCK_SIZE = 128u;
    constexpr std::size_t NUM_BLOCKS        = (N + THREAD_BLOCK_SIZE - 1) / THREAD_BLOCK_SIZE;

#define scaling 2

    // The index of the calling thread in the grid. The function given to nvexec::launch
    // is a __host__ __device__ lambda, which nvcc also compiles for the host, where
    // threadIdx and friends don't exist.
    __host__ __device__ auto grid_thread_index() noexcept -> std::size_t
    {
      NV_IF_TARGET(NV_IS_DEVICE, (return blockIdx.x * blockDim.x + threadIdx.x;), (return 0;));
    }

    auto bench() -> int
    {
      std::vector<int> input(N, 0);
      std::iota(input.begin(), input.end(), 1);
      std::ranges::transform(input, input.begin(), [](int i) { return i * scaling; });
      return std::accumulate(input.begin(), input.end(), 0);
    }

    struct move_only_launch_handler
    {
      move_only_launch_handler()                                 = default;
      move_only_launch_handler(move_only_launch_handler const &) = delete;

      STDEXEC_ATTRIBUTE(host, device)
      move_only_launch_handler(move_only_launch_handler&&) = default;

      STDEXEC_ATTRIBUTE(host, device) void operator()(cudaStream_t) const {}
    };

    static_assert(std::is_trivially_copyable_v<move_only_launch_handler>);
    static_assert(!std::is_copy_constructible_v<move_only_launch_handler>);

    TEST_CASE("nvexec launch supports move-only function objects",
              "[cuda][stream][adaptors][launch]")
    {
      nvexec::stream_context stream_ctx{};

      auto snd = STDEXEC::just() | STDEXEC::continues_on(stream_ctx.get_scheduler())
               | nvexec::launch(move_only_launch_handler{});

      REQUIRE(STDEXEC::sync_wait(std::move(snd)).has_value());
    }

    TEST_CASE("nvexec launch advertises CUDA launch errors", "[cuda][stream][adaptors][launch]")
    {
      nvexec::stream_context stream{};

      auto snd = STDEXEC::just() | STDEXEC::continues_on(stream.get_scheduler())
               | nvexec::launch([] __host__ __device__(cudaStream_t) {});

      check_err_types<ex::__mset<cudaError_t>>(snd);
    }

    TEST_CASE("nvexec launch executes on GPU", "[cuda][stream][adaptors][launch]")
    {
      thrust::device_vector<int> input(N, 0);
      std::iota(input.begin(), input.end(), 1);

      int* first = thrust::raw_pointer_cast(input.data());
      int* last  = first + input.size();

      nvexec::stream_context stream{};

      flags_storage_t<2> flags_storage{};
      auto               flags = flags_storage.get();

      auto snd =
        STDEXEC::just(first, last) | STDEXEC::continues_on(stream.get_scheduler())
        | nvexec::launch({.grid_size = NUM_BLOCKS, .block_size = THREAD_BLOCK_SIZE},
                         [flags] __host__ __device__(cudaStream_t, int* first, int* last) -> void
                         {
                           size_t const idx  = grid_thread_index();
                           size_t const size = static_cast<size_t>(last - first);

                           // this should be executing on the GPU
                           if (idx == 0 && nvexec::is_on_gpu())
                           {
                             flags.set(0);
                           }

                           if (idx < size)
                           {
                             first[idx] *= scaling;
                           }
                         })
        | STDEXEC::then(
          [flags] __host__ __device__(int* first, int* last) -> int
          {
            printf("In then() size=%d\n", (int) (last - first));
            if (nvexec::is_on_gpu())
            {
              flags.set(1);
            }
            return std::accumulate(first, last, 0);
          });

      auto [result] = STDEXEC::sync_wait(std::move(snd)).value();

      REQUIRE(result == bench());
      REQUIRE(flags_storage.all_set_once());
    }

  }  // namespace
}  // namespace nvexec_launch_test
