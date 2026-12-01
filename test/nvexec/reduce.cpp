#include <test_common/catch2.hpp>

#include <stdexec/execution.hpp>

#include "nvexec/stream_context.cuh"

#include <cub/thread/thread_operators.cuh>
#include <thrust/device_vector.h>

#include <algorithm>
#include <span>

namespace ex = STDEXEC;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_reduce_test
{
  struct minimum
  {
    template <class T1, class T2>
    constexpr auto
    operator()(const T1& lhs, const T2& rhs) const -> ::cuda::std::common_type_t<T1, T2>
    {
      return (lhs < rhs) ? lhs : rhs;
    }
  };

  TEST_CASE("nvexec reduce returns a sender with single input", "[cuda][stream][adaptors][reduce]")
  {
    constexpr int N        = 2048;
    int           input[N] = {};
    std::fill_n(input, N, 1);

    nvexec::stream_context stream{};
    auto snd = ex::just(std::span{input}) | ex::continues_on(stream.get_scheduler())
             | nvexec::reduce(0);

    STATIC_REQUIRE(ex::sender_of<decltype(snd), ex::set_value_t(int&)>);

    (void) snd;
  }

  TEST_CASE("nvexec reduce returns a sender with two inputs", "[cuda][stream][adaptors][reduce]")
  {
    constexpr int N        = 2048;
    int           input[N] = {};
    std::fill_n(input, N, 1);

    nvexec::stream_context stream{};
    auto snd = ex::just(std::span{input}) | ex::continues_on(stream.get_scheduler())
             | nvexec::reduce(0, cuda::std::plus{});

    STATIC_REQUIRE(ex::sender_of<decltype(snd), ex::set_value_t(int&)>);

    (void) snd;
  }

  TEST_CASE("nvexec reduce uses sum as default", "[cuda][stream][adaptors][reduce]")
  {
    constexpr int N    = 2048;
    constexpr int init = 42;

    thrust::device_vector<int> input(N, 1);
    int*                       first = thrust::raw_pointer_cast(input.data());
    int*                       last  = thrust::raw_pointer_cast(input.data()) + input.size();

    nvexec::stream_context stream{};
    auto snd = ex::just(std::span{first, last}) | ex::continues_on(stream.get_scheduler())
             | nvexec::reduce(init);

    auto [result] = ex::sync_wait(std::move(snd)).value();

    REQUIRE(result == N + init);
  }

  TEST_CASE("nvexec reduce uses the passed function", "[cuda][stream][adaptors][reduce]")
  {
    constexpr int N    = 2048;
    constexpr int init = 42;

    thrust::device_vector<int> input(N, 1);
    int*                       first = thrust::raw_pointer_cast(input.data());
    int*                       last  = thrust::raw_pointer_cast(input.data()) + input.size();

    nvexec::stream_context stream{};
    auto snd = ex::just(std::span{first, last}) | ex::continues_on(stream.get_scheduler())
             | nvexec::reduce(init, minimum{});

    auto [result] = ex::sync_wait(std::move(snd)).value();

    REQUIRE(result == 1);
  }

  TEST_CASE("nvexec reduce executes on GPU", "[cuda][stream][adaptors][reduce]")
  {
    constexpr int N    = 2048;
    constexpr int init = 42;

    thrust::device_vector<int> input(N, 1);
    int*                       first = thrust::raw_pointer_cast(input.data());
    int*                       last  = thrust::raw_pointer_cast(input.data()) + input.size();

    auto is_on_gpu = [] __host__ __device__(int const left, int const right)
    {
      return nvexec::is_on_gpu() ? left + right : 0;
    };

    nvexec::stream_context stream{};
    auto snd = ex::just(std::span{first, last}) | ex::continues_on(stream.get_scheduler())
             | nvexec::reduce(init, is_on_gpu);

    auto [result] = ex::sync_wait(std::move(snd)).value();

    REQUIRE(result == N + init);
  }
}  // namespace nvexec_reduce_test
