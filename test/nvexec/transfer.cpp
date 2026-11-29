#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>

#include "common.cuh"
#include "exec/single_thread_context.hpp"
#include "nvexec/stream_context.cuh"

namespace ex = STDEXEC;

using nvexec::is_on_gpu;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_transfer_test
{

  TEST_CASE("nvexec continues_on to stream context returns a sender",
            "[cuda][stream][adaptors][continues_on]")
  {
    nvexec::stream_context      stream_ctx{};
    exec::single_thread_context cpu_ctx{};
    auto                        cpu = cpu_ctx.get_scheduler();
    nvexec::stream_scheduler    gpu = stream_ctx.get_scheduler();

    auto snd = ex::schedule(cpu) | ex::continues_on(gpu);
    STATIC_REQUIRE(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("nvexec continues_on from stream context returns a sender",
            "[cuda][stream][adaptors][continues_on]")
  {
    nvexec::stream_context stream_ctx{};

    exec::single_thread_context cpu_ctx{};
    auto                        cpu = cpu_ctx.get_scheduler();
    nvexec::stream_scheduler    gpu = stream_ctx.get_scheduler();

    auto snd = ex::schedule(gpu)  //
             | ex::continues_on(cpu);

    STATIC_REQUIRE(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("nvexec continues_on changes context to GPU", "[cuda][stream][adaptors][continues_on]")
  {
    nvexec::stream_context stream_ctx{};

    exec::single_thread_context cpu_ctx{};
    auto                        cpu = cpu_ctx.get_scheduler();
    nvexec::stream_scheduler    gpu = stream_ctx.get_scheduler();

    auto snd = ex::schedule(cpu)  //
             | ex::then(
                 [=] __host__ __device__()
                 {
                   if (!is_on_gpu())
                   {
                     return 1;
                   }
                   return 0;
                 })
             | ex::continues_on(gpu)  //
             | ex::then(
                 [=] __host__ __device__(int val) -> int
                 {
                   if (is_on_gpu() && val == 1)
                   {
                     return 2;
                   }
                   return 0;
                 });

    auto const [result] = STDEXEC::sync_wait(std::move(snd)).value();
    REQUIRE(result == 2);
  }

  TEST_CASE("nvexec continues_on changes context from GPU",
            "[cuda][stream][adaptors][continues_on]")
  {
    nvexec::stream_context stream_ctx{};

    exec::single_thread_context cpu_ctx{};
    auto                        cpu = cpu_ctx.get_scheduler();
    nvexec::stream_scheduler    gpu = stream_ctx.get_scheduler();

    auto snd = ex::schedule(gpu)  //
             | ex::then(
                 [=] __host__ __device__()
                 {
                   if (is_on_gpu())
                   {
                     return 1;
                   }
                   return 0;
                 })
             | ex::continues_on(cpu)  //
             | ex::then(
                 [=] __host__ __device__(int val) -> int
                 {
                   if (!is_on_gpu() && val == 1)
                   {
                     return 2;
                   }
                   return 0;
                 });

    auto const [result] = STDEXEC::sync_wait(std::move(snd)).value();
    REQUIRE(result == 2);
  }

  TEST_CASE("nvexec just/continues_on changes context to GPU",
            "[cuda][stream][adaptors][continues_on]")
  {
    nvexec::stream_context   stream_ctx{};
    nvexec::stream_scheduler gpu = stream_ctx.get_scheduler();

    auto snd = ex::just(42) | ex::continues_on(gpu)  //
             | ex::then(
                 [=] __host__ __device__(int i)
                 {
                   if (is_on_gpu() && i == 42)
                   {
                     return true;
                   }
                   return false;
                 });

    auto const [result] = STDEXEC::sync_wait(std::move(snd)).value();
    REQUIRE(result == true);
  }

  TEST_CASE("nvexec just/continues_on supports move-only types",
            "[cuda][stream][adaptors][continues_on]")
  {
    nvexec::stream_context   stream_ctx{};
    nvexec::stream_scheduler gpu = stream_ctx.get_scheduler();

    auto snd = ex::just(move_only_t{42}) | ex::continues_on(gpu)  //
             | ex::then([=] __host__ __device__(move_only_t&& val) noexcept
                        { return is_on_gpu() && val.contains(42); });

    auto const [result] = STDEXEC::sync_wait(std::move(snd)).value();
    REQUIRE(result == true);
  }

  TEST_CASE("nvexec continues_on supports move-only types",
            "[cuda][stream][adaptors][continues_on]")
  {
    nvexec::stream_context stream_ctx{};

    exec::single_thread_context cpu_ctx{};
    auto                        cpu = cpu_ctx.get_scheduler();
    nvexec::stream_scheduler    gpu = stream_ctx.get_scheduler();

    auto snd = ex::schedule(gpu)                                               //
             | ex::then([] __host__ __device__() { return move_only_t{42}; })  //
             | ex::continues_on(cpu)                                           //
             | ex::then([=] __host__ __device__(move_only_t val) noexcept
                        { return !is_on_gpu() && val.contains(42); });

    auto const [result] = STDEXEC::sync_wait(std::move(snd)).value();
    REQUIRE(result == true);
  }
}  // namespace nvexec_transfer_test
