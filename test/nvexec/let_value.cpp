#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>

#include "common.cuh"
#include "nvexec/stream_context.cuh"

namespace ex = STDEXEC;

using nvexec::is_on_gpu;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_let_value_test
{

  TEST_CASE("nvexec let_value returns a sender", "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context stream_ctx{};
    auto snd = ex::let_value(ex::schedule(stream_ctx.get_scheduler()), [] { return ex::just(); });
    STATIC_REQUIRE(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("nvexec let_value executes on GPU", "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context stream_ctx{};

    flags_storage_t flags_storage{};
    auto            flags = flags_storage.get();

    auto snd = ex::schedule(stream_ctx.get_scheduler())
             | ex::let_value(
                 [=] __host__ __device__()
                 {
                   if (is_on_gpu())
                   {
                     flags.set();
                   }
                   return ex::just();
                 });
    STDEXEC::sync_wait(std::move(snd));

    REQUIRE(flags_storage.all_set_once());
  }

  TEST_CASE("nvexec let_value accepts values on GPU", "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context stream_ctx{};

    flags_storage_t flags_storage{};
    auto            flags = flags_storage.get();

    auto snd = ex::schedule(stream_ctx.get_scheduler())
             | ex::then([] __host__ __device__() -> int { return 42; })
             | ex::let_value(
                 [=] __host__ __device__(int val)
                 {
                   if (is_on_gpu())
                   {
                     if (val == 42)
                     {
                       flags.set();
                     }
                   }
                   return ex::just();
                 });
    STDEXEC::sync_wait(std::move(snd));

    REQUIRE(flags_storage.all_set_once());
  }

  TEST_CASE("nvexec let_value accepts multiple values on GPU",
            "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context stream_ctx{};

    flags_storage_t flags_storage{};
    auto            flags = flags_storage.get();

    auto snd = ex::just(42, 4.2) | ex::continues_on(stream_ctx.get_scheduler())
             | ex::let_value(
                 [=] __host__ __device__(int i, double d)
                 {
                   if (is_on_gpu())
                   {
                     if (i == 42 && d == 4.2)
                     {
                       flags.set();
                     }
                   }
                   return ex::just();
                 });
    STDEXEC::sync_wait(std::move(snd));

    REQUIRE(flags_storage.all_set_once());
  }

  TEST_CASE("nvexec let_value returns values on GPU", "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context stream_ctx{};

    auto snd = ex::schedule(stream_ctx.get_scheduler())
             | ex::let_value([=] __host__ __device__() { return ex::just(is_on_gpu()); });
    auto const [result] = STDEXEC::sync_wait(std::move(snd)).value();

    REQUIRE(result == 1);
  }

  TEST_CASE("nvexec let_value can preceed a sender without values",
            "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context stream_ctx{};

    flags_storage_t<2> flags_storage{};
    auto               flags = flags_storage.get();

    auto snd = ex::schedule(stream_ctx.get_scheduler())
             | ex::let_value(
                 [flags] __host__ __device__()
                 {
                   if (is_on_gpu())
                   {
                     flags.set(0);
                   }

                   return ex::just();
                 })
             | a_sender(
                 [flags] __host__ __device__()
                 {
                   if (is_on_gpu())
                   {
                     flags.set(1);
                   }
                 });
    STDEXEC::sync_wait(std::move(snd));

    REQUIRE(flags_storage.all_set_once());
  }

  TEST_CASE("nvexec let_value can succeed a sender", "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context   stream_ctx{};
    nvexec::stream_scheduler sch = stream_ctx.get_scheduler();
    flags_storage_t          flags_storage{};
    auto                     flags = flags_storage.get();

    auto snd = ex::schedule(sch) | a_sender([] __host__ __device__() noexcept {})
             | ex::let_value(
                 [=] __host__ __device__()
                 {
                   if (is_on_gpu())
                   {
                     flags.set();
                   }

                   return ex::schedule(sch);
                 })
             | ::_proclaim_completes_on(sch);
    STDEXEC::sync_wait(std::move(snd));

    REQUIRE(flags_storage.all_set_once());
  }

  TEST_CASE("nvexec let_value can read a property", "[cuda][stream][adaptors][let_value]")
  {
    nvexec::stream_context   stream_ctx{};
    nvexec::stream_scheduler sch = stream_ctx.get_scheduler();
    flags_storage_t          flags_storage{};
    auto                     flags = flags_storage.get();

    auto snd = ex::starts_on(sch, nvexec::get_stream())
             | ex::then(
                 [flags] __host__ __device__(cudaStream_t stream)
                 {
                   if (is_on_gpu())
                   {
                     flags.set();
                   }
                   return stream;
                 });
    auto [stream] = STDEXEC::sync_wait(std::move(snd)).value();
    static_assert(std::same_as<decltype(+stream), cudaStream_t>);

    REQUIRE(flags_storage.all_set_once());
  }
}  // namespace nvexec_let_value_test
