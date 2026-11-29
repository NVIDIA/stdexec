#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>

#include "common.cuh"
#include "nvexec/stream/common.cuh"
#include "nvexec/stream_context.cuh"

namespace ex = STDEXEC;

using nvexec::is_on_gpu;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_when_all_test
{
  inline constexpr struct value_query_t : ex::forwarding_query_t
  {
    template <class Env>
    auto operator()(Env const & env) const noexcept -> decltype(env.query(*this))
    {
      return env.query(*this);
    }
  } value_query;

  TEST_CASE("nvexec when_all returns a sender", "[cuda][stream][adaptors][when_all]")
  {
    nvexec::stream_context stream_ctx{};
    auto                   snd = ex::when_all(ex::schedule(stream_ctx.get_scheduler()),
                            ex::schedule(stream_ctx.get_scheduler()));
    STATIC_REQUIRE(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("nvexec when_all works", "[cuda][stream][adaptors][when_all]")
  {
    nvexec::stream_context stream_ctx{};

    flags_storage_t<2> flags_storage{};
    auto               flags = flags_storage.get();

    auto snd = ex::when_all(ex::schedule(stream_ctx.get_scheduler())
                              | ex::then(
                                [=] __host__ __device__()
                                {
                                  if (is_on_gpu())
                                  {
                                    flags.set(0);
                                  }
                                }),
                            ex::schedule(stream_ctx.get_scheduler())
                              | ex::then(
                                [=] __host__ __device__()
                                {
                                  if (is_on_gpu())
                                  {
                                    flags.set(1);
                                  }
                                }));
    STDEXEC::sync_wait(std::move(snd));

    REQUIRE(flags_storage.all_set_once());
  }

  TEST_CASE("nvexec when_all returns values", "[cuda][stream][adaptors][when_all]")
  {
    nvexec::stream_context stream_ctx{};

    auto snd      = ex::when_all(ex::schedule(stream_ctx.get_scheduler())
                              | ex::then([] __host__ __device__() { return is_on_gpu() * 24; }),
                            ex::schedule(stream_ctx.get_scheduler())
                              | ex::then([] __host__ __device__() { return is_on_gpu() * 42; }));
    auto [v1, v2] = STDEXEC::sync_wait(std::move(snd)).value();

    REQUIRE(v1 == 24);
    REQUIRE(v2 == 42);
  }

  TEST_CASE("nvexec when_all supports environment-dependent senders",
            "[cuda][stream][adaptors][when_all]")
  {
    nvexec::stream_context stream_ctx{};

    auto child = ex::read_env(value_query) | ex::continues_on(stream_ctx.get_scheduler());
    auto snd   = ex::when_all(std::move(child)) | ex::write_env(ex::prop{value_query, 42});

    auto [value] = STDEXEC::sync_wait(std::move(snd)).value();

    REQUIRE(value == 42);
  }

  TEST_CASE("nvexec when_all with many senders", "[cuda][stream][adaptors][when_all]")
  {
    nvexec::stream_context stream_ctx{};

    auto snd                  = ex::when_all(ex::schedule(stream_ctx.get_scheduler())
                              | ex::then([] __host__ __device__() { return is_on_gpu() * 1; }),
                            ex::schedule(stream_ctx.get_scheduler())
                              | ex::then([] __host__ __device__() { return is_on_gpu() * 2; }),
                            ex::schedule(stream_ctx.get_scheduler())
                              | ex::then([] __host__ __device__() { return is_on_gpu() * 3; }),
                            ex::schedule(stream_ctx.get_scheduler())
                              | ex::then([] __host__ __device__() { return is_on_gpu() * 4; }),
                            ex::schedule(stream_ctx.get_scheduler())
                              | ex::then([] __host__ __device__() { return is_on_gpu() * 5; }));
    auto [v1, v2, v3, v4, v5] = STDEXEC::sync_wait(std::move(snd)).value();

    REQUIRE(v1 == 1);
    REQUIRE(v2 == 2);
    REQUIRE(v3 == 3);
    REQUIRE(v4 == 4);
    REQUIRE(v5 == 5);
  }

  TEST_CASE("nvexec when_all works with unknown senders", "[cuda][stream][adaptors][when_all]")
  {
    nvexec::stream_context stream_ctx{};
    auto                   sch = stream_ctx.get_scheduler();

    auto snd = ex::when_all(
      ex::schedule(sch) | ex::then([] __host__ __device__() -> int { return is_on_gpu() * 24; }),
      ex::schedule(sch) | a_sender([] __host__ __device__() -> int { return is_on_gpu() * 42; }));
    auto [v1, v2] = STDEXEC::sync_wait(std::move(snd)).value();

    REQUIRE(v1 == 24);
    REQUIRE(v2 == 42);
  }
}  // namespace nvexec_when_all_test
