#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#include <type_traits>

#include "common.cuh"
#include "nvexec/stream_context.cuh"

namespace ex = STDEXEC;

using nvexec::is_on_gpu;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_upon_stopped_test
{
  struct move_only_stopped_handler
  {
    move_only_stopped_handler()                                  = default;
    move_only_stopped_handler(move_only_stopped_handler const &) = delete;

    STDEXEC_ATTRIBUTE(host, device)
    move_only_stopped_handler(move_only_stopped_handler &&) = default;

    STDEXEC_ATTRIBUTE(host, device) auto operator()() const -> int
    {
      return 42;
    }
  };

  static_assert(std::is_trivially_copyable_v<move_only_stopped_handler>);
  static_assert(!std::is_copy_constructible_v<move_only_stopped_handler>);

  struct move_only_result
  {
    STDEXEC_ATTRIBUTE(host, device)
    explicit move_only_result(int value) noexcept
      : value_(value)
    {}

    STDEXEC_ATTRIBUTE(host, device)
    move_only_result(move_only_result &&other) noexcept
      : value_(other.value_)
    {
      other.value_ = 0;
    }

    move_only_result(move_only_result const &) = delete;

    STDEXEC_ATTRIBUTE(host, device)
    ~move_only_result() = default;

    STDEXEC_ATTRIBUTE(host, device)
    auto value() const noexcept -> int
    {
      return value_;
    }

   private:
    int value_;
  };

  TEST_CASE("nvexec upon_stopped advertises CUDA launch errors",
            "[cuda][stream][adaptors][upon_stopped]")
  {
    auto fun = [] __host__ __device__() noexcept {};
    // The sender as the stream domain customizes it
    ex::__facade::__sender snd{nvexec::_strm::upon_stopped_t(),
                               std::move(fun),
                               a_sender_of<ex::set_stopped_t()>{}};

    check_err_types<ex::__mset<cudaError_t>>(snd);
  }

  TEST_CASE("nvexec upon_stopped returns a sender", "[cuda][stream][adaptors][upon_stopped]")
  {
    nvexec::stream_context stream_ctx{};

    auto snd = ex::just_stopped() | ex::continues_on(stream_ctx.get_scheduler())
             | ex::upon_stopped([] { return ex::just(); });
    STATIC_REQUIRE(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("nvexec upon_stopped executes on GPU", "[cuda][stream][adaptors][upon_stopped]")
  {
    nvexec::stream_context stream_ctx{};

    flags_storage_t flags_storage{};
    auto            flags = flags_storage.get();

    auto snd = ex::just_stopped() | ex::continues_on(stream_ctx.get_scheduler())
             | ex::upon_stopped(
                 [=] __host__ __device__()
                 {
                   if (is_on_gpu())
                   {
                     flags.set();
                   }
                 });
    STDEXEC::sync_wait(std::move(snd));

    REQUIRE(flags_storage.all_set_once());
  }

  TEST_CASE("nvexec upon_stopped supports move-only function objects",
            "[cuda][stream][adaptors][upon_stopped]")
  {
    nvexec::stream_context stream_ctx{};

    auto snd = ex::just_stopped() | ex::continues_on(stream_ctx.get_scheduler())
             | ex::upon_stopped(move_only_stopped_handler{});
    auto const [result] = STDEXEC::sync_wait(std::move(snd)).value();

    REQUIRE(result == 42);
  }

  TEST_CASE("nvexec upon_stopped moves its result", "[cuda][stream][adaptors][upon_stopped]")
  {
    nvexec::stream_context stream_ctx{};

    auto snd = ex::just_stopped() | ex::continues_on(stream_ctx.get_scheduler())
             | ex::upon_stopped([] __host__ __device__() { return move_only_result{42}; });

    auto [result] = STDEXEC::sync_wait(std::move(snd)).value();

    REQUIRE(result.value() == 42);
  }

  TEST_CASE("nvexec upon_stopped can return a reference", "[cuda][stream][adaptors][upon_stopped]")
  {
    nvexec::stream_context stream_ctx{};

    int *data{};
    STDEXEC_TRY_CUDA_API(cudaMallocManaged(&data, sizeof(int)));
    *data = 0;

    auto snd = ex::just_stopped() | ex::continues_on(stream_ctx.get_scheduler())
             | ex::upon_stopped([data] __host__ __device__() -> int & { return *data; })
             | ex::then([] __host__ __device__(int &ref) { ref = 11; });
    STDEXEC::sync_wait(std::move(snd));

    int const result = *data;
    STDEXEC_ASSERT_CUDA_API(cudaFree(data));
    REQUIRE(result == 11);
  }
}  // namespace nvexec_upon_stopped_test
