#include <nvexec/nvtx.cuh>
#include <nvexec/stream_context.cuh>
#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>

namespace ex = STDEXEC;

// Not an anonymous namespace: TEST_CASE adds one, and nvcc can't compile kernels
// that use a type from an anonymous namespace nested in another.
namespace nvexec_nvtx_test
{
  TEST_CASE("nvexec nvtx preserves names for lvalue senders", "[cuda][stream][nvtx]")
  {
    nvexec::stream_context stream_ctx{};
    auto snd = ex::schedule(stream_ctx.get_scheduler()) | nvexec::nvtx::push("test");

    ex::sync_wait(snd);

    auto const& [tag, name, child] = snd;
    CHECK(name == "test");
  }
}  // namespace nvexec_nvtx_test
