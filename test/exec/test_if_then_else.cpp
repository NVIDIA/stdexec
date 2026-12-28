// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <test_common/catch2.hpp>

#include <stdexec/execution.hpp>

#include <exec/if_then_else.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <memory>
#  include <tuple>
#  include <utility>
#  include <variant>
#endif

namespace
{
  using namespace STDEXEC;

  struct track_apply : sender_adaptor_closure<track_apply>
  {
    int& calls;
    int  offset;

    template <sender S>
    auto operator()(S sndr) &&
    {
      ++calls;
      return then(std::move(sndr), [n = offset](int i) { return i + n; });
    }
  };

  TEST_CASE("if_then_else only applies the selected adaptor at run time", "[if_then_else]")
  {
    for (int value: {1, 2})
    {
      int  predicates = 0, yes = 0, no = 0;
      auto work = just(value)
                | exec::if_then_else(
                    [&](int i)
                    {
                      ++predicates;
                      return i % 2 == 0;
                    },
                    track_apply{{}, yes, 10},
                    track_apply{{}, no, 20});
      CHECK(predicates == 0);
      CHECK(yes + no == 0);
      auto [result]   = sync_wait(std::move(work)).value();
      bool const even = value == 2;
      CHECK(result == (even ? 12 : 21));
      CHECK(predicates == 1);
      CHECK(yes == (even ? 1 : 0));
      CHECK(no == (even ? 0 : 1));
    }
  }

  TEST_CASE("if_then_else forwards multiple values after inspecting move-only data",
            "[if_then_else]")
  {
    auto work = just(std::make_unique<int>(42), 3)
              | exec::if_then_else([](auto const & p, int n) { return *p > n; },
                                   then([extra = std::make_unique<int>(1)](auto p, int n)
                                        { return *p + n + *extra; }),
                                   then([](auto p, int n) { return *p - n; }));
    auto [result] = sync_wait(std::move(work)).value();
    CHECK(result == 46);
  }

  TEST_CASE("if_then_else supports different branch results", "[if_then_else]")
  {
    auto work = just()
              | exec::if_then_else([] { return false; },
                                   then([] { return 42; }),
                                   then([] { return true; }));
    auto result = sync_wait_with_variant(std::move(work)).value();
    CHECK(std::get<0>(std::get<std::tuple<bool>>(result)));
  }

  TEST_CASE("if_then_else bypasses the predicate on stop", "[if_then_else]")
  {
    using source_t = exec::variant_sender<decltype(just()), decltype(just_stopped())>;
    bool called    = false;
    auto pred      = [&]
    {
      called = true;
      return true;
    };
    auto work = source_t{just_stopped()} | exec::if_then_else(pred, then([] {}), then([] {}));
    CHECK_FALSE(sync_wait(std::move(work)).has_value());
    CHECK_FALSE(called);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("if_then_else propagates predicate exceptions before applying either branch",
            "[if_then_else]")
  {
    int  calls = 0;
    auto work  = just(1)
              | exec::if_then_else([](int) -> bool { throw 42; },
                                   track_apply{{}, calls, 10},
                                   track_apply{{}, calls, 20});
    CHECK_THROWS_AS(sync_wait(std::move(work)), int);
    CHECK(calls == 0);
  }
#endif
}  // namespace
