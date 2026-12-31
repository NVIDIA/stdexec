/*
 * Copyright (c) 2026 Archit Singh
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

#include <test_common/catch2.hpp>
#include <test_common/receivers.hpp>
#include <test_common/type_helpers.hpp>

#include <stdexec/execution.hpp>

#include <exec/if_then_else.hpp>
#include <exec/sender_for.hpp>
#include <exec/split.hpp>
#include <exec/variant_sender.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <concepts>
#  include <exception>
#  include <memory>
#  include <tuple>
#  include <utility>
#  include <variant>
#endif

namespace
{
  using namespace STDEXEC;

  struct branch_domain
  {
    template <exec::sender_for<exec::if_then_else_t> Sender, class Env>
    auto transform_sender(start_t, Sender &&, Env const &) const noexcept
    {
      return just(42);
    }
  };

  TEST_CASE("a domain can customize if_then_else before either branch runs", "[if_then_else]")
  {
    auto work   = just() | exec::if_then_else([] { return true; }, then([] {}), then([] {}));
    auto env    = prop(get_domain, branch_domain{});
    auto result = transform_sender(std::move(work), env);
    STATIC_REQUIRE(std::same_as<decltype(result), decltype(just(42))>);
  }

  TEST_CASE("if_then_else does not retain a second copy of the input", "[if_then_else]")
  {
    struct payload
    {
      char data[4096];
    };

    auto work = exec::if_then_else(
      just(payload{}),
      [](payload const &) { return true; },
      then([](payload &&) {}),
      then([](payload &&) {}));
    using op_t = connect_result_t<decltype(work), empty_recv::recv0>;
    STATIC_REQUIRE(sizeof(op_t) < 2 * sizeof(payload));
  }

  struct track_apply : sender_adaptor_closure<track_apply>
  {
    int &calls;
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
              | exec::if_then_else([](auto const &p, int n) { return *p > n; },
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

  TEST_CASE("if_then_else passes decayed copies of lvalues to the branches", "[if_then_else]")
  {
    auto branch = then(
      [](auto &&val)
      {
        STATIC_REQUIRE(std::same_as<decltype(val), int &&>);
        return val;
      });
    // split sends its results as const lvalues
    auto work = just(42) | exec::split()
              | exec::if_then_else([](int const &) { return true; }, branch, branch);
    auto [result] = sync_wait(std::move(work)).value();
    CHECK(result == 42);
  }

  TEST_CASE("if_then_else destroys the predecessor before the branch runs", "[if_then_else]")
  {
    auto               token = std::make_shared<int>(0);
    std::weak_ptr<int> weak  = token;

    auto work = just() | then([token = std::move(token)] { return 1; })
              | exec::if_then_else([&](int) { return !weak.expired(); },
                                   then([&](int) { return weak.expired(); }),
                                   then([](int) { return false; }));
    auto [result] = sync_wait(std::move(work)).value();
    CHECK(result);
  }

  TEST_CASE("if_then_else has an exception completion only if something can throw",
            "[if_then_else]")
  {
    auto nothrow = just(1)
                 | exec::if_then_else([](int) noexcept { return true; },
                                      then([](int) noexcept { return 1; }),
                                      then([](int) noexcept { return true; }));
    check_val_types<__mset<pack<int>, pack<bool>>>(nothrow);
    check_err_types<__mset<>>(nothrow);

    auto throws = just(1)
                | exec::if_then_else([](int) { return true; },
                                     then([](int) noexcept { return 1; }),
                                     then([](int) noexcept { return true; }));
    check_err_types<__mset<std::exception_ptr>>(throws);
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
