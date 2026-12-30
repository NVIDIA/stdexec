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

#include "exec/fork_join.hpp"
#include "exec/just_from.hpp"
#include "exec/select.hpp"
#include "exec/sender_for.hpp"
#include "test_common/senders.hpp"
#include "test_common/type_helpers.hpp"
#include <memory>
#include <test_common/catch2.hpp>

using namespace STDEXEC;

namespace
{
  struct select_domain
  {
    template <exec::sender_for<exec::select_t> Sender, class Env>
    auto transform_sender(start_t, Sender &&sndr, Env const &) const noexcept
    {
      return just(STDEXEC::__get<1>(sndr));
    }
  };

  TEST_CASE("one select customization can inspect different index lists", "[adaptors][select]")
  {
    auto first      = exec::select<0>(just(1, 2));
    auto both       = just(1, 2) | exec::select<1, 0>();
    auto domain_env = prop(get_domain, select_domain{});
    auto a          = transform_sender(std::move(first), domain_env);
    auto b          = transform_sender(std::move(both), domain_env);
    STATIC_REQUIRE(std::same_as<decltype(a), decltype(just(std::index_sequence<0>{}))>);
    STATIC_REQUIRE(std::same_as<decltype(b), decltype(just(std::index_sequence<1, 0>{}))>);
  }

  TEST_CASE("select preserves references and projects each value completion", "[adaptors][select]")
  {
    using input    = a_sender_of<set_value_t(int &, double, char const &),
                                 set_value_t(int, long, float),
                                 set_error_t(int),
                                 set_stopped_t()>;
    using output   = result_of_t<exec::select<2, 0>, input>;
    using expected = completion_signatures<set_value_t(char const &, int &),
                                           set_value_t(float, int),
                                           set_error_t(int),
                                           set_stopped_t()>;
    STATIC_REQUIRE(set_equivalent<completion_signatures_of_t<output, env<>>, expected>);
  }

  TEST_CASE("select requires distinct indices valid for every value completion",
            "[adaptors][select]")
  {
    using input = a_sender_of<set_value_t(int), set_value_t(int, double)>;
    STATIC_REQUIRE_FALSE(sender_in<result_of_t<exec::select<1>, input>, env<>>);
    STATIC_REQUIRE_FALSE(sender_in<decltype(exec::select<0, 0>(just(42))), env<>>);
    STATIC_REQUIRE_FALSE(sender_in<decltype(exec::select<0>(just())), env<>>);
  }

  TEST_CASE("select forwards lvalues without copying", "[adaptors][select]")
  {
    int  value  = 1;
    auto source = exec::just_from([&](auto sink) noexcept { return sink(0, value); });
    auto result = sync_wait(std::move(source) | exec::select<1>()
                            | then([](int &x) noexcept { ++x; }));
    REQUIRE(result);
    CHECK(value == 2);
  }

  TEST_CASE("select reorders move-only values", "[adaptors][select]")
  {
    auto result = sync_wait(
      exec::select<2, 0>(just(std::make_unique<int>(3), 4, std::make_unique<int>(5))));
    REQUIRE(result);
    auto &[a, b] = *result;
    REQUIRE(a);
    REQUIRE(b);
    CHECK(*a == 5);
    CHECK(*b == 3);
  }

  TEST_CASE("select with no indices discards the values", "[adaptors][select]")
  {
    auto result = sync_wait(just(42) | exec::select<>());
    STATIC_REQUIRE(std::same_as<decltype(result), std::optional<std::tuple<>>>);
    CHECK(result);
    CHECK(sync_wait(just() | exec::select<>()));
  }

  TEST_CASE("select leaves error and stopped completions alone", "[adaptors][select]")
  {
    auto stopped = sync_wait(just_stopped() | exec::select<1>()
                             | upon_stopped([]() noexcept { return 42; }));
    REQUIRE(stopped);
    CHECK(std::get<0>(*stopped) == 42);
    auto result = sync_wait(just_error(7) | exec::select<1>()
                            | upon_error([](int e) noexcept { return e; }));
    REQUIRE(result);
    CHECK(std::get<0>(*result) == 7);
  }

  TEST_CASE("select gives each fork_join branch the values it needs", "[adaptors][select]")
  {
    auto sndr = just(3, 4, 5, 6)
              | exec::fork_join(exec::select<0>(),
                                exec::select<1, 2, 3>()
                                  | then([](int x, int y, int z) noexcept { return x + y + z; }));
    auto result = sync_wait(std::move(sndr));
    REQUIRE(result);
    CHECK(*result == std::tuple{3, 15});
  }
}  // namespace
