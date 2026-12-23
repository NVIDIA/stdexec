/*
 * Copyright (c) 2022 Lucian Radu Teodorescu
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
#include <catch2/catch_all.hpp>

#include <stdexec/execution.hpp>

#include <test_common/forwarding_queries.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <numbers>
#endif

namespace ex = STDEXEC;

namespace
{
  struct potentially_throwing_query
  {
    constexpr auto operator()(ex::__ignore) const noexcept(false) -> int
    {
      return 42;
    }
  };

  TEST_CASE("stopped_as_optional returns a sender", "[adaptors][stopped_as_optional]")
  {
    auto snd = ex::stopped_as_optional(ex::just(11));
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("stopped_as_optional with environment returns a sender",
            "[adaptors][stopped_as_optional]")
  {
    auto snd = ex::stopped_as_optional(ex::just(11));
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("stopped_as_optional simple example", "[adaptors][stopped_as_optional]")
  {
    stopped_scheduler sched;
    auto              snd = ex::stopped_as_optional(ex::just(11) | ex::continues_on(sched));
    auto              op = ex::connect(std::move(snd), expect_value_receiver{std::optional<int>{}});
    ex::start(op);
  }

  TEST_CASE("stopped_as_optional can we waited on", "[adaptors][stopped_as_optional]")
  {
    ex::sender auto snd = ex::just(11) | ex::stopped_as_optional();
    wait_for_value(std::move(snd), std::optional<int>{11});
  }

  // [exec.adapt.obj]/4: a pipeable sender adaptor object that accepts only one
  // argument is a pipeable sender adaptor closure object.
  TEST_CASE("stopped_as_optional is a sender adaptor closure object",
            "[adaptors][stopped_as_optional]")
  {
    STATIC_REQUIRE(ex::__sender_adaptor_closure<ex::stopped_as_optional_t>);
    STATIC_REQUIRE(std::same_as<decltype(ex::stopped_as_optional()), ex::stopped_as_optional_t>);

    ex::sender auto snd = ex::just(11) | ex::stopped_as_optional;
    wait_for_value(std::move(snd), std::optional<int>{11});

    stopped_scheduler sched;
    auto stopped_snd = ex::just(11) | (ex::continues_on(sched) | ex::stopped_as_optional);
    auto op = ex::connect(std::move(stopped_snd), expect_value_receiver{std::optional<int>{}});
    ex::start(op);
  }

  TEST_CASE("stopped_as_optional works with multi-value senders", "[adaptors][stopped_as_optional]")
  {
    auto snd = ex::just(3, 0.1415) | ex::stopped_as_optional();
    wait_for_value(std::move(snd),
                   std::optional<std::tuple<int, double>>{
                     std::tuple{3, 0.1415}
    });
  }

  TEST_CASE("stopped_as_optional shall not work with senders that have multiple alternatives",
            "[adaptors][stopped_as_optional]")
  {
    ex::sender auto in_snd = ex::read_env(potentially_throwing_query{})
                           | ex::let_error([](std::exception_ptr)
                                           { return ex::just(std::string{"err"}); });
    check_val_types<ex::__mset<pack<int>, pack<std::string>>>(std::move(in_snd));
    using snd_t = decltype(std::move(in_snd) | ex::stopped_as_optional());
    static_assert(!ex::sender_to<snd_t, expect_error_receiver<>>);
  }

  TEST_CASE("stopped_as_optional forwards errors", "[adaptors][stopped_as_optional]")
  {
    error_scheduler sched;
    ex::sender auto snd = ex::just(13) | ex::continues_on(sched) | ex::stopped_as_optional();
    auto            op  = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
  }

  TEST_CASE("stopped_as_optional doesn't forward cancellation", "[adaptors][stopped_as_optional]")
  {
    stopped_scheduler sched;
    ex::sender auto   snd = ex::just(13) | ex::continues_on(sched) | ex::stopped_as_optional();
    wait_for_value(std::move(snd), std::optional<int>{});
  }

  TEST_CASE("stopped_as_optional adds std::optional to values_type",
            "[adaptors][stopped_as_optional]")
  {
    check_val_types<ex::__mset<pack<std::optional<int>>>>(ex::just(23) | ex::stopped_as_optional());
    check_val_types<ex::__mset<pack<std::optional<double>>>>(ex::just(std::numbers::pi)
                                                             | ex::stopped_as_optional());
  }

  TEST_CASE("stopped_as_optional keeps error_types from input sender",
            "[adaptors][stopped_as_optional]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{-1};

    check_err_types<ex::__mset<>>(ex::just(11) | ex::continues_on(sched1)
                                  | ex::stopped_as_optional());
    check_err_types<ex::__mset<std::exception_ptr>>(ex::just(13) | ex::continues_on(sched2)
                                                    | ex::stopped_as_optional());

    check_err_types<ex::__mset<int>>(ex::just(13) | ex::continues_on(sched3)
                                     | ex::stopped_as_optional());
  }

  TEST_CASE("stopped_as_optional overrides sends_stopped to false",
            "[adaptors][stopped_as_optional]")
  {
    inline_scheduler  sched1{};
    error_scheduler   sched2{};
    stopped_scheduler sched3{};

    check_sends_stopped<false>(ex::just(1) | ex::continues_on(sched1) | ex::stopped_as_optional());
    check_sends_stopped<false>(ex::just(2) | ex::continues_on(sched2) | ex::stopped_as_optional());
    check_sends_stopped<false>(ex::just(3) | ex::continues_on(sched3) | ex::stopped_as_optional());
  }

  TEST_CASE("stopped_as_optional reports the completion scheduler of the child channel that "
            "feeds each channel",
            "[adaptors][stopped_as_optional]")
  {
    ex::run_loop loop1, loop2, loop3;
    auto         sch1 = loop1.get_scheduler();
    auto         sch2 = loop2.get_scheduler();
    auto         sch3 = loop3.get_scheduler();

    SECTION("with a child that can complete on every channel")
    {
      auto sndr = make_per_channel_scheduler_sender(sch1, sch2, sch3);
      auto snd  = sndr | ex::stopped_as_optional();
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_value_t, decltype(snd)>);
      CHECK(ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(snd)) == sch2);
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_stopped_t, decltype(snd)>);
    }

    SECTION("with a child that only completes with a value or stopped")
    {
      ex::prop env{ex::get_start_scheduler, sch1};
      auto     snd = ex::just(42) | ex::stopped_as_optional();
      CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd), env) == sch1);
    }
  }

  TEST_CASE("stopped_as_optional gives its child the receiver's environment forwarded",
            "[adaptors][stopped_as_optional]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::stopped_as_optional(ex::read_env(fwd_query));
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::stopped_as_optional(ex::read_env(local_query));
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }
}  // namespace
