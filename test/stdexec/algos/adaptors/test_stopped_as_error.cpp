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

#include <exec/sender_for.hpp>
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

  TEST_CASE("stopped_as_error returns a sender", "[adaptors][stopped_as_error]")
  {
    auto snd = ex::stopped_as_error(ex::just(11), -1);
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("stopped_as_error with environment returns a sender", "[adaptors][stopped_as_error]")
  {
    auto snd = ex::stopped_as_error(ex::just(11), -1);
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("stopped_as_error simple example", "[adaptors][stopped_as_error]")
  {
    stopped_scheduler sched;
    auto              snd = ex::stopped_as_error(ex::just(11) | ex::continues_on(sched), -1);
    auto              op  = ex::connect(std::move(snd), expect_error_receiver{-1});
    ex::start(op);
  }

  TEST_CASE("stopped_as_error can we piped", "[adaptors][stopped_as_error]")
  {
    inline_scheduler sched;
    ex::sender auto  snd = ex::just(11) | ex::continues_on(sched)
                        | ex::stopped_as_error(std::exception_ptr{});
    auto op = ex::connect(std::move(snd), expect_value_receiver{11});
    ex::start(op);
  }

  TEST_CASE("stopped_as_error can work with `just_stopped`", "[adaptors][stopped_as_error]")
  {
    ex::sender auto snd = ex::just_stopped() | ex::stopped_as_error(-1);
    auto            op  = ex::connect(std::move(snd), expect_error_receiver{-1});
    ex::start(op);
  }

  TEST_CASE("stopped_as_error can we waited on", "[adaptors][stopped_as_error]")
  {
    inline_scheduler sched;
    ex::sender auto  snd = ex::just(11) | ex::continues_on(sched)
                        | ex::stopped_as_error(std::exception_ptr{});
    wait_for_value(std::move(snd), 11);
  }

  TEST_CASE("stopped_as_error using error_code error type", "[adaptors][stopped_as_error]")
  {
    impulse_scheduler sched;  // scheduler that can send stopped signals
    ex::sender auto   snd = ex::just(11) | ex::continues_on(sched)
                        | ex::stopped_as_error(std::error_code(1, std::generic_category()));
    check_val_types<ex::__mset<pack<int>>>(snd);
    check_err_types<ex::__mset<std::error_code>>(snd);
    check_sends_stopped<false>(snd);

    auto op = ex::connect(std::move(snd), expect_value_receiver{11});
    ex::start(op);
    sched.start_next();
  }

  TEST_CASE("stopped_as_error using error_code error type, for stopped signal",
            "[adaptors][stopped_as_error]")
  {
    stopped_scheduler sched;
    std::error_code   errcode(1, std::generic_category());
    ex::sender auto   snd = ex::just(11) | ex::continues_on(sched) | ex::stopped_as_error(errcode);
    check_val_types<ex::__mset<pack<int>>>(snd);
    check_err_types<ex::__mset<std::error_code>>(snd);
    check_sends_stopped<false>(snd);

    auto op = ex::connect(std::move(snd), expect_error_receiver{errcode});
    ex::start(op);
  }

  // `stopped_as_error` is implemented in terms of `let_error`, so the tests for
  // `let_error` cover more ground.

  TEST_CASE("stopped_as_error keeps values_type from input sender", "[adaptors][stopped_as_error]")
  {
    inline_scheduler sched;
    check_val_types<ex::__mset<pack<int>>>(ex::just(23) | ex::continues_on(sched)
                                           | ex::stopped_as_error(-1));
    check_val_types<ex::__mset<pack<double>>>(ex::just(std::numbers::pi) | ex::continues_on(sched)
                                              | ex::stopped_as_error(-1));
  }

  TEST_CASE("stopped_as_error keeps error_types from input sender", "[adaptors][stopped_as_error]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{-1};

    check_err_types<ex::__mset<>>(ex::just(11) | ex::continues_on(sched1)
                                  | ex::stopped_as_error(std::exception_ptr{}));
    check_err_types<ex::__mset<std::exception_ptr>>(ex::just(13) | ex::continues_on(sched2)
                                                    | ex::stopped_as_error(std::exception_ptr{}));

    check_err_types<ex::__mset<int, std::exception_ptr>>(
      ex::just(13) | ex::continues_on(sched3) | ex::stopped_as_error(std::exception_ptr{}));
  }

  TEST_CASE("stopped_as_error can add more types to error_types", "[adaptors][stopped_as_error]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{-1};

    check_err_types<ex::__mset<>>(ex::just(11) | ex::continues_on(sched1)
                                  | ex::stopped_as_error(-1));
    check_err_types<ex::__mset<std::exception_ptr, int>>(ex::just(13) | ex::continues_on(sched2)
                                                         | ex::stopped_as_error(-1));

    check_err_types<ex::__mset<int>>(ex::just(13) | ex::continues_on(sched3)
                                     | ex::stopped_as_error(-1));

    check_err_types<ex::__mset<>>(ex::just(11) | ex::continues_on(sched1) | ex::stopped_as_error(-1)
                                  | ex::stopped_as_error(std::string{"err"}));
  }

  TEST_CASE("stopped_as_error overrides sends_stopped to false", "[adaptors][stopped_as_error]")
  {
    inline_scheduler  sched1{};
    error_scheduler   sched2{};
    stopped_scheduler sched3{};

    check_sends_stopped<false>(ex::just(1) | ex::continues_on(sched1) | ex::stopped_as_error(-1));
    check_sends_stopped<false>(ex::just(2) | ex::continues_on(sched2) | ex::stopped_as_error(-1));
    check_sends_stopped<false>(ex::just(3) | ex::continues_on(sched3) | ex::stopped_as_error(-1));
  }

  // Return a different sender when we invoke this custom defined stopped_as_error implementation
  struct stopped_as_error_test_domain
  {
    template <exec::sender_for<ex::stopped_as_error_t> Sender>
    static auto transform_sender(ex::set_value_t, Sender&& sndr, auto const & env)
    {
      auto next_sndr = ex::stopped_as_error.transform_sender(ex::set_value,
                                                             static_cast<Sender&&>(sndr),
                                                             env);
      return std::move(next_sndr)
           | ex::let_error([](auto) noexcept { return ex::just_error(-114514); });
    }
  };

  TEST_CASE("stopped_as_error can be customized", "[adaptors][stopped_as_error]")
  {
    basic_inline_scheduler<stopped_as_error_test_domain> sched;
    auto snd = ex::just_stopped() | ex::continues_on(sched) | ex::stopped_as_error(-1);
    auto op  = ex::connect(std::move(snd), expect_error_receiver{-114514});
    ex::start(op);
  }

  TEST_CASE("stopped_as_error reports the completion scheduler of the child channel that feeds "
            "each channel",
            "[adaptors][stopped_as_error]")
  {
    ex::run_loop loop1, loop2, loop3;
    auto         sch1 = loop1.get_scheduler();
    auto         sch2 = loop2.get_scheduler();
    auto         sch3 = loop3.get_scheduler();

    SECTION("with a child that can complete on every channel")
    {
      auto sndr = make_per_channel_scheduler_sender(sch1, sch2, sch3);
      auto snd  = sndr | ex::stopped_as_error(-1);
      CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd)) == sch1);
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_error_t, decltype(snd)>);
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_stopped_t, decltype(snd)>);
    }

    SECTION("with a child that only completes with stopped")
    {
      ex::prop env{ex::get_start_scheduler, sch1};
      auto     snd = ex::just_stopped() | ex::stopped_as_error(-1);
      CHECK(ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(snd), env) == sch1);
    }
  }

  TEST_CASE("stopped_as_error gives its child the receiver's environment forwarded",
            "[adaptors][stopped_as_error]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::stopped_as_error(ex::read_env(fwd_query), 42);
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::stopped_as_error(ex::read_env(local_query), 42);
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }
}  // namespace
