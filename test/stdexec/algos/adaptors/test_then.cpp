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

namespace ex = STDEXEC;

// Check that the `then` algorithm is correctly forwarding the
// __get_completion_behavior query:
static_assert(
  ex::__completes_inline<ex::set_value_t, decltype(ex::get_env(ex::just() | ex::then([] {})))>);

namespace
{
  TEST_CASE("then returns a sender", "[adaptors][then]")
  {
    auto snd = ex::then(ex::just(), [] {});
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("then with environment returns a sender", "[adaptors][then]")
  {
    auto snd = ex::then(ex::just(), [] {});
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("then simple example", "[adaptors][then]")
  {
    bool called{false};
    auto snd = ex::then(ex::just(), [&] { called = true; });
    auto op  = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
    // The receiver checks that it's called
    // we also check that the function was invoked
    CHECK(called);
  }

  TEST_CASE("then can be piped", "[adaptors][then]")
  {
    ex::sender auto snd = ex::just() | ex::then([] {});
    (void) snd;
  }

  TEST_CASE("then returning void can we waited on", "[adaptors][then]")
  {
    ex::sender auto snd = ex::just() | ex::then([] {});
    ex::sync_wait(std::move(snd));
  }

  TEST_CASE("then can be used to transform the value", "[adaptors][then]")
  {
    auto snd = ex::just(13) | ex::then([](int x) -> int { return 2 * x + 1; });
    wait_for_value(std::move(snd), 27);
  }

  TEST_CASE("then can be used to change the value type", "[adaptors][then]")
  {
    auto snd = ex::just(3) | ex::then([](int x) -> double { return x + 0.1415; });
    wait_for_value(std::move(snd), 3.1415);  // NOLINT(modernize-use-std-numbers)
  }

  TEST_CASE("then can be used with multiple parameters", "[adaptors][then]")
  {
    auto snd = ex::just(3, 0.1415) | ex::then([](int x, double y) -> double { return x + y; });
    wait_for_value(std::move(snd), 3.1415);  // NOLINT(modernize-use-std-numbers)
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("then can throw, and set_error will be called", "[adaptors][then]")
  {
    auto snd = ex::just(13) | ex::then([](int) -> int { throw std::logic_error{"err"}; });
    auto op  = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("then can be used with just_error", "[adaptors][then]")
  {
    ex::sender auto snd = ex::just_error(std::string{"err"}) | ex::then([]() -> int { return 17; });
    auto            op  = ex::connect(std::move(snd), expect_error_receiver{std::string{"err"}});
    ex::start(op);
  }

  TEST_CASE("then can be used with just_stopped", "[adaptors][then]")
  {
    ex::sender auto snd = ex::just_stopped() | ex::then([]() -> int { return 17; });
    auto            op  = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
  }

  TEST_CASE("then function is not called on error", "[adaptors][then]")
  {
    bool            called{false};
    error_scheduler sched;
    ex::sender auto snd = ex::just(13) | ex::continues_on(sched)
                        | ex::then(
                            [&](int x) -> int
                            {
                              called = true;
                              return x + 5;
                            });
    auto op = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
    CHECK_FALSE(called);
  }

  TEST_CASE("then function is not called when cancelled", "[adaptors][then]")
  {
    bool              called{false};
    stopped_scheduler sched;
    ex::sender auto   snd = ex::just(13) | ex::continues_on(sched)
                        | ex::then(
                            [&](int x) -> int
                            {
                              called = true;
                              return x + 5;
                            });
    auto op = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
    CHECK_FALSE(called);
  }

  TEST_CASE("then advertises completion schedulers", "[adaptors][then]")
  {
    ex::run_loop loop;
    auto         sched = loop.get_scheduler();

    SECTION("for value channel")
    {
      ex::sender auto snd = ex::schedule(sched) | ex::then([] {});
      // The run_loop's schedule sender is dependent (whether it can be stopped depends on
      // the environment), so the completion scheduler is reported for an environment.
      REQUIRE(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd), ex::env{}) == sched);
    }
  }

  TEST_CASE("then forwards env", "[adaptors][then]")
  {
    SECTION("returns env by value")
    {
      auto snd = just_with_env<value_env, int>{.env_ = value_env{100}, .values_ = {0}}
               | ex::then([](int) {});
      CHECK(value_query(ex::get_env(snd)) == 100);
    }

    SECTION("returns env by reference")
    {
      auto snd = just_with_env<value_env const &, int>{.env_ = value_env{100}, .values_ = {0}}
               | ex::then([](int) {});
      CHECK(value_query(ex::get_env(snd)) == 100);
    }
  }

  TEST_CASE("then has the values_type corresponding to the given values", "[adaptors][then]")
  {
    check_val_types<ex::__mset<pack<int>>>(ex::just() | ex::then([] { return 7; }));
    check_val_types<ex::__mset<pack<double>>>(ex::just() | ex::then([] { return 3.14; }));
    check_val_types<ex::__mset<pack<std::string>>>(ex::just()
                                                   | ex::then([] { return std::string{"hello"}; }));
  }

  TEST_CASE("then noexceptness", "[adaptors][then]")
  {
    auto func = [](){};

    STATIC_REQUIRE(noexcept(ex::then(func)));

    STATIC_REQUIRE(noexcept(STDEXEC::just() | STDEXEC::then(func)));

    STATIC_REQUIRE(noexcept(STDEXEC::then(STDEXEC::just(), func)));
  }

  TEST_CASE("then keeps error_types from input sender", "[adaptors][then]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{43};

    check_err_types<ex::__mset<>>(ex::just() | ex::continues_on(sched1)
                                  | ex::then([]() noexcept {}));
    check_err_types<ex::__mset<std::exception_ptr>>(ex::just() | ex::continues_on(sched2)
                                                    | ex::then([]() noexcept {}));
    check_err_types<ex::__mset<std::exception_ptr, int>>(ex::just() | ex::continues_on(sched3)
                                                         | ex::then([] {}));
  }

  TEST_CASE("then keeps sends_stopped from input sender", "[adaptors][then]")
  {
    inline_scheduler  sched1{};
    error_scheduler   sched2{};
    stopped_scheduler sched3{};

    check_sends_stopped<false>(ex::just() | ex::continues_on(sched1) | ex::then([] {}));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched2) | ex::then([] {}));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched3) | ex::then([] {}));
  }

  // Return a different sender when we invoke this custom defined then
  // implementation
  struct then_test_domain
  {
    template <exec::sender_for<ex::then_t> Sender, class... Env>
    static auto transform_sender(STDEXEC::set_value_t, Sender &&, Env &&...)
    {
      return ex::just(std::string{"ciao"});
    }
  };

  TEST_CASE("then can be customized early", "[adaptors][then]")
  {
    // The customization will return a different value
    basic_inline_scheduler<then_test_domain> sched;
    auto snd = ex::just(std::string{"hello"}) | ex::continues_on(sched)
             | ex::then([](std::string x) { return x + ", world"; });
    wait_for_value(std::move(snd), std::string{"ciao"});
  }

  TEST_CASE("then can be customized late", "[adaptors][then]")
  {
    // The customization will return a different value
    basic_inline_scheduler<then_test_domain> sched;
    auto                                     snd = ex::just(std::string{"hello"})
             | ex::on(sched, ex::then([](std::string x) { return x + ", world"; }))
             | ex::write_env(ex::prop{ex::get_scheduler, inline_scheduler()});
    wait_for_value(std::move(snd), std::string{"ciao"});
  }

  TEST_CASE("then reports the completion scheduler of the child channel that feeds each channel",
            "[adaptors][then]")
  {
    ex::run_loop loop1, loop2, loop3;
    auto         sch1 = loop1.get_scheduler();
    auto         sch2 = loop2.get_scheduler();
    auto         sch3 = loop3.get_scheduler();
    auto         sndr = make_per_channel_scheduler_sender(sch1, sch2, sch3);

    SECTION("with a function that does not throw")
    {
      auto snd = sndr | ex::then([](int) noexcept { return 0; });
      CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd)) == sch1);
      CHECK(ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(snd)) == sch2);
      CHECK(ex::get_completion_scheduler<ex::set_stopped_t>(ex::get_env(snd)) == sch3);
    }

    SECTION("with a function that may throw")
    {
      // An error can come from the child's error channel or from the function
      // throwing on the child's value channel, so it is not known where an
      // error completion happens.
      auto snd = sndr | ex::then([](int) { return 0; });
      CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd)) == sch1);
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_error_t, decltype(snd)>);
      CHECK(ex::get_completion_scheduler<ex::set_stopped_t>(ex::get_env(snd)) == sch3);
    }

    SECTION("with a child that only completes with an error")
    {
      ex::prop env{ex::get_start_scheduler, sch1};
      auto     snd = ex::just_error(42) | ex::then([]() { return 0; });
      CHECK(ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(snd), env) == sch1);
    }
  }

  TEST_CASE("then gives its child the receiver's environment forwarded", "[adaptors][then]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::then(ex::read_env(fwd_query), [](int) {});
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::then(ex::read_env(local_query), [](int) {});
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }
}  // namespace
