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

#define STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY 1
#include <stdexec/execution.hpp>

#include <exec/env.hpp>
#include <exec/sender_for.hpp>
#include <test_common/constexpr.hpp>
#include <test_common/forwarding_queries.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/type_helpers.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <chrono>  // IWYU pragma: keep for chrono_literals
#endif

namespace ex = STDEXEC;

using namespace std::chrono_literals;

namespace
{
#if STDEXEC_TEST_CONSTEXPR_NESTED_OPERATIONS()
  // let_stopped's second operation completes through a receiver that points into the
  // let_stopped operation, and is stored in a __variant
  static_assert(constexpr_connect_and_start(
                  ex::just_stopped() | ex::let_stopped([]() noexcept { return ex::just(6); }))
                == 6);
#endif

  TEST_CASE("let_stopped returns a sender", "[adaptors][let_stopped]")
  {
    auto snd = ex::let_stopped(ex::just(), [] { return ex::just(); });
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("let_stopped with environment returns a sender", "[adaptors][let_stopped]")
  {
    auto snd = ex::let_stopped(ex::just(), [] { return ex::just(); });
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("let_stopped simple example", "[adaptors][let_stopped]")
  {
    bool called{false};
    auto snd = ex::let_stopped(ex::just_stopped(),
                               [&]
                               {
                                 called = true;
                                 return ex::just();
                               });
    auto op  = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
    // The receiver checks that it's called
    // we also check that the function was invoked
    CHECK(called);
  }

  TEST_CASE("let_stopped can be piped", "[adaptors][let_stopped]")
  {
    ex::sender auto snd = ex::just() | ex::let_stopped([] { return ex::just(); });
    (void) snd;
  }

  TEST_CASE("let_stopped returning void can we waited on (cancel annihilation)",
            "[adaptors][let_stopped]")
  {
    ex::sender auto snd = ex::just_stopped() | ex::let_stopped([] { return ex::just(); });
    STDEXEC::sync_wait(std::move(snd));
  }

  TEST_CASE("let_stopped can be used to produce values (cancel to value)",
            "[adaptors][let_stopped]")
  {
    ex::sender auto snd = ex::just_stopped()
                        | ex::let_stopped([] { return ex::just(std::string{"cancelled"}); });
    wait_for_value(std::move(snd), std::string{"cancelled"});
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("let_stopped can throw, calling set_error", "[adaptors][let_stopped]")
  {
    auto snd = ex::just_stopped()
             | ex::let_stopped([]() -> decltype(ex::just(0)) { throw std::logic_error{"err"}; });
    auto op = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("let_stopped can be used with just_error", "[adaptors][let_stopped]")
  {
    ex::sender auto snd = ex::just_error(1) | ex::let_stopped([] { return ex::just(17); });
    auto            op  = ex::connect(std::move(snd), expect_error_receiver{1});
    ex::start(op);
  }

  TEST_CASE("let_stopped function is not called on regular flow", "[adaptors][let_stopped]")
  {
    bool            called{false};
    error_scheduler sched;
    ex::sender auto snd = ex::just(13)
                        | ex::let_stopped(
                            [&]
                            {
                              called = true;
                              return ex::just(0);
                            });
    auto op = ex::connect(std::move(snd), expect_value_receiver{13});
    ex::start(op);
    CHECK_FALSE(called);
  }

  TEST_CASE("let_stopped function is not called on error flow", "[adaptors][let_stopped]")
  {
    bool                 called{false};
    error_scheduler<int> sched{42};
    ex::sender auto      snd = ex::just(13) | ex::continues_on(sched)
                        | ex::let_stopped(
                            [&]
                            {
                              called = true;
                              return ex::just(0);
                            });
    auto op = ex::connect(std::move(snd), expect_error_receiver{42});
    ex::start(op);
    CHECK_FALSE(called);
  }

  TEST_CASE("let_stopped has the values_type from the input sender if returning error",
            "[adaptors][let_stopped]")
  {
    check_val_types<ex::__mset<pack<int>>>(ex::just(7)
                                           | ex::let_stopped([] { return ex::just_error(0); }));
    check_val_types<ex::__mset<pack<double>>>(ex::just(3.14)
                                              | ex::let_stopped([] { return ex::just_error(0); }));
    check_val_types<ex::__mset<pack<std::string>>>(
      ex::just(std::string{"hello"}) | ex::let_stopped([] { return ex::just_error(0); }));
  }

  TEST_CASE("let_stopped adds to values_type the value types of the returned sender",
            "[adaptors][let_stopped]")
  {
    check_val_types<ex::__mset<pack<int>>>(ex::just(1)
                                           | ex::let_stopped([] { return ex::just(11); }));
    check_val_types<ex::__mset<pack<int>>>(ex::just(1)
                                           | ex::let_stopped([] { return ex::just(3.14); }));
    check_val_types<ex::__mset<pack<int>>>(
      ex::just(1) | ex::let_stopped([] { return ex::just(std::string{"hello"}); }));
  }

  TEST_CASE("let_stopped has the error_type from the input sender if returning value",
            "[adaptors][let_stopped]")
  {
    check_err_types<ex::__mset<int>>(ex::just_error(7)
                                     | ex::let_stopped([] { return ex::just(0); }));
    check_err_types<ex::__mset<double>>(ex::just_error(3.14)
                                        | ex::let_stopped([] { return ex::just(0); }));
    check_err_types<ex::__mset<std::string>>(ex::just_error(std::string{"hello"})
                                             | ex::let_stopped([] { return ex::just(0); }));
  }

  TEST_CASE("let_stopped adds to error_type of the input sender", "[adaptors][let_stopped]")
  {
    impulse_scheduler sched;
    ex::sender auto   in_snd = ex::just(11) | ex::continues_on(sched);
    check_err_types<ex::__mset<std::exception_ptr, int>>(
      in_snd | ex::let_stopped([] { return ex::just_error(0); }));
    check_err_types<ex::__mset<std::exception_ptr, double>>(
      in_snd | ex::let_stopped([] { return ex::just_error(3.14); }));
    check_err_types<ex::__mset<std::exception_ptr, std::string>>(
      in_snd | ex::let_stopped([] { return ex::just_error(std::string{"err"}); }));
  }

  TEST_CASE("let_stopped can be used instead of stopped_as_error", "[adaptors][let_stopped]")
  {
    impulse_scheduler sched;
    ex::sender auto   in_snd = ex::just(11) | ex::continues_on(sched);
    check_val_types<ex::__mset<pack<int>>>(in_snd);
    check_err_types<ex::__mset<>>(in_snd);
    check_sends_stopped<true>(in_snd);

    ex::sender auto snd = std::move(in_snd) | ex::let_stopped([] { return ex::just_error(-1); });

    check_val_types<ex::__mset<pack<int>>>(snd);
    check_err_types<ex::__mset<std::exception_ptr, int>>(snd);
    check_sends_stopped<false>(snd);
  }

  TEST_CASE("let_stopped overrides sends_stopped from input sender", "[adaptors][let_stopped]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{43};

    // Returning ex::just
    check_sends_stopped<false>(ex::just() | ex::continues_on(sched1)
                               | ex::let_stopped([] { return ex::just(); }));
    check_sends_stopped<false>(ex::just() | ex::continues_on(sched2)
                               | ex::let_stopped([] { return ex::just(); }));
    check_sends_stopped<false>(ex::just() | ex::continues_on(sched3)
                               | ex::let_stopped([] { return ex::just(); }));

    // Returning ex::just_stopped
    check_sends_stopped<false>(ex::just() | ex::continues_on(sched1)
                               | ex::let_stopped([] { return ex::just_stopped(); }));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched2)
                              | ex::let_stopped([] { return ex::just_stopped(); }));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched3)
                              | ex::let_stopped([] { return ex::just_stopped(); }));
  }

  // Return a different sender when we invoke this custom defined let_stopped
  // implementation
  struct let_stopped_test_domain
  {
    template <exec::sender_for<ex::let_stopped_t> Sender>
    static auto transform_sender(STDEXEC::set_value_t, Sender&&, auto&&...)
    {
      return ex::just(std::string{"Don't stop me now"});
    }
  };

  TEST_CASE("let_stopped can be customized", "[adaptors][let_stopped]")
  {
    auto attrs = ex::prop{ex::get_completion_domain<ex::set_stopped_t>, let_stopped_test_domain{}};

    // The customization will return a different stopped
    auto snd = ex::schedule(ex::get_parallel_scheduler())  //
             | exec::write_attrs(attrs)                    //
             | ex::let_stopped([] { return ex::just(std::string{"stopped"}); });
    wait_for_value(std::move(snd), std::string{"Don't stop me now"});
  }

  struct let_stopped_value_domain
  {};

  TEST_CASE("let_stopped has a value completion domain", "[adaptors][let_stopped]")
  {
    // The value completions of a let_stopped sender are the predecessor's value completions,
    // passed through, plus the value completions of the secondary senders. They all
    // complete on sch, so that is the domain of the let_stopped sender's value channel.
    basic_inline_scheduler<let_stopped_value_domain> sch{};
    auto                                             pred = ex::continues_on(ex::just(1), sch);
    auto snd    = ex::let_stopped(pred, [sch] { return ex::continues_on(ex::just(1), sch); });
    auto domain = ex::get_env(snd).query(ex::get_completion_domain<ex::set_value_t>, ex::env<>{});
    static_assert(std::same_as<decltype(domain), let_stopped_value_domain>);
  }

  TEST_CASE("let_stopped value completion domain includes the secondary senders'",
            "[adaptors][let_stopped]")
  {
    // Here the predecessor can complete with the let_stopped tag, so the secondary senders
    // can be invoked and also contribute value completions.
    basic_inline_scheduler<let_stopped_value_domain> sch{};
    auto pred   = ex::continues_on(ex::just_stopped(), sch);
    auto snd    = ex::let_stopped(pred, [sch] { return ex::continues_on(ex::just(1), sch); });
    auto domain = ex::get_env(snd).query(ex::get_completion_domain<ex::set_value_t>, ex::env<>{});
    static_assert(std::same_as<decltype(domain), let_stopped_value_domain>);
  }

  TEST_CASE("let_stopped reports the predecessor's value scheduler when the secondary senders "
            "complete inline and the predecessor never completes with the let_stopped tag",
            "[adaptors][let_stopped]")
  {
    runtime_id_scheduler sch{42};
    auto                 snd = ex::let_stopped(ex::continues_on(ex::just(1), sch),
                               []() noexcept { return ex::just(2); });
    auto csch = ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd), ex::env<>{});
    CHECK(csch.id_ == 42);
  }

  TEST_CASE("let_stopped secondary senders are started in the environment of the predecessor's "
            "let_stopped completion",
            "[adaptors][let_stopped]")
  {
    // The predecessor has no value completions. just(2) is started from the predecessor's
    // let_stopped completion, which happens on sch, so its (and the let_stopped sender's) value
    // domain is sch's domain.
    basic_inline_scheduler<let_stopped_value_domain> sch{};
    auto snd    = ex::let_stopped(ex::continues_on(ex::just_stopped(), sch),
                               []() noexcept { return ex::just(2); });
    auto domain = ex::get_env(snd).query(ex::get_completion_domain<ex::set_value_t>, ex::env<>{});
    static_assert(std::same_as<decltype(domain), let_stopped_value_domain>);
  }

  TEST_CASE("let_stopped gives its child the receiver's environment forwarded",
            "[adaptors][let_stopped]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::let_stopped(ex::read_env(fwd_query), [] { return ex::just(0); });
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::let_stopped(ex::read_env(local_query), [] { return ex::just(0); });
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }

  TEST_CASE("let_stopped gives the sender that the function returns the receiver's environment "
            "forwarded",
            "[adaptors][let_stopped]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The sender that the function returns sees the queries that are forwarded to children...
    auto fwd = ex::let_stopped(ex::just_stopped(), [] { return ex::read_env(fwd_query); });
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::let_stopped(ex::just_stopped(), [] { return ex::read_env(local_query); });
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }
}  // namespace
