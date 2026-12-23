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

namespace
{

  TEST_CASE("upon_error returns a sender", "[adaptors][upon_error]")
  {
    auto snd = ex::upon_error(ex::just_error(std::exception_ptr{}), [](std::exception_ptr) {});
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("upon_error with environment returns a sender", "[adaptors][upon_error]")
  {
    auto snd = ex::upon_error(ex::just_error(std::exception_ptr{}), [](std::exception_ptr) {});
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("upon_error simple example", "[adaptors][upon_error]")
  {
    bool called{false};
    auto snd = ex::upon_error(ex::just_error(std::exception_ptr{}),
                              [&](std::exception_ptr)
                              {
                                called = true;
                                return 0;
                              });
    auto op  = ex::connect(std::move(snd), expect_value_receiver{0});
    ex::start(op);
    // The receiver checks that it's called
    // we also check that the function was invoked
    CHECK(called);
  }

  TEST_CASE("upon_error with no-error input sender", "[adaptors][upon_error]")
  {
    auto snd = ex::upon_error(ex::just(), []() -> double { return 0.0; });
    static_assert(ex::sender<decltype(snd)>);

    using S = decltype(snd);
    static_assert(ex::sender<S>);
    using completion_sigs = decltype(ex::get_completion_signatures(snd, ex::env<>{}));
    static_assert(ex::__mset_eq<ex::__mset<ex::set_value_t()>, completion_sigs>);
  }

  template <typename R>
  struct oper : immovable
  {
    R recv_;

    void start() & noexcept
    {
      ex::set_value(static_cast<R&&>(recv_), 0);
    }
  };

  struct Error1
  {};

  struct Error2
  {};

  struct Error3
  {};

  struct Error4
  {};

  template <class... AdditionalCompletions>
  struct many_error_sender
  {
    using sender_concept        = STDEXEC::sender_tag;
    using completion_signatures = ex::completion_signatures<AdditionalCompletions...,
                                                            ex::set_error_t(Error1),
                                                            ex::set_error_t(Error2),
                                                            ex::set_error_t(Error3)>;

    template <typename R>
    auto connect(R&& r) const -> oper<R>
    {
      return {{}, static_cast<R&&>(r)};
    }
  };

  TEST_CASE("upon_error many input error types", "[adaptors][upon_error]")
  {
    {
      auto s = many_error_sender<>{}
             | ex::upon_error(
                 [](auto e)
                 {
                   if constexpr (std::same_as<decltype(e), Error3>)
                   {
                     return Error4{};
                   }
                   else
                   {
                     return e;
                   }
                   STDEXEC_UNREACHABLE();
                 });

      using S = decltype(s);
      static_assert(ex::sender<S>);
      using completion_sigs = decltype(ex::get_completion_signatures(s, ex::env<>{}));
      static_assert(ex::__mset_eq<ex::__mset<ex::set_error_t(std::exception_ptr),
                                             ex::set_value_t(Error1),
                                             ex::set_value_t(Error2),
                                             ex::set_value_t(Error4)>,
                                  completion_sigs>);
    }

    {
      auto s = many_error_sender<ex::set_value_t(int)>{} | ex::upon_error([](auto) { return 0; });

      using S = decltype(s);
      static_assert(ex::sender<S>);
      using completion_sigs = decltype(ex::get_completion_signatures(s, ex::env<>{}));
      static_assert(
        ex::__mset_eq<ex::__mset<ex::set_error_t(std::exception_ptr), ex::set_value_t(int)>,
                      completion_sigs>);
    }

    {
      auto s = many_error_sender<ex::set_value_t(double)>{}
             | ex::upon_error([](auto) { return 0; });

      using S = decltype(s);
      static_assert(ex::sender<S>);
      using completion_sigs = decltype(ex::get_completion_signatures(s, ex::env<>{}));
      static_assert(ex::__mset_eq<ex::__mset<ex::set_error_t(std::exception_ptr),
                                             ex::set_value_t(double),
                                             ex::set_value_t(int)>,
                                  completion_sigs>);
    }
  }

  TEST_CASE("upon_error reports the completion scheduler of the child channel that feeds each "
            "channel",
            "[adaptors][upon_error]")
  {
    ex::run_loop loop1, loop2, loop3;
    auto         sch1 = loop1.get_scheduler();
    auto         sch2 = loop2.get_scheduler();
    auto         sch3 = loop3.get_scheduler();
    auto         sndr = make_per_channel_scheduler_sender(sch1, sch2, sch3);

    SECTION("with a function that does not throw")
    {
      // A value can come from the child's value channel or from its error
      // channel, so it is not known where a value completion happens.
      auto snd = sndr | ex::upon_error([](int) noexcept { return 0; });
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_value_t, decltype(snd)>);
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_error_t, decltype(snd)>);
      CHECK(ex::get_completion_scheduler<ex::set_stopped_t>(ex::get_env(snd)) == sch3);
    }

    SECTION("with a function that may throw")
    {
      auto snd = sndr | ex::upon_error([](int) { return 0; });
      STATIC_REQUIRE(!has_completion_scheduler<ex::set_value_t, decltype(snd)>);
      CHECK(ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(snd)) == sch2);
      CHECK(ex::get_completion_scheduler<ex::set_stopped_t>(ex::get_env(snd)) == sch3);
    }

    SECTION("with a child that only completes with an error")
    {
      // The value completion comes from the child's error completion, which
      // happens inline on the starting scheduler.
      ex::prop env{ex::get_start_scheduler, sch1};
      auto     snd = ex::just_error(-1) | ex::upon_error([](int i) noexcept { return i; });
      CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd), env) == sch1);
    }
  }

  // Return a different sender when we invoke this custom defined upon_error
  // implementation
  struct upon_error_test_domain
  {
    template <exec::sender_for<ex::upon_error_t> Sender, class... Env>
    static auto transform_sender(STDEXEC::set_value_t, Sender&&, Env&&...)
    {
      return ex::just(42);
    }
  };

  struct upon_error_other_domain
  {};

  TEST_CASE("upon_error is customized in the domain of the child's error completions",
            "[adaptors][upon_error]")
  {
    // The child completes with a value in one domain and with an error in
    // another. The function is called where the child completes with an
    // error, so that is the domain in which a customization of upon_error is
    // found, not a common domain of the two.
    basic_inline_scheduler<upon_error_other_domain> sch1;
    basic_inline_scheduler<upon_error_test_domain>  sch2;
    auto sndr = make_per_channel_scheduler_sender(sch1, sch2, sch1);
    auto snd  = sndr | ex::upon_error([](int) noexcept { return 0; });

    using domain_t = decltype(ex::get_completion_domain<>(ex::get_env(snd), ex::env<>{}));
    STATIC_REQUIRE(std::same_as<domain_t, upon_error_test_domain>);
    wait_for_value(std::move(snd), 42);
  }

  TEST_CASE("upon_error gives its child the receiver's environment forwarded",
            "[adaptors][upon_error]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::upon_error(ex::read_env(fwd_query), [](auto&&) {});
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::upon_error(ex::read_env(local_query), [](auto&&) {});
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }
}  // namespace
