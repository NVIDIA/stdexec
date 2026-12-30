/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2025 Robert Leahy. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * Licensed under the Apache License, Version 2.0 with LLVM Exceptions (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <exec/within.hpp>

#include <catch2/catch_all.hpp>
#include <exec/enter_scope_sender.hpp>
#include <exec/variant_sender.hpp>
#include <stdexec/execution.hpp>

#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "../test_common/receivers.hpp"
#include "../test_common/start_env_probe.hpp"

namespace
{

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  struct throwing_connect_sender
  {
    using sender_concept        = ::STDEXEC::sender_t;
    using completion_signatures = ::STDEXEC::completion_signatures<::STDEXEC::set_value_t()>;

    template <typename Receiver>
    struct operation
    {
      Receiver receiver;

      void start() & noexcept
      {
        ::STDEXEC::set_value(std::move(receiver));
      }
    };

    template <typename Receiver>
    auto connect(Receiver&&) && -> operation<std::decay_t<Receiver>>
    {
      throw std::logic_error("cannot connect");
    }
  };
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("The scope is entered, the wrapped sender is run, and then the scope is exited",
            "[within]")
  {
    std::size_t                n{};
    std::optional<std::size_t> entered;
    std::optional<std::size_t> executed;
    std::optional<std::size_t> exited;
    auto                       enter = ::STDEXEC::just()
               | ::STDEXEC::then(
                   [&]() noexcept
                   {
                     CHECK(!entered);
                     entered = n;
                     ++n;
                     return ::STDEXEC::just()
                          | ::STDEXEC::then(
                              [&]() noexcept
                              {
                                CHECK(!exited);
                                exited = n;
                                ++n;
                              });
                   });
    auto sender = ::STDEXEC::just()
                | ::STDEXEC::then(
                    [&]() noexcept
                    {
                      CHECK(!executed);
                      executed = n;
                      ++n;
                    });
    auto within = ::exec::within(sender, enter);
    static_assert(
      std::is_same_v<::STDEXEC::completion_signatures_of_t<decltype(within), ::STDEXEC::env<>>,
                     ::STDEXEC::completion_signatures<::STDEXEC::set_value_t()>>);
    auto op = ::STDEXEC::connect(std::move(within), expect_void_receiver{});
    CHECK(!n);
    ::STDEXEC::start(op);
    CHECK(entered == 0);
    CHECK(executed == 1);
    CHECK(exited == 2);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("If the work throws the scope is still exited", "[within]")
  {
    std::size_t                n{};
    std::optional<std::size_t> entered;
    std::optional<std::size_t> executed;
    std::optional<std::size_t> exited;
    auto                       enter = ::STDEXEC::just()
               | ::STDEXEC::then(
                   [&]() noexcept
                   {
                     CHECK(!entered);
                     entered = n;
                     ++n;
                     return ::STDEXEC::just()
                          | ::STDEXEC::then(
                              [&]() noexcept
                              {
                                CHECK(!exited);
                                exited = n;
                                ++n;
                              });
                   });
    auto sender = ::STDEXEC::just()
                | ::STDEXEC::then(
                    [&]()
                    {
                      CHECK(!executed);
                      executed = n;
                      ++n;
                      throw std::logic_error("TEST");
                    });
    auto op = ::STDEXEC::connect(::exec::within(sender, enter), expect_error_receiver{});
    CHECK(!n);
    ::STDEXEC::start(op);
    CHECK(entered == 0);
    CHECK(executed == 1);
    CHECK(exited == 2);
  }

  TEST_CASE("If connecting the work throws the scope is still exited", "[within]")
  {
    bool exited{};
    auto enter = ::STDEXEC::just()
               | ::STDEXEC::then(
                   [&]() noexcept
                   {
                     return ::STDEXEC::just() | ::STDEXEC::then([&]() noexcept { exited = true; });
                   });
    auto op = ::STDEXEC::connect(::exec::within(throwing_connect_sender{}, std::move(enter)),
                                 expect_error_receiver{});
    ::STDEXEC::start(op);
    CHECK(exited);
  }

  TEST_CASE("If connecting the work throws, the exit scope sender starts where the scope "
            "was entered",
            "[within]")
  {
    start_env_report report;
    auto             enter = ::STDEXEC::schedule(runtime_id_scheduler{2})
               | ::STDEXEC::then([&]() noexcept { return start_env_probe{&report}; });
    auto op = ::STDEXEC::connect(::STDEXEC::write_env(::exec::within(throwing_connect_sender{},
                                                                     std::move(enter)),
                                                      start_env(1)),
                                 expect_error_receiver{});
    ::STDEXEC::start(op);
    CHECK(report.started);
    CHECK(report.start_scheduler_id == 2);
  }

  TEST_CASE("If connecting the work throws and the scope does not say where it was entered, "
            "the exit scope sender has no start scheduler",
            "[within]")
  {
    start_env_report report;
    auto             enter = elsewhere(::STDEXEC::just(start_env_probe{&report}));
    auto op = ::STDEXEC::connect(::STDEXEC::write_env(::exec::within(throwing_connect_sender{},
                                                                     std::move(enter)),
                                                      start_env(1)),
                                 expect_error_receiver{});
    ::STDEXEC::start(op);
    CHECK(report.started);
    CHECK_FALSE(report.has_start_scheduler);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("If the scope cannot be entered the work is not run", "[within]")
  {
    bool executed{};
    auto sender = ::STDEXEC::just() | ::STDEXEC::then([&]() noexcept { executed = true; });
    auto op     = ::STDEXEC::connect(
      ::exec::within(std::move(sender),
                     ::exec::variant_sender<decltype(::STDEXEC::just(::STDEXEC::just())),
                                                decltype(::STDEXEC::just_stopped())>(
                       ::STDEXEC::just_stopped())),
      expect_stopped_receiver{});
    ::STDEXEC::start(op);
    CHECK(!executed);
  }

  TEST_CASE("The values sent by the work are sent after the scope is exited", "[within]")
  {
    bool exited{};
    auto enter  = ::STDEXEC::just(::STDEXEC::just()
                                 | ::STDEXEC::then([&]() noexcept { exited = true; }));
    auto sender = ::STDEXEC::just(5)
                | ::STDEXEC::then(
                    [&](int i) noexcept
                    {
                      CHECK(!exited);
                      return i * 2;
                    });
    auto within = ::exec::within(std::move(sender), std::move(enter));
    static_assert(
      std::is_same_v<::STDEXEC::completion_signatures_of_t<decltype(within), ::STDEXEC::env<>>,
                     ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(int)>>);
    auto [i] = ::STDEXEC::sync_wait(std::move(within)).value();
    CHECK(exited);
    CHECK(i == 10);
  }

  TEST_CASE("Non-dependent senders make a non-dependent sender", "[within]")
  {
    auto within = ::exec::within(::STDEXEC::just(5), ::STDEXEC::just(::STDEXEC::just()));
    static_assert(std::is_same_v<::STDEXEC::completion_signatures_of_t<decltype(within)>,
                                 ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(int)>>);
    auto [i] = ::STDEXEC::sync_wait(std::move(within)).value();
    CHECK(i == 5);
  }

  TEST_CASE("The environment of the work says where the scope was entered", "[within]")
  {
    start_env_report report;
    auto             enter = ::STDEXEC::schedule(runtime_id_scheduler{2})
               | ::STDEXEC::then([]() noexcept { return ::STDEXEC::just(); });
    ::STDEXEC::sync_wait(
      ::STDEXEC::write_env(::exec::within(start_env_probe{&report}, std::move(enter)),
                           start_env(1)));
    CHECK(report.started);
    CHECK(report.start_scheduler_id == 2);
  }

  TEST_CASE("If the scope does not say where it was entered, neither does the environment of "
            "the work",
            "[within]")
  {
    start_env_report report;
    ::STDEXEC::sync_wait(
      ::STDEXEC::write_env(::exec::within(start_env_probe{&report},
                                          elsewhere(::STDEXEC::just(::STDEXEC::just()))),
                           start_env(1)));
    CHECK(report.started);
    CHECK_FALSE(report.has_start_scheduler);
  }

  TEST_CASE("The scope may be entered by a sender that needs an environment", "[within]")
  {
    start_env_report report;
    auto             enter = ::STDEXEC::read_env(::STDEXEC::get_start_scheduler)
               | ::STDEXEC::then([](auto sch) noexcept { return completes_on(sch.id_); });
    static_assert(!::STDEXEC::sender_in<decltype(enter)>);
    ::STDEXEC::sync_wait(
      ::STDEXEC::write_env(::exec::within(start_env_probe{&report}, std::move(enter)),
                           start_env(1)));
    CHECK(report.started);
    CHECK(report.start_scheduler_id == 1);
  }

  TEST_CASE("Even if connecting the work can throw, the exit scope sender starts where the "
            "work completed",
            "[within]")
  {
    start_env_report report;
    auto             enter = ::STDEXEC::schedule(runtime_id_scheduler{2})
               | ::STDEXEC::then([&]() noexcept { return start_env_probe{&report}; });
    auto work = ::STDEXEC::schedule(runtime_id_scheduler{3});
    ::STDEXEC::sync_wait(
      ::STDEXEC::write_env(::exec::within(std::move(work), std::move(enter)), start_env(1)));
    CHECK(report.started);
    CHECK(report.start_scheduler_id == 3);
  }

  TEST_CASE("The environment of the exit scope sender says where the work completed", "[within]")
  {
    start_env_report report;
    ::STDEXEC::sync_wait(
      ::STDEXEC::write_env(::exec::within(completes_on(3),
                                          ::STDEXEC::just(start_env_probe{&report})),
                           start_env(1)));
    CHECK(report.started);
    CHECK(report.start_scheduler_id == 3);
  }

  TEST_CASE("The environment of the exit scope sender says where the scope was entered if the "
            "work completes where it starts",
            "[within]")
  {
    start_env_report report;
    auto             enter = ::STDEXEC::schedule(runtime_id_scheduler{2})
               | ::STDEXEC::then([&]() noexcept { return start_env_probe{&report}; });
    ::STDEXEC::sync_wait(
      ::STDEXEC::write_env(::exec::within(::STDEXEC::just(), std::move(enter)), start_env(1)));
    CHECK(report.started);
    CHECK(report.start_scheduler_id == 2);
  }

  TEST_CASE("The scope, the work and the exit scope sender see the forwarding queries of the "
            "receiver's environment",
            "[within]")
  {
    start_env_report scope_report;
    start_env_report work_report;
    start_env_report exit_report;
    auto             enter = start_env_probe{&scope_report}
               | ::STDEXEC::then([&]() noexcept { return start_env_probe{&exit_report}; });
    ::STDEXEC::sync_wait(
      ::STDEXEC::write_env(::exec::within(start_env_probe{&work_report}, std::move(enter)),
                           start_env_with_private_query(1)));
    CHECK(scope_report.started);
    CHECK_FALSE(scope_report.has_private_query);
    CHECK(work_report.started);
    CHECK(exit_report.started);
    CHECK_FALSE(work_report.has_private_query);
    CHECK_FALSE(exit_report.has_private_query);
  }

  // The exit scope sender must be an exit scope sender where it's run
  template <class Sender, class Scope>
  concept within_sender_in = requires(Sender sndr, Scope scope) {
    { ::exec::within(std::move(sndr), std::move(scope)) } -> ::STDEXEC::sender_in<::STDEXEC::env<>>;
  };

  static_assert(
    within_sender_in<decltype(::STDEXEC::just()), decltype(::STDEXEC::just(::STDEXEC::just()))>);
  static_assert(
    !within_sender_in<decltype(::STDEXEC::just()), decltype(::STDEXEC::just(::STDEXEC::just(5)))>);

  // Only a potentially throwing connect requires the exit scope sender to
  // work in the body's starting environment as well.
  using scope_requiring_exit_scheduler = decltype(::STDEXEC::just(
    ::STDEXEC::read_env(::STDEXEC::get_start_scheduler) | ::STDEXEC::then([](auto) noexcept {})));
  static_assert(within_sender_in<decltype(completes_on(3)), scope_requiring_exit_scheduler>);
  static_assert(!within_sender_in<decltype(::STDEXEC::schedule(runtime_id_scheduler{3})),
                                  scope_requiring_exit_scheduler>);

  struct non_local_rvalue_sender
  {
    using sender_concept = ::STDEXEC::sender_t;
    using completion_signatures =
      ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(std::string&&)>;

    template <typename Receiver>
    struct operation
    {
      using operation_state_concept = ::STDEXEC::operation_state_t;

      Receiver     receiver;
      std::string* owned;

      void start() & noexcept
      {
        ::STDEXEC::set_value(std::move(receiver), std::move(*owned));
      }
    };

    template <typename Receiver>
    auto connect(Receiver receiver) && noexcept -> operation<Receiver>
    {
      return {std::move(receiver), owned};
    }

    std::string* owned;
  };

  struct rvalue_string_receiver
  {
    using receiver_concept = ::STDEXEC::receiver_t;

    void set_value(std::string&& value) && noexcept
    {
      *received = &value;
    }

    std::string const ** received;
  };

  TEST_CASE("Non-locally owned rvalue references are passed through", "[within]")
  {
    std::string owned("a string long enough not to fit in the small buffer");
    auto        sender = ::exec::within(non_local_rvalue_sender{&owned},
                                 ::STDEXEC::just(::STDEXEC::just()));
    static_assert(
      std::is_same_v<::STDEXEC::completion_signatures_of_t<decltype(sender), ::STDEXEC::env<>>,
                     ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(std::string&&)>>);
    std::string const * received = nullptr;
    auto op = ::STDEXEC::connect(std::move(sender), rvalue_string_receiver{&received});
    ::STDEXEC::start(op);
    CHECK(received == &owned);
  }

}  // unnamed namespace
