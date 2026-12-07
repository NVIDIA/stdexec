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

#include <exec/nest_scopes.hpp>

#include <catch2/catch_all.hpp>
#include <exec/enter_scope_sender.hpp>
#include <exec/variant_sender.hpp>
#include <exec/within.hpp>
#include <stdexec/execution.hpp>

#include <cstddef>
#include <exception>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "../test_common/receivers.hpp"
#include "../test_common/schedulers.hpp"
#include "../test_common/type_helpers.hpp"

namespace
{

  static_assert(exec::exit_scope_sender_in<
                decltype(exec::detail::nest_scopes::make_exit_scope_sender(::STDEXEC::just())),
                ::STDEXEC::env<>>);
  static_assert(exec::exit_scope_sender_in<
                decltype(exec::detail::nest_scopes::make_exit_scope_sender(::STDEXEC::just(),
                                                                           ::STDEXEC::just())),
                ::STDEXEC::env<>>);

  TEST_CASE("nest_scopes exit sender exits scopes in reverse order", "[nest_scopes]")
  {
    std::size_t                n = 0;
    std::optional<std::size_t> a;
    std::optional<std::size_t> b;
    auto sender = exec::detail::nest_scopes::make_exit_scope_sender(::STDEXEC::just()
                                                                      | ::STDEXEC::then(
                                                                        [&]()
                                                                        {
                                                                          CHECK(!a);
                                                                          a = ++n;
                                                                        }),
                                                                    ::STDEXEC::just()
                                                                      | ::STDEXEC::then(
                                                                        [&]()
                                                                        {
                                                                          CHECK(!b);
                                                                          b = ++n;
                                                                        }));
    auto op     = ::STDEXEC::connect(std::move(sender), expect_void_receiver{});
    CHECK(!a);
    CHECK(!b);
    ::STDEXEC::start(op);
    REQUIRE(a);
    CHECK(*a == 2);
    REQUIRE(b);
    CHECK(*b == 1);
  }

  TEST_CASE("Scopes can be nested", "[nest_scopes]")
  {
    std::size_t                n = 0;
    std::optional<std::size_t> a_entered;
    std::optional<std::size_t> a_exited;
    auto                       a = ::STDEXEC::just()
           | ::STDEXEC::then(
               [&]() noexcept
               {
                 CHECK(!a_entered);
                 a_entered = ++n;
                 return ::STDEXEC::just()
                      | ::STDEXEC::then(
                          [&]() noexcept
                          {
                            CHECK(!a_exited);
                            a_exited = ++n;
                          });
               });
    static_assert(
      ::STDEXEC::__nothrow_connectable<decltype(a),
                                       ::STDEXEC::__receiver_archetype<::STDEXEC::env<>>>);
    static_assert(!all_contained_in<
                  ::STDEXEC::completion_signatures<::STDEXEC::set_error_t(std::exception_ptr)>,
                  ::STDEXEC::completion_signatures_of_t<decltype(a), ::STDEXEC::env<>>>);
    std::optional<std::size_t> b_entered;
    std::optional<std::size_t> b_exited;
    auto                       b = ::STDEXEC::just()
           | ::STDEXEC::then(
               [&]() noexcept
               {
                 CHECK(!b_entered);
                 b_entered = ++n;
                 return ::STDEXEC::just()
                      | ::STDEXEC::then(
                          [&]() noexcept
                          {
                            CHECK(!b_exited);
                            b_exited = ++n;
                          });
               });
    static_assert(
      ::STDEXEC::__nothrow_connectable<decltype(b),
                                       ::STDEXEC::__receiver_archetype<::STDEXEC::env<>>>);
    static_assert(!all_contained_in<
                  ::STDEXEC::completion_signatures<::STDEXEC::set_error_t(std::exception_ptr)>,
                  ::STDEXEC::completion_signatures_of_t<decltype(b), ::STDEXEC::env<>>>);
    auto sender = exec::nest_scopes(std::move(a), std::move(b));
    static_assert(exec::enter_scope_sender<decltype(sender)>);
    static_assert(exec::enter_scope_sender_in<decltype(sender), ::STDEXEC::env<>>);
    static_assert(!all_contained_in<
                  ::STDEXEC::completion_signatures<::STDEXEC::set_error_t(std::exception_ptr)>,
                  ::STDEXEC::completion_signatures_of_t<decltype(sender), ::STDEXEC::env<>>>);
    auto op = ::STDEXEC::connect(std::move(sender)
                                   | ::STDEXEC::let_value(
                                     [&](auto exit) noexcept
                                     {
                                       ++n;
                                       return exit;
                                     }),
                                 expect_void_receiver{});
    CHECK(!a_entered);
    CHECK(!a_exited);
    CHECK(!b_entered);
    CHECK(!b_exited);
    ::STDEXEC::start(op);
    REQUIRE(a_entered);
    CHECK(*a_entered == 1);
    REQUIRE(a_exited);
    CHECK(*a_exited == 5);
    REQUIRE(b_entered);
    CHECK(*b_entered == 2);
    REQUIRE(b_exited);
    CHECK(*b_exited == 4);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("Nested scopes can fail thereby exiting all entered scopes", "[nest_scopes]")
  {
    std::size_t                n = 0;
    std::optional<std::size_t> a_entered;
    std::optional<std::size_t> a_exited;
    auto                       a = ::STDEXEC::just()
           | ::STDEXEC::then(
               [&]() noexcept
               {
                 CHECK(!a_entered);
                 a_entered = ++n;
                 return ::STDEXEC::just()
                      | ::STDEXEC::then(
                          [&]() noexcept
                          {
                            CHECK(!a_exited);
                            a_exited = ++n;
                          });
               });
    std::optional<std::size_t> b_entered;
    std::optional<std::size_t> b_exited;
    auto                       b = ::STDEXEC::just()
           | ::STDEXEC::then(
               [&]() noexcept
               {
                 CHECK(!b_entered);
                 b_entered = ++n;
                 return ::STDEXEC::just()
                      | ::STDEXEC::then(
                          [&]() noexcept
                          {
                            CHECK(!b_exited);
                            b_exited = ++n;
                          });
               });
    auto sender = exec::nest_scopes(std::move(a),
                                    std::move(b),
                                    ::STDEXEC::just()
                                      | ::STDEXEC::then([&]() -> decltype(::STDEXEC::just())
                                                        { throw std::logic_error("TEST"); }));
    static_assert(exec::enter_scope_sender<decltype(sender)>);
    static_assert(exec::enter_scope_sender_in<decltype(sender), ::STDEXEC::env<>>);
    static_assert(
      all_contained_in<::STDEXEC::completion_signatures<::STDEXEC::set_error_t(std::exception_ptr)>,
                       ::STDEXEC::completion_signatures_of_t<decltype(sender), ::STDEXEC::env<>>>);
    auto op = ::STDEXEC::connect(std::move(sender)
                                   | ::STDEXEC::then([&](auto&&) noexcept
                                                     { FAIL_CHECK("Unexpected invocation!"); }),
                                 expect_error_receiver{});
    CHECK(!a_entered);
    CHECK(!a_exited);
    CHECK(!b_entered);
    CHECK(!b_exited);
    ::STDEXEC::start(op);
    REQUIRE(a_entered);
    CHECK(*a_entered == 1);
    REQUIRE(a_exited);
    CHECK(*a_exited == 4);
    REQUIRE(b_entered);
    CHECK(*b_entered == 2);
    REQUIRE(b_exited);
    CHECK(*b_exited == 3);
  }

  struct throwing_connect_enter_scope_sender
  {
    using sender_concept = ::STDEXEC::sender_t;
    using completion_signatures =
      ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(decltype(::STDEXEC::just()))>;

    template <typename Receiver>
    struct operation
    {
      Receiver receiver;

      void start() & noexcept
      {
        ::STDEXEC::set_value(std::move(receiver), ::STDEXEC::just());
      }
    };

    template <typename Receiver>
    auto connect(Receiver&&) && -> operation<std::decay_t<Receiver>>
    {
      throw std::logic_error("cannot connect");
    }
  };

  TEST_CASE("If connecting a nested scope throws the entered scopes are exited", "[nest_scopes]")
  {
    bool exited = false;
    auto a      = ::STDEXEC::just(::STDEXEC::just()
                             | ::STDEXEC::then([&]() noexcept { exited = true; }));
    auto sender = exec::nest_scopes(std::move(a), throwing_connect_enter_scope_sender{});
    static_assert(
      all_contained_in<::STDEXEC::completion_signatures<::STDEXEC::set_error_t(std::exception_ptr)>,
                       ::STDEXEC::completion_signatures_of_t<decltype(sender), ::STDEXEC::env<>>>);
    auto op = ::STDEXEC::connect(std::move(sender)
                                   | ::STDEXEC::then([&](auto&&) noexcept
                                                     { FAIL_CHECK("Unexpected invocation!"); }),
                                 expect_error_receiver{});
    ::STDEXEC::start(op);
    CHECK(exited);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("If entering the first scope is stopped no scope is entered", "[nest_scopes]")
  {
    bool entered = false;
    auto b       = ::STDEXEC::just()
           | ::STDEXEC::then(
               [&]() noexcept
               {
                 entered = true;
                 return ::STDEXEC::just();
               });
    auto sender = exec::nest_scopes(
      ::exec::variant_sender<decltype(::STDEXEC::just(::STDEXEC::just())),
                             decltype(::STDEXEC::just_stopped())>(::STDEXEC::just_stopped()),
      std::move(b));
    auto op = ::STDEXEC::connect(std::move(sender)
                                   | ::STDEXEC::then([&](auto&&) noexcept
                                                     { FAIL_CHECK("Unexpected invocation!"); }),
                                 expect_stopped_receiver{});
    ::STDEXEC::start(op);
    CHECK(!entered);
  }

}  // unnamed namespace

namespace
{

  TEST_CASE("nest_scopes needs an environment, as sequence does", "[nest_scopes]")
  {
    auto sender = exec::nest_scopes(::STDEXEC::just(::STDEXEC::just()),
                                    ::STDEXEC::just(::STDEXEC::just()));
    // (sequence needs an environment, so nest_scopes does too.)
    static_assert(!exec::enter_scope_sender_in<decltype(sender)>);
    static_assert(exec::enter_scope_sender_in<decltype(sender), ::STDEXEC::env<>>);
    auto [exit] = ::STDEXEC::sync_wait(std::move(sender)).value();
    CHECK(::STDEXEC::sync_wait(std::move(exit)));
  }

  TEST_CASE("Each exit scope sender is the one its scope sends where it is entered, after the "
            "scopes before it",
            "[nest_scopes]")
  {
    int  entered_on = -1;
    auto first      = ::STDEXEC::schedule(runtime_id_scheduler{2})
               | ::STDEXEC::then([]() noexcept { return ::STDEXEC::just(); });
    // The type of the exit scope sender depends on the scheduler on which the scope is
    // entered, which is not sync_wait's
    auto second = ::STDEXEC::read_env(::STDEXEC::get_start_scheduler)
                | ::STDEXEC::then(
                    [&](auto sch) noexcept
                    {
                      if constexpr (std::is_same_v<decltype(sch), runtime_id_scheduler>)
                        entered_on = sch.id_;
                      return ::STDEXEC::just() | ::STDEXEC::then([sch]() noexcept { (void) sch; });
                    });
    ::STDEXEC::sync_wait(
      exec::within(::STDEXEC::just(), exec::nest_scopes(std::move(first), std::move(second))));
    CHECK(entered_on == 2);
  }

  // The exit scope senders must be exit scope senders where they're run
  template <class... Senders>
  concept nest_scopes_in = requires(Senders... sndrs) {
    { exec::nest_scopes(std::move(sndrs)...) } -> ::STDEXEC::sender_in<::STDEXEC::env<>>;
  };

  static_assert(nest_scopes_in<decltype(::STDEXEC::just(::STDEXEC::just())),
                               decltype(::STDEXEC::just(::STDEXEC::just()))>);
  static_assert(!nest_scopes_in<decltype(::STDEXEC::just(::STDEXEC::just())),
                                decltype(::STDEXEC::just(::STDEXEC::just(5)))>);

}  // unnamed namespace
