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

#include <exec/enter_scopes.hpp>

#include <catch2/catch_all.hpp>
#include <exec/enter_scope_sender.hpp>
#include <exec/exit_scope_sender.hpp>
#include <exec/variant_sender.hpp>
#include <stdexec/execution.hpp>

#include <cstddef>
#include <exception>
#include <stdexcept>
#include <utility>

#include "../test_common/receivers.hpp"
#include "../test_common/type_helpers.hpp"

namespace
{

  static_assert(::exec::enter_scope_sender_in<decltype(::exec::enter_scopes()), ::STDEXEC::env<>>);
  static_assert(::exec::enter_scope_sender_in<
                decltype(::exec::enter_scopes(::STDEXEC::just(::STDEXEC::just()))),
                ::STDEXEC::env<>>);

  // std::make_exception_ptr aborts when exceptions are disabled
  auto make_error() -> std::exception_ptr
  {
#if STDEXEC_NO_STDCPP_EXCEPTIONS()
    return {};
#else
    return std::make_exception_ptr(std::logic_error("TEST"));
#endif
  }

  TEST_CASE("No scopes may be entered", "[enter_scopes]")
  {
    bool invoked = false;
    auto sender  = ::exec::enter_scopes();
    static_assert(::exec::enter_scope_sender_in<decltype(sender), ::STDEXEC::env<>>);
    auto op = ::STDEXEC::connect(std::move(sender),
                                 make_fun_receiver(
                                   [&](auto&& sender) noexcept
                                   {
                                     static_assert(::exec::exit_scope_sender<decltype(sender)>);
                                     CHECK(!invoked);
                                     invoked = true;
                                     auto op = ::STDEXEC::connect(std::forward<decltype(sender)>(
                                                                    sender),
                                                                  expect_void_receiver{});
                                     ::STDEXEC::start(op);
                                   }));
    CHECK(!invoked);
    ::STDEXEC::start(op);
    CHECK(invoked);
  }

  TEST_CASE("One scope may be entered", "[enter_scopes]")
  {
    std::size_t done    = 0;
    std::size_t undone  = 0;
    auto        undo    = ::STDEXEC::just() | ::STDEXEC::then([&]() noexcept { ++undone; });
    auto        succeed = ::STDEXEC::just()
                 | ::STDEXEC::then(
                     [&]() noexcept
                     {
                       ++done;
                       return undo;
                     });
    auto sender = ::exec::enter_scopes(succeed);
    static_assert(::exec::enter_scope_sender_in<decltype(sender), ::STDEXEC::env<>>);
    auto op = ::STDEXEC::connect(std::move(sender),
                                 make_fun_receiver(
                                   [&](auto&& sender) noexcept
                                   {
                                     static_assert(::exec::exit_scope_sender<decltype(sender)>);
                                     CHECK(done == 1);
                                     CHECK(!undone);
                                     auto op = ::STDEXEC::connect(std::forward<decltype(sender)>(
                                                                    sender),
                                                                  expect_void_receiver{});
                                     CHECK(!undone);
                                     ::STDEXEC::start(op);
                                     CHECK(undone == 1);
                                   }));
    CHECK(!done);
    CHECK(!undone);
    ::STDEXEC::start(op);
    CHECK(done == 1);
    CHECK(undone == 1);
  }

  TEST_CASE("Multiple scopes may be entered", "[enter_scopes]")
  {
    std::size_t done    = 0;
    std::size_t undone  = 0;
    auto        undo    = ::STDEXEC::just() | ::STDEXEC::then([&]() noexcept { ++undone; });
    auto        succeed = ::STDEXEC::just()
                 | ::STDEXEC::then(
                     [&]() noexcept
                     {
                       ++done;
                       return undo;
                     });
    auto sender = ::exec::enter_scopes(succeed, succeed);
    static_assert(::exec::enter_scope_sender_in<decltype(sender), ::STDEXEC::env<>>);
    auto op = ::STDEXEC::connect(std::move(sender),
                                 make_fun_receiver(
                                   [&](auto&& sender) noexcept
                                   {
                                     static_assert(::exec::exit_scope_sender<decltype(sender)>);
                                     CHECK(done == 2);
                                     CHECK(!undone);
                                     auto op = ::STDEXEC::connect(std::forward<decltype(sender)>(
                                                                    sender),
                                                                  expect_void_receiver{});
                                     CHECK(!undone);
                                     ::STDEXEC::start(op);
                                     CHECK(undone == 2);
                                   }));
    CHECK(!done);
    CHECK(!undone);
    ::STDEXEC::start(op);
    CHECK(done == 2);
    CHECK(undone == 2);
  }

  TEST_CASE("When an attempt is made to enter multiple scopes and entering one of them fails the "
            "effects of entering the other are undone",
            "[construct]")
  {
    bool undone = false;
    auto undo   = ::STDEXEC::just()
              | ::STDEXEC::then(
                  [&]() noexcept
                  {
                    CHECK(!undone);
                    undone = true;
                  });
    auto succeed                  = ::STDEXEC::just(undo);
    auto fail                     = ::STDEXEC::just_error(make_error());
    using enter_scope_sender_type = ::exec::variant_sender<decltype(succeed), decltype(fail)>;
    static_assert(::exec::enter_scope_sender_in<enter_scope_sender_type, ::STDEXEC::env<>>);
    auto sender = ::exec::enter_scopes(enter_scope_sender_type(succeed),
                                       enter_scope_sender_type(fail));
    static_assert(::exec::enter_scope_sender_in<decltype(sender), ::STDEXEC::env<>>);
    static_assert(
      set_equivalent<::STDEXEC::completion_signatures_of_t<decltype(sender), ::STDEXEC::env<>>,
                     ::STDEXEC::completion_signatures<
                       ::STDEXEC::set_value_t(
                         ::exec::exit_scope_sender_of_t<decltype(sender), ::STDEXEC::env<>>),
                       ::STDEXEC::set_error_t(std::exception_ptr)>>);
    auto op = ::STDEXEC::connect(std::move(sender), expect_error_receiver{});
    CHECK(!undone);
    ::STDEXEC::start(op);
    CHECK(undone);
  }

  TEST_CASE("A failed scope entry requests stop on the remaining scope entries", "[enter_scopes]")
  {
    auto succeed               = ::STDEXEC::just(::STDEXEC::just());
    auto fail                  = ::STDEXEC::just_error(make_error());
    using failing_scope_sender = ::exec::variant_sender<decltype(succeed), decltype(fail)>;
    bool stop_requested{};
    auto observe_stop = ::STDEXEC::read_env(::STDEXEC::get_stop_token)
                      | ::STDEXEC::then(
                          [&](auto token) noexcept
                          {
                            stop_requested = token.stop_requested();
                            return ::STDEXEC::just();
                          });
    auto sender = ::exec::enter_scopes(failing_scope_sender(fail), std::move(observe_stop));
    auto op     = ::STDEXEC::connect(std::move(sender), expect_error_receiver{});
    ::STDEXEC::start(op);
    CHECK(stop_requested);
  }

  TEST_CASE("Infallible scope entries are not given a synthetic stop token", "[enter_scopes]")
  {
    bool       first_stop_possible   = true;
    bool       second_stop_possible  = true;
    auto const observe_stop_possible = [](bool& result)
    {
      return ::STDEXEC::read_env(::STDEXEC::get_stop_token)
           | ::STDEXEC::then(
               [&](auto token) noexcept
               {
                 result = token.stop_possible();
                 return ::STDEXEC::just();
               });
    };
    auto sender            = ::exec::enter_scopes(observe_stop_possible(first_stop_possible),
                                       observe_stop_possible(second_stop_possible));
    using sender_type      = decltype(sender);
    using env_type         = ::STDEXEC::env<>;
    using exit_sender_type = ::exec::exit_scope_sender_of_t<sender_type, env_type>;
    static_assert(
      std::is_same_v<::STDEXEC::completion_signatures_of_t<sender_type, env_type>,
                     ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(exit_sender_type)>>);
    auto op = ::STDEXEC::connect(std::move(sender),
                                 make_fun_receiver(
                                   [](auto&& exit) noexcept
                                   {
                                     auto op = ::STDEXEC::connect(std::forward<decltype(exit)>(
                                                                    exit),
                                                                  expect_void_receiver{});
                                     ::STDEXEC::start(op);
                                   }));
    ::STDEXEC::start(op);
    CHECK_FALSE(first_stop_possible);
    CHECK_FALSE(second_stop_possible);
  }

}  // unnamed namespace

namespace
{

  TEST_CASE("Non-dependent enter scope senders make a non-dependent enter scope sender",
            "[enter_scopes]")
  {
    auto sender = ::exec::enter_scopes(::STDEXEC::just(::STDEXEC::just()),
                                       ::STDEXEC::just(::STDEXEC::just()));
    static_assert(::exec::enter_scope_sender_in<decltype(sender)>);
    auto [exit] = ::STDEXEC::sync_wait(std::move(sender)).value();
    CHECK(::STDEXEC::sync_wait(std::move(exit)));
  }

  // The exit scope senders must be exit scope senders where they're run
  template <class... Senders>
  concept enter_scopes_in = requires(Senders... sndrs) {
    { ::exec::enter_scopes(std::move(sndrs)...) } -> ::STDEXEC::sender_in<::STDEXEC::env<>>;
  };

  static_assert(enter_scopes_in<decltype(::STDEXEC::just(::STDEXEC::just())),
                                decltype(::STDEXEC::just(::STDEXEC::just()))>);
  static_assert(!enter_scopes_in<decltype(::STDEXEC::just(::STDEXEC::just())),
                                 decltype(::STDEXEC::just(::STDEXEC::just(5)))>);

}  // unnamed namespace
