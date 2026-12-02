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
#include <type_traits>
#include <utility>

#include "../test_common/receivers.hpp"

namespace
{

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
    auto within = ::exec::within(enter, sender);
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
    auto op = ::STDEXEC::connect(::exec::within(enter, sender), expect_error_receiver{});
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
    auto op = ::STDEXEC::connect(::exec::within(std::move(enter), throwing_connect_sender{}),
                                 expect_error_receiver{});
    ::STDEXEC::start(op);
    CHECK(exited);
  }

  TEST_CASE("If the scope cannot be entered the work is not run", "[within]")
  {
    bool executed{};
    auto sender = ::STDEXEC::just() | ::STDEXEC::then([&]() noexcept { executed = true; });
    auto op     = ::STDEXEC::connect(
      ::exec::within(::exec::variant_sender<decltype(::STDEXEC::just(::STDEXEC::just())),
                                                decltype(::STDEXEC::just_stopped())>(
                       ::STDEXEC::just_stopped()),
                     std::move(sender)),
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
    auto within = ::exec::within(std::move(enter), std::move(sender));
    static_assert(
      std::is_same_v<::STDEXEC::completion_signatures_of_t<decltype(within), ::STDEXEC::env<>>,
                     ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(int)>>);
    auto [i] = ::STDEXEC::sync_wait(std::move(within)).value();
    CHECK(exited);
    CHECK(i == 10);
  }

}  // unnamed namespace
