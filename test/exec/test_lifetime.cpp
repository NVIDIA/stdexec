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

#include <exec/lifetime.hpp>

#include <catch2/catch_all.hpp>
#include <exec/enter_scope_sender.hpp>
#include <exec/enter_scopes.hpp>
#include <stdexec/execution.hpp>

#include <cstddef>
#include <new>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../test_common/receivers.hpp"
#include "../test_common/start_env_probe.hpp"

namespace
{

  struct state
  {
    std::size_t&               n;
    std::optional<std::size_t> constructed{};
    std::optional<std::size_t> destroyed{};
  };

  struct object
  {
    state& s;
    using type = int;
    ::exec::enter_scope_sender auto operator()(int* storage) const noexcept
    {
      return ::STDEXEC::just()
           | ::STDEXEC::then(
               [&s = s, storage]() noexcept
               {
                 new (storage) int(5);
                 CHECK(!s.constructed);
                 s.constructed = s.n;
                 ++s.n;
                 return ::STDEXEC::just()
                      | ::STDEXEC::then(
                          [&s]() noexcept
                          {
                            CHECK(!s.destroyed);
                            s.destroyed = s.n;
                            ++s.n;
                          });
               });
    }
  };

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  struct throwing_connect_enter_scope_sender
  {
    using sender_concept = ::STDEXEC::sender_t;
    using exit_sender    = decltype(::STDEXEC::just());
    using completion_signatures =
      ::STDEXEC::completion_signatures<::STDEXEC::set_value_t(exit_sender)>;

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
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  // An async object that is constructed on the runtime_id_scheduler with the id
  struct object_on
  {
    using type = int;
    int id;

    ::exec::enter_scope_sender auto operator()(int* storage) const noexcept
    {
      return ::STDEXEC::schedule(runtime_id_scheduler{id})
           | ::STDEXEC::then(
               [storage]() noexcept
               {
                 new (storage) int(5);
                 return ::STDEXEC::just();
               });
    }
  };

  TEST_CASE("The sender that the function returns sees where the objects were constructed, "
            "and the forwarding queries of the receiver's environment",
            "[lifetime]")
  {
    start_env_report report;
    int              value  = 0;
    auto             sender = ::exec::lifetime(
      [&](int& i) noexcept
      {
        value = i;
        return start_env_probe{&report};
      },
      object_on{2});
    ::STDEXEC::sync_wait(::STDEXEC::write_env(std::move(sender),
                                              start_env_with_private_query(1)));
    CHECK(value == 5);
    CHECK(report.started);
    CHECK(report.start_scheduler_id == 2);
    CHECK_FALSE(report.has_private_query);
  }

  TEST_CASE("Zero async objects work", "[lifetime]")
  {
    bool invoked = false;
    auto sender  = ::exec::lifetime(
      [&]()
      {
        CHECK(!invoked);
        invoked = true;
        return ::STDEXEC::just();
      });
    static_assert(::STDEXEC::__well_formed_sender<decltype(sender)>);
    auto op = ::STDEXEC::connect(std::move(sender), expect_void_receiver{});
    CHECK(!invoked);
    ::STDEXEC::start(op);
    CHECK(invoked);
  }

  TEST_CASE("Single async object works", "[lifetime]")
  {
    std::size_t n{};
    state       s{n};
    auto        sender = ::exec::lifetime(
      [&](int& i)
      {
        CHECK(i == 5);
        return ::STDEXEC::just();
      },
      object{s});
    auto op = ::STDEXEC::connect(std::move(sender), expect_void_receiver{});
    CHECK(!n);
    ::STDEXEC::start(op);
    CHECK(n == 2);
    CHECK(s.constructed == 0);
    CHECK(s.destroyed == 1);
  }

  TEST_CASE("Multiple async objects work", "[lifetime]")
  {
    std::size_t n{};
    state       a{n};
    state       b{n};
    auto        sender = ::exec::lifetime(
      [&](int& a, int& b)
      {
        CHECK(a == 5);
        CHECK(b == 5);
        CHECK(&a != &b);
        return ::STDEXEC::just();
      },
      object{a},
      object{b});
    auto op = ::STDEXEC::connect(std::move(sender), expect_void_receiver{});
    CHECK(!n);
    ::STDEXEC::start(op);
    CHECK(n == 4);
    CHECK(a.constructed == 0);
    CHECK(b.constructed == 1);
    // (enter_scopes exits the scopes as when_all would, given them in reverse.)
    CHECK(a.destroyed == 3);
    CHECK(b.destroyed == 2);
  }

  TEST_CASE("A custom function may be used to decide how the scopes controlling object lifetime "
            "are entered and exited",
            "[lifetime]")
  {
    std::size_t n{};
    state       a{n};
    state       b{n};
    auto        sender = ::exec::lifetime(
      [](::exec::enter_scope_sender auto&& a, ::exec::enter_scope_sender auto&& b)
      { return ::exec::enter_scopes(std::forward<decltype(b)>(b), std::forward<decltype(a)>(a)); },
      [&](int& a, int& b)
      {
        CHECK(a == 5);
        CHECK(b == 5);
        CHECK(&a != &b);
        return ::STDEXEC::just();
      },
      object{a},
      object{b});
    auto op = ::STDEXEC::connect(std::move(sender), expect_void_receiver{});
    CHECK(!n);
    ::STDEXEC::start(op);
    CHECK(n == 4);
    CHECK(a.constructed == 1);
    CHECK(b.constructed == 0);
    CHECK(a.destroyed == 2);
    CHECK(b.destroyed == 3);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("Connecting a lifetime propagates an exception from connecting its scope", "[lifetime]")
  {
    auto sender = ::exec::lifetime([]() noexcept { return throwing_connect_enter_scope_sender{}; },
                                   []() noexcept { return ::STDEXEC::just(); });
    CHECK_THROWS_AS(::STDEXEC::connect(std::move(sender), empty_recv::recv0{}), std::logic_error);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("A lifetime may be connected as an lvalue (and then it is copied)", "[lifetime]")
  {
    std::size_t n{};
    state       s{n};
    auto        sender = ::exec::lifetime(
      [&](int& i) noexcept
      {
        CHECK(i == 5);
        return ::STDEXEC::just(i);
      },
      object{s});
    auto [i] = ::STDEXEC::sync_wait(sender).value();
    CHECK(i == 5);
    CHECK(s.constructed == 0);
    CHECK(s.destroyed == 1);
  }

}  // unnamed namespace
