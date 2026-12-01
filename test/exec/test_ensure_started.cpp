/*
 * Copyright (c) 2022 Lucian Radu Teodorescu
 * Copyright (c) 2022 NVIDIA Corporation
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

#include <exec/ensure_started.hpp>

#include <exec/async_scope.hpp>
#include <stdexec/execution.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#include <test_common/catch2.hpp>

#if __has_include(<stop_token>)

#  include <stop_token>

#endif

namespace ex = STDEXEC;

// a sender that type-checks on its own, or whose completions depend on its environment
template <class Sndr>
inline constexpr bool is_well_formed_v = ex::sender_in<Sndr> || ex::dependent_sender<Sndr>;
using exec::async_scope;

namespace
{

  TEST_CASE("ensure_started returns a sender", "[adaptors][ensure_started]")
  {
    auto snd = exec::ensure_started(ex::just(19));
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  static auto const env = ex::prop{ex::get_scheduler, inline_scheduler{}};

  TEST_CASE("ensure_started with environment returns a sender", "[adaptors][ensure_started]")
  {
    auto snd = exec::ensure_started(ex::just(19), env);
    static_assert(ex::sender_in<decltype(snd), decltype(env)>);
    (void) snd;
  }

  TEST_CASE("ensure_started void value early", "[adaptors][ensure_started]")
  {
    bool called{false};
    auto snd1 = ex::just() | ex::then([&] { called = true; });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
  }

  TEST_CASE("ensure_started void value late", "[adaptors][ensure_started]")
  {
    impulse_scheduler sch;
    bool              called{false};
    auto              snd1 = ex::starts_on(sch, ex::just()) | ex::then([&] { called = true; });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK_FALSE(called);
    // execute the next scheduled item
    sch.start_next();
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
  }

  TEST_CASE("ensure_started single value early", "[adaptors][ensure_started]")
  {
    bool called{false};
    auto snd1 = ex::just()
              | ex::then(
                  [&]
                  {
                    called = true;
                    return 42;
                  });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_value_receiver{42});
    ex::start(op);
  }

  TEST_CASE("ensure_started single value late", "[adaptors][ensure_started]")
  {
    impulse_scheduler sch;
    bool              called{false};
    auto              snd1 = ex::starts_on(sch, ex::just())
              | ex::then(
                  [&]
                  {
                    called = true;
                    return 42;
                  });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK_FALSE(called);
    // execute the next scheduled item
    sch.start_next();
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_value_receiver{42});
    ex::start(op);
  }

  TEST_CASE("ensure_started multiple values early", "[adaptors][ensure_started]")
  {
    bool called{false};
    auto snd1 = ex::let_value(ex::just(),
                              [&]
                              {
                                called = true;
                                return ex::just(42, movable{56});
                              });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_value_receiver{42, movable{56}});
    ex::start(op);
  }

  TEST_CASE("ensure_started multiple values late", "[adaptors][ensure_started]")
  {
    impulse_scheduler sch;
    bool              called{false};
    auto              snd1 = ex::let_value(ex::starts_on(sch, ex::just()),
                              [&]
                              {
                                called = true;
                                return ex::just(42, movable{56});
                              });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK_FALSE(called);
    // execute the next scheduled item
    sch.start_next();
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_value_receiver{42, movable{56}});
    ex::start(op);
  }

  TEST_CASE("ensure_started error early", "[adaptors][ensure_started]")
  {
    bool called{false};
    auto snd1 = ex::let_value(ex::just(),
                              [&]
                              {
                                called = true;
                                return ex::just_error(42);
                              });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_error_receiver{42});
    ex::start(op);
  }

  TEST_CASE("ensure_started error late", "[adaptors][ensure_started]")
  {
    impulse_scheduler sch;
    bool              called{false};
    auto              snd1 = ex::let_value(ex::starts_on(sch, ex::just()),
                              [&]
                              {
                                called = true;
                                return ex::just_error(42);
                              });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK_FALSE(called);
    // execute the next scheduled item
    sch.start_next();
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_error_receiver{42});
    ex::start(op);
  }

  TEST_CASE("ensure_started stopped early", "[adaptors][ensure_started]")
  {
    bool called{false};
    auto snd1 = ex::let_value(ex::just(),
                              [&]
                              {
                                called = true;
                                return ex::just_stopped();
                              });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
  }

  TEST_CASE("ensure_started stopped late", "[adaptors][ensure_started]")
  {
    impulse_scheduler sch;
    bool              called{false};
    auto              snd1 = ex::let_value(ex::starts_on(sch, ex::just()),
                              [&]
                              {
                                called = true;
                                return ex::just_stopped();
                              });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK_FALSE(called);
    // execute the next scheduled item
    sch.start_next();
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
  }

  TEST_CASE("stopping ensure_started before the source completes calls set_stopped",
            "[adaptors][ensure_started]")
  {
    ex::inplace_stop_source stop_source;
    impulse_scheduler       sch;
    bool                    called{false};
    auto                    snd = ex::starts_on(sch, ex::just(19))
             | ex::write_env(ex::prop{ex::get_stop_token, stop_source.get_token()})
             | exec::ensure_started();
    auto op = ex::connect(std::move(snd), expect_stopped_receiver_ex{called});
    ex::start(op);
    // request stop before the source yields a value
    stop_source.request_stop();
    // make the source yield the value
    sch.start_next();
    CHECK(called);
  }

  TEST_CASE("stopping ensure_started before the lazy opstate is started calls set_stopped",
            "[adaptors][ensure_started]")
  {
    ex::inplace_stop_source stop_source;
    impulse_scheduler       sch;
    int                     count = 0;
    bool                    called{false};
    auto                    snd = ex::let_value(ex::just() | ex::then([&] { ++count; }),
                             [=] { return ex::starts_on(sch, ex::just(19)); })
             | ex::write_env(ex::prop{ex::get_stop_token, stop_source.get_token()})
             | exec::ensure_started();
    CHECK(count == 1);
    auto op = ex::connect(std::move(snd), expect_stopped_receiver_ex{called});
    // request stop before the source yields a value
    stop_source.request_stop();
    ex::start(op);
    // make the source yield the value
    sch.start_next();
    CHECK(called);
  }

  TEST_CASE("stopping ensure_started after the task has already completed doesn't change the "
            "result",
            "[adaptors][ensure_started]")
  {
    ex::inplace_stop_source stop_source;
    int                     count = 0;
    auto                    snd   = ex::just()
             | ex::then(
                 [&]
                 {
                   ++count;
                   return 42;
                 })
             | ex::write_env(ex::prop{ex::get_stop_token, stop_source.get_token()})
             | exec::ensure_started();
    CHECK(count == 1);
    auto op = ex::connect(std::move(snd), expect_value_receiver{42});
    // request stop before the source yields a value
    stop_source.request_stop();
    ex::start(op);
  }

  TEST_CASE("Dropping the sender without connecting it calls set_stopped",
            "[adaptors][ensure_started]")
  {
    impulse_scheduler sch;
    bool              called = false;
    {
      auto snd = ex::starts_on(sch, ex::just()) | ex::upon_stopped([&] { called = true; })
               | exec::ensure_started();
    }
    // make the source yield the value
    sch.start_next();
    CHECK(called);
  }

  TEST_CASE("Dropping the opstate without starting it calls set_stopped",
            "[adaptors][ensure_started]")
  {
    impulse_scheduler sch;
    int               state  = -1;
    bool              called = false;
    {
      auto snd = ex::starts_on(sch, ex::just()) | ex::upon_stopped([&] { called = true; })
               | exec::ensure_started();
      auto op = ex::connect(std::move(snd), logging_receiver{state});
    }
    // make the source yield the value
    sch.start_next();
    CHECK(called);
    // make sure the logging_receiver was never called
    CHECK(state == -1);
  }

  TEST_CASE("Repeated ensure_started compiles", "[adaptors][ensure_started]")
  {
    bool called{false};
    auto snd1 = ex::just() | ex::then([&] { called = true; });
    CHECK_FALSE(called);
    auto snd2 = exec::ensure_started(std::move(snd1));
    auto snd  = exec::ensure_started(std::move(snd2));
    STATIC_REQUIRE(std::same_as<decltype(snd2), decltype(snd)>);
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
  }

  TEST_CASE("ensure_started with move only input sender", "[adaptors][ensure_started]")
  {
    bool called{false};
    auto snd1 = ex::just(movable(42)) | ex::then([&](movable&&) { called = true; });
    CHECK_FALSE(called);
    auto snd = exec::ensure_started(std::move(snd1));
    CHECK(called);
    auto op = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
  }

  TEST_CASE("Repeated ensure_started with operator| does not return reference to temporary",
            "[adaptors][ensure_started]")
  {
    auto snd = exec::ensure_started(ex::just()) | exec::ensure_started();
    auto op  = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
  }

  struct my_sender
  {
    using sender_concept = ex::sender_tag;
    using is_sender      = void;

    using completion_signatures = ex::completion_signatures_of_t<decltype(ex::just())>;

    template <class Recv>
    auto connect(Recv&& recv) const
    {
      return ex::connect(ex::just(), std::forward<Recv>(recv));
    }
  };

  TEST_CASE("an ensure_started sender can be connected only as a non-const rvalue",
            "[adaptors][ensure_started]")
  {
    // Connecting it gives the operation the sender's reference to the shared operation, so
    // that the sender cannot be connected again. (A const rvalue cannot give it up, and the
    // sender is move-only, so it cannot be copied either.)
    auto snd         = exec::ensure_started(ex::just(42));
    using sender_t   = decltype(snd);
    using receiver_t = decltype(expect_value_receiver{42});
    STATIC_REQUIRE(ex::sender_to<sender_t, receiver_t>);
    STATIC_REQUIRE(!ex::sender_to<sender_t const, receiver_t>);
    STATIC_REQUIRE(!ex::sender_to<sender_t&, receiver_t>);
    STATIC_REQUIRE(!ex::sender_to<sender_t const &, receiver_t>);
    auto op = ex::connect(std::move(snd), expect_value_receiver{42});
    ex::start(op);
  }

  TEST_CASE("assigning over an ensure_started sender detaches it", "[adaptors][ensure_started]")
  {
    // An operation that completes only when it is stopped, and says so
    auto make = [](bool& stopped)
    {
      return exec::ensure_started(completes_if{false}
                                  | ex::upon_stopped([&stopped] { stopped = true; }));
    };

    bool stopped1 = false;
    bool stopped2 = false;
    auto snd      = make(stopped1);
    CHECK_FALSE(stopped1);
    snd = make(stopped2);
    // The first operation lost its only consumer, so it was asked to stop, as it would have
    // been had its sender been destroyed.
    CHECK(stopped1);
    CHECK_FALSE(stopped2);
  }

  TEST_CASE("ensure_started accepts a custom sender", "[adaptors][ensure_started]")
  {
    auto snd1 = my_sender();
    auto snd2 = exec::ensure_started(std::move(snd1));
    static_assert(is_well_formed_v<decltype(snd1)>);
    static_assert(is_well_formed_v<decltype(snd2)>);
    using Snd = decltype(snd2);
    static_assert(ex::enable_sender<Snd>);
    static_assert(ex::sender<Snd>);
    (void) snd1;
    (void) snd2;
  }

#if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
  struct std_stop_token_receiver
  {
    using receiver_concept = ex::receiver_tag;

    void set_value(int value) && noexcept
    {
      *value_ = value;
    }

    void set_error(std::exception_ptr) && noexcept
    {
      FAIL("unexpected error");
    }

    void set_stopped() && noexcept
    {
      *stopped_ = true;
    }

    [[nodiscard]]
    auto get_env() const noexcept
    {
      return ex::prop{ex::get_stop_token, token_};
    }

    int*            value_;
    bool*           stopped_;
    std::stop_token token_;
  };

  TEST_CASE("ensure_started works with a std::stop_token receiver", "[adaptors][ensure_started]")
  {
    std::stop_source source;
    int              value   = 0;
    bool             stopped = false;
    auto             op      = ex::connect(exec::ensure_started(ex::just(42)),
                          std_stop_token_receiver{&value, &stopped, source.get_token()});
    ex::start(op);
    REQUIRE(value == 42);
    REQUIRE(!stopped);
  }

  TEST_CASE("ensure_started with a std::stop_token receiver stops if stop was requested",
            "[adaptors][ensure_started]")
  {
    std::stop_source source;
    source.request_stop();
    int  value   = 0;
    bool stopped = false;
    auto op      = ex::connect(exec::ensure_started(ex::just(42)),
                          std_stop_token_receiver{&value, &stopped, source.get_token()});
    ex::start(op);
    REQUIRE(value == 0);
    REQUIRE(stopped);
  }
#endif

}  // namespace
