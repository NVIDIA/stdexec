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

#include <exec/env.hpp>
#include <exec/sender_for.hpp>
#include <exec/start_detached.hpp>
#include <exec/static_thread_pool.hpp>
#include <test_common/constexpr.hpp>
#include <test_common/forwarding_queries.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <chrono>  // IWYU pragma: keep for chrono_literals
#  include <cstdint>
#  include <exception>
#  include <memory>
#endif

namespace ex = STDEXEC;

using namespace std::chrono_literals;

namespace
{
#if STDEXEC_TEST_CONSTEXPR_NESTED_OPERATIONS()
  // let_value's second operation completes through a receiver that points into the
  // let_value operation, and is stored in a __variant
  static_assert(constexpr_connect_and_start(
                  ex::just(1) | ex::let_value([](int i) noexcept { return ex::just(i + 1); }))
                == 2);
#endif

  TEST_CASE("let_value returns a sender", "[adaptors][let_value]")
  {
    auto snd = ex::let_value(ex::just(), [] { return ex::just(); });
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("let_value with environment returns a sender", "[adaptors][let_value]")
  {
    auto snd = ex::let_value(ex::just(), [] { return ex::just(); });
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("let_value simple example", "[adaptors][let_value]")
  {
    bool called{false};
    auto snd = ex::let_value(ex::just(),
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

  TEST_CASE("let_value can be piped", "[adaptors][let_value]")
  {
    ex::sender auto snd = ex::just() | ex::let_value([] { return ex::just(); });
    (void) snd;
  }

  TEST_CASE("let_value returning void can we waited on", "[adaptors][let_value]")
  {
    ex::sender auto snd = ex::just() | ex::let_value([] { return ex::just(); });
    STDEXEC::sync_wait(std::move(snd));
  }

  // Regression test for https://github.com/NVIDIA/stdexec/issues/2099: MSVC miscompiled
  // the layout of [[msvc::no_unique_address]] members, so constructing this sender wrote
  // past the end of a stack temporary and corrupted the captured values.
  TEST_CASE("let_value preserves a function's captures alongside a nested sender",
            "[adaptors][let_value]")
  {
    auto work = ex::just() | ex::let_value([] { return ex::just(); });
    auto snd  = ex::just(std::uintptr_t{0x1111})
             | ex::let_value(
                 [sentinel = 0x5A5A5A5A, work](std::uintptr_t v)
                 {
                   (void) work;
                   return ex::just(sentinel, v);
                 });
    auto [sentinel, v] = STDEXEC::sync_wait(std::move(snd)).value();
    CHECK(sentinel == 0x5A5A5A5A);
    CHECK(v == 0x1111);
  }

  TEST_CASE("let_value can be used to produce values", "[adaptors][let_value]")
  {
    ex::sender auto snd = ex::just() | ex::let_value([] { return ex::just(13); });
    wait_for_value(std::move(snd), 13);
  }

  TEST_CASE("let_value can be used to transform values", "[adaptors][let_value]")
  {
    ex::sender auto snd = ex::just(13) | ex::let_value([](int& x) { return ex::just(x + 4); });
    wait_for_value(std::move(snd), 17);
  }

  TEST_CASE("let_value can be used with multiple parameters", "[adaptors][let_value]")
  {
    auto snd = ex::just(3, 0.1415)
             | ex::let_value([](int& x, double y) { return ex::just(x + y); });
    wait_for_value(std::move(snd), 3.1415);  // NOLINT(modernize-use-std-numbers)
  }

  TEST_CASE("let_value can be used to change the sender", "[adaptors][let_value]")
  {
    ex::sender auto snd = ex::just(13)
                        | ex::let_value([](int& x) { return ex::just_error(x + 4); });
    auto op = ex::connect(std::move(snd), expect_error_receiver{13 + 4});
    ex::start(op);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  auto is_prime(int x) -> bool
  {
    if (x > 2 && (x % 2 == 0))
      return false;
    int d = 3;
    while (d * d < x)
    {
      if (x % d == 0)
        return false;
      d += 2;
    }
    return true;
  }

  TEST_CASE("let_value can be used for composition", "[adaptors][let_value]")
  {
    bool called1{false};
    bool called2{false};
    bool called3{false};
    auto f1 = [&](int& x)
    {
      called1 = true;
      return ex::just(2 * x);
    };
    auto f2 = [&](int& x)
    {
      called2 = true;
      return ex::just(x + 3);
    };
    auto f3 = [&](int& x)
    {
      called3 = true;
      if (!is_prime(x))
        throw std::logic_error("not prime");
      return ex::just(x);
    };
    ex::sender auto snd = ex::just(13) | ex::let_value(f1) | ex::let_value(f2) | ex::let_value(f3);
    wait_for_value(std::move(snd), 29);
    CHECK(called1);
    CHECK(called2);
    CHECK(called3);
  }

  TEST_CASE("let_value can throw, and set_error will be called", "[adaptors][let_value]")
  {
    struct invocable
    {
      decltype(ex::just(0)) operator()(int&) &&
      {
        throw std::logic_error{"err"};
      }
      auto operator()(int&&) && noexcept
      {
        return ex::just();
      }
    };
    auto snd = ex::just(13) | ex::let_value(invocable{});
    static_assert(
      set_equivalent<::STDEXEC::completion_signatures<::STDEXEC::set_value_t(int),
                                                      ::STDEXEC::set_error_t(std::exception_ptr)>,
                     ::STDEXEC::completion_signatures_of_t<decltype(snd), ::STDEXEC::env<>>>);
    auto op = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("let_value can be used with just_error", "[adaptors][let_value]")
  {
    ex::sender auto snd = ex::just_error(std::string{"err"})
                        | ex::let_value([]() { return ex::just(17); });
    auto op = ex::connect(std::move(snd), expect_error_receiver{std::string{"err"}});
    ex::start(op);
  }

  TEST_CASE("let_value can be used with just_stopped", "[adaptors][let_value]")
  {
    ex::sender auto snd = ex::just_stopped() | ex::let_value([]() { return ex::just(17); });
    auto            op  = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
  }

  TEST_CASE("let_value function is not called on error", "[adaptors][let_value]")
  {
    bool            called{false};
    error_scheduler sched;
    ex::sender auto snd = ex::just(13) | ex::continues_on(sched)
                        | ex::let_value(
                            [&](int& x)
                            {
                              called = true;
                              return ex::just(x + 5);
                            });
    auto op = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
    CHECK_FALSE(called);
  }

  TEST_CASE("let_value function is not called when cancelled", "[adaptors][let_value]")
  {
    bool              called{false};
    stopped_scheduler sched;
    ex::sender auto   snd = ex::just(13) | ex::continues_on(sched)
                        | ex::let_value(
                            [&](int& x)
                            {
                              called = true;
                              return ex::just(x + 5);
                            });
    auto op = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
    CHECK_FALSE(called);
  }

  TEST_CASE("let_value exposes a parameter that is destructed when the main operation is "
            "destructed",
            "[adaptors][let_value]")
  {
    // Type that sets into a received boolean when the dtor is called
    struct my_type
    {
      bool* p_called_{nullptr};

      explicit my_type(bool* p_called)
        : p_called_(p_called)
      {}

      my_type(my_type&& rhs)
        : p_called_(rhs.p_called_)
      {
        rhs.p_called_ = nullptr;
      }

      auto operator=(my_type&& rhs) -> my_type&
      {
        if (p_called_)
          *p_called_ = true;
        p_called_     = rhs.p_called_;
        rhs.p_called_ = nullptr;
        return *this;
      }

      ~my_type()
      {
        if (p_called_)
          *p_called_ = true;
      }
    };

    bool              param_destructed{false};
    bool              fun_called{false};
    impulse_scheduler sched;

    ex::sender auto snd = ex::just(my_type(&param_destructed))
                        | ex::let_value(
                            [&](my_type const &)
                            {
                              CHECK_FALSE(param_destructed);
                              fun_called = true;
                              return ex::just(13) | ex::continues_on(sched);
                            });

    {
      int  res{0};
      auto op = ex::connect(std::move(snd), expect_value_receiver_ex{res});
      ex::start(op);
      // The function is called immediately after starting the operation
      CHECK(fun_called);
      // As the returned sender didn't complete yet, the parameter must still be
      // alive
      CHECK_FALSE(param_destructed);
      CHECK(res == 0);

      // Now, tell the scheduler to execute the final operation
      sched.start_next();

      // The parameter is going to be destructed when the op is destructed; it
      // should be valid now
      CHECK_FALSE(param_destructed);
      CHECK(res == 13);
    }

    // At this point everything can be destructed
    CHECK(param_destructed);
  }

  TEST_CASE("let_value works when changing threads", "[adaptors][let_value]")
  {
    exec::static_thread_pool pool{2};
    std::atomic<bool>        called{false};
    {
      // lunch some work on the thread pool
      ex::sender auto snd = ex::just(7) | ex::continues_on(pool.get_scheduler())
                          | ex::let_value([](int& x) { return ex::just(x * 2 - 1); })
                          | ex::then(
                              [&](int x)
                              {
                                CHECK(x == 13);
                                called.store(true);
                              });
      exec::start_detached(std::move(snd));
    }
    // wait for the work to be executed, with timeout perform a poor-man's sync
    // NOTE: it's a shame that the `join` method in static_thread_pool is not
    // public
    for (int i = 0; i < 1000 && !called.load(); i++)
      std::this_thread::sleep_for(1ms);
    // the work should be executed
    REQUIRE(called);
  }

  TEST_CASE("let_value has the values_type corresponding to the given values",
            "[adaptors][let_value]")
  {
    check_val_types<ex::__mset<pack<int>>>(ex::just() | ex::let_value([] { return ex::just(7); }));
    check_val_types<ex::__mset<pack<double>>>(ex::just()
                                              | ex::let_value([] { return ex::just(3.14); }));
    check_val_types<ex::__mset<pack<std::string>>>(
      ex::just() | ex::let_value([] { return ex::just(std::string{"hello"}); }));
  }

  TEST_CASE("let_value keeps error_types from input sender", "[adaptors][let_value]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{43};

    check_err_types<ex::__mset<std::exception_ptr>>(ex::just() | ex::continues_on(sched1)
                                                    | ex::let_value([] { return ex::just(); }));
    check_err_types<ex::__mset<std::exception_ptr>>(ex::just() | ex::continues_on(sched2)
                                                    | ex::let_value([] { return ex::just(); }));
    check_err_types<ex::__mset<int, std::exception_ptr>>(
      ex::just() | ex::continues_on(sched3) | ex::let_value([] { return ex::just(); }));

    check_err_types<ex::__mset<>>(ex::just() | ex::continues_on(sched1)
                                  | ex::let_value([]() noexcept { return ex::just(); }));
    check_err_types<ex::__mset<std::exception_ptr>>(
      ex::just() | ex::continues_on(sched2) | ex::let_value([]() noexcept { return ex::just(); }));
    check_err_types<ex::__mset<int>>(ex::just() | ex::continues_on(sched3)
                                     | ex::let_value([]() noexcept { return ex::just(); }));
  }

  TEST_CASE("let_value keeps sends_stopped from input sender", "[adaptors][let_value]")
  {
    inline_scheduler  sched1{};
    error_scheduler   sched2{};
    stopped_scheduler sched3{};

    check_sends_stopped<false>(ex::just() | ex::continues_on(sched1)
                               | ex::let_value([] { return ex::just(); }));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched2)
                              | ex::let_value([] { return ex::just(); }));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched3)
                              | ex::let_value([] { return ex::just(); }));
  }

  // Return a different sender when we invoke this custom defined let_value
  // implementation
  struct let_value_test_domain
  {
    template <exec::sender_for<ex::let_value_t> Sender>
    static auto transform_sender(STDEXEC::set_value_t, Sender&&, auto&&...)
    {
      return ex::just(std::string{"hallo"});
    }
  };

  TEST_CASE("let_value can be customized", "[adaptors][let_value]")
  {
    basic_inline_scheduler<let_value_test_domain> sched;

    // The customization will return a different value
    auto snd = ex::just(std::string{"hello"}) | ex::continues_on(sched)
             | ex::let_value([](std::string& x) { return ex::just(x + ", world"); });
    wait_for_value(std::move(snd), std::string{"hallo"});
  }

  TEST_CASE("let_value can nest", "[adaptors][let_value]")
  {
    auto work = ex::just(2)
              | ex::let_value([](int x)
                              { return ex::just() | ex::let_value([=] { return ex::just(x); }); });
    wait_for_value(std::move(work), 2);
  }

  struct bad_receiver
  {
    using receiver_concept = ex::receiver_tag;

    bad_receiver(bool& completed) noexcept
      : completed_{completed}
    {}

    void set_value() noexcept
    {
      completed_ = true;
    }

    bool& completed_;
  };

  TEST_CASE("let_value does not add std::exception_ptr even if the receiver is bad",
            "[adaptors][let_value]")
  {
    auto snd = ex::let_value(ex::just(), []() noexcept { return ex::just(); });
    check_err_types<ex::__mset<>>(snd);
    bool completed{false};
    auto op = ex::connect(std::move(snd), bad_receiver{completed});  // should compile
    ex::start(op);
    CHECK(completed);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  struct throws_on_connect
  {
    using sender_concept = ::STDEXEC::sender_tag;

    template <class>
    static consteval auto get_completion_signatures() noexcept
    {
      return ::STDEXEC::completion_signatures<::STDEXEC::set_value_t()>{};
    }

    template <class Receiver>
    [[nodiscard]]
    auto
    connect(Receiver) const -> ::STDEXEC::connect_result_t<decltype(::STDEXEC::just()), Receiver>
    {
      throw std::logic_error("TEST");
    }
  };

  TEST_CASE("When connecting the successor throws an exception let_value delivers an error "
            "completion "
            "signal to a valid receiver",
            "[adaptors][let_value]")
  {
    struct receiver
    {
      using receiver_concept = ::STDEXEC::receiver_tag;
      std::shared_ptr<int> ptr;
      void                 set_value() noexcept
      {
        FAIL_CHECK("Operation should end in error");
      }
      void set_error(std::exception_ptr ex) noexcept
      {
        CHECK(ex);
        REQUIRE(ptr);
        *ptr = 5;
      }
    };
    auto const ptr = std::make_shared<int>(0);
    auto sender = ex::let_value(::STDEXEC::just(), []() noexcept { return throws_on_connect{}; });
    auto op     = ex::connect(std::move(sender), receiver{ptr});
    ex::start(op);
    CHECK(*ptr == 5);
  }

  TEST_CASE("let_value destroys the first operation state before invoking the sender factory",
            "[adaptors][let_value]")
  {
    auto const ptr = std::make_shared<int>(5);
    CHECK(ptr.use_count() == 1);
    auto first = ex::just() | ex::then([ptr = ptr]() {});
    CHECK(ptr.use_count() == 2);
    auto sender = ex::let_value(std::move(first),
                                [&]()
                                {
                                  CHECK(ptr.use_count() == 2);
                                  return ex::just();
                                });
    CHECK(ptr.use_count() == 2);
    auto op = ex::connect(std::move(sender), expect_void_receiver{});
    CHECK(ptr.use_count() == 2);
    ex::start(op);
    CHECK(ptr.use_count() == 1);
  }

  struct immovable_sender
  {
    using sender_concept = ::STDEXEC::sender_tag;

    template <class, class... Env>
    static consteval auto get_completion_signatures() noexcept
    {
      return ::STDEXEC::completion_signatures_of_t<decltype(::STDEXEC::just()), Env...>{};
    }

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver r) const & noexcept
      -> ::STDEXEC::connect_result_t<decltype(::STDEXEC::just()), Receiver>
    {
      return ::STDEXEC::connect(::STDEXEC::just(), std::move(r));
    }

    immovable_sender() = default;
    immovable_sender(immovable_sender const &)
    {
      throw std::logic_error("Unexpected copy");
    }
  };
  static_assert(::STDEXEC::sender<immovable_sender>);
  static_assert(::STDEXEC::sender<immovable_sender const &>);
  static_assert(::STDEXEC::sender_in<immovable_sender, ::STDEXEC::env<>>);
  static_assert(::STDEXEC::sender_in<immovable_sender const &, ::STDEXEC::env<>>);

  TEST_CASE("If the sender factory returns a reference to a sender that reference is passed to "
            "connect",
            "[adaptors][let_value]")
  {
    immovable_sender const s;
    auto                   just   = ex::just();
    auto                   sender = ex::let_value(just, [&]() -> decltype(auto) { return (s); });
    auto                   op     = ex::connect(sender, expect_void_receiver{});
    ex::start(op);
  }
#endif

  struct my_query_t : public STDEXEC::__query<my_query_t>
  {
    using STDEXEC::__query<my_query_t>::operator();
  };

  inline constexpr my_query_t my_query{};

  template <typename ParentOp>
  struct Receiver
  {
    using receiver_concept = STDEXEC::receiver_tag;

    void set_value() && noexcept {}

    [[nodiscard]]
    constexpr auto
    get_env() const noexcept -> STDEXEC::prop<my_query_t, typename ParentOp::my_query_result_t>
    {
      return STDEXEC::prop{my_query, my_query(*parent_op)};
    }

    ParentOp* parent_op;
  };

  template <STDEXEC::sender Sndr>
  struct OpState
  {
    using my_query_result_t = int;

    using inner_op_state_t = STDEXEC::connect_result_t<Sndr, Receiver<OpState>>;

    [[nodiscard]]
    constexpr auto query(my_query_t) const noexcept -> my_query_result_t
    {
      return 42;
    }
  };

  consteval bool test_receiver_may_refer_to_opstate_of_incomplete_type()
  {
    using sndr_t = decltype(STDEXEC::just()
                            | STDEXEC::let_value([]() noexcept { return STDEXEC::just(); }));

    static_assert(STDEXEC::operation_state<typename OpState<sndr_t>::inner_op_state_t>);

    return true;
  }

  TEST_CASE("receiver_may_refer_to_opstate_of_incomplete_type", "[adaptors][let_value]")
  {
    STATIC_CHECK(test_receiver_may_refer_to_opstate_of_incomplete_type());
  }

  template <class Sender, class Tag>
  concept has_completion_scheduler_for = requires(Sender const & snd) {
    ex::get_completion_scheduler<Tag>(ex::get_env(snd), ex::env<>{});
  };

  TEST_CASE("let_value reports the predecessor's value scheduler when the secondary senders "
            "complete inline",
            "[adaptors][let_value]")
  {
    runtime_id_scheduler sch{42};
    auto                 snd = ex::let_value(ex::continues_on(ex::just(1), sch),
                             [](int) noexcept { return ex::just(2); });
    auto csch = ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd), ex::env<>{});
    CHECK(csch.id_ == 42);
  }

  TEST_CASE("let_value has no completion scheduler when the secondary senders may complete "
            "elsewhere",
            "[adaptors][let_value]")
  {
    runtime_id_scheduler sch{42};
    impulse_scheduler    other{};
    auto                 snd = ex::let_value(ex::continues_on(ex::just(1), sch),
                             [other](int) noexcept { return ex::schedule(other); });
    static_assert(!has_completion_scheduler_for<decltype(snd), ex::set_value_t>);
    (void) snd;
  }

  TEST_CASE("let_value forwards the predecessor's error scheduler when only the predecessor "
            "can fail",
            "[adaptors][let_value]")
  {
    runtime_id_scheduler sch{42};
    // the predecessor has no value completions, so the function is never invoked
    auto snd  = ex::let_value(ex::continues_on(ex::just_error(1), sch),
                             []() noexcept { return ex::just(2); });
    auto csch = ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(snd), ex::env<>{});
    CHECK(csch.id_ == 42);
    static_assert(!has_completion_scheduler_for<decltype(snd), ex::set_value_t>);
  }

  // A sender that completes with a value on one scheduler, or with an error on another
  struct value_or_error_sender
  {
    using sender_concept = ex::sender_tag;
    using completion_signatures =
      ex::completion_signatures<ex::set_value_t(int), ex::set_error_t(std::exception_ptr)>;

    struct attrs
    {
      [[nodiscard]]
      auto
      query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> runtime_id_scheduler
      {
        return {42};
      }

      [[nodiscard]]
      auto
      query(ex::get_completion_scheduler_t<ex::set_error_t>) const noexcept -> runtime_id_scheduler
      {
        return {43};
      }
    };

    template <class Receiver>
    struct opstate : immovable
    {
      void start() & noexcept
      {
        ex::set_value(static_cast<Receiver&&>(rcvr_), 1);
      }

      Receiver rcvr_;
    };

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver rcvr) const -> opstate<Receiver>
    {
      return {{}, static_cast<Receiver&&>(rcvr)};
    }

    [[nodiscard]]
    auto get_env() const noexcept -> attrs
    {
      return {};
    }
  };

  TEST_CASE("let_value has no error completion scheduler when the predecessor's errors and the "
            "function's exceptions come from different places",
            "[adaptors][let_value]")
  {
    // This predecessor can complete with a value or an error, on different schedulers.
    value_or_error_sender pred;

    // The function is nothrow and the secondary sender cannot fail, so errors can only come
    // from the predecessor.
    auto nothrow_snd = ex::let_value(pred, [](int) noexcept { return ex::just(2); });
    auto csch        = ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(nothrow_snd),
                                                              ex::env<>{});
    CHECK(csch.id_ == 43);

    // The function is potentially-throwing, so error completions can come from both the
    // predecessor and from the invocation of the function.
    auto throwing_snd = ex::let_value(pred, [](int) { return ex::just(2); });
    static_assert(!has_completion_scheduler_for<decltype(throwing_snd), ex::set_error_t>);
    static_assert(has_completion_scheduler_for<decltype(throwing_snd), ex::set_value_t>);
  }

  TEST_CASE("let_value has an error completion scheduler when the predecessor's errors and the "
            "function's exceptions happen on the same scheduler",
            "[adaptors][let_value]")
  {
    runtime_id_scheduler sch{42};
    // This predecessor can complete with a value or an error, both on sch: continues_on
    // replays all of its child's completions there.
    auto pred = ex::continues_on(ex::just(1) | ex::then([](int i) { return i; }), sch);

    // The function is potentially-throwing, so error completions can come from both the
    // predecessor and from the invocation of the function, which happens where the
    // predecessor completes with a value. Both happen on sch.
    auto throwing_snd = ex::let_value(pred, [](int) { return ex::just(2); });
    auto csch         = ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(throwing_snd),
                                                              ex::env<>{});
    CHECK(csch.id_ == 42);
  }

  template <char ID>
  struct identifiable_domain : public STDEXEC::default_domain
  {};

  TEST_CASE("let_value tells the secondary sender that it starts on the predecessor's value "
            "completion scheduler, even when the predecessor can also complete with an error",
            "[adaptors][let_value]")
  {
    using scheduler_t = basic_inline_scheduler<identifiable_domain<'A'>>;

    scheduler_t sched;

    auto sndr = STDEXEC::schedule(sched)
              | STDEXEC::bulk(STDEXEC::par, 1, [](int) noexcept(false) -> void {})
              | STDEXEC::let_value(
                  []()
                  {
                    return STDEXEC::read_env(STDEXEC::get_start_scheduler)
                         | STDEXEC::then([]<typename T>(T)
                                         { STATIC_CHECK(std::same_as<T, scheduler_t>); });
                  });

    auto opstate = STDEXEC::connect(std::move(sndr), expect_void_receiver{});
    STDEXEC::start(opstate);
  }

  // A sender that says nothing about where it completes
  struct opaque_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    template <class Rcvr>
    struct op
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept
      {
        ex::set_value(static_cast<Rcvr&&>(rcvr_));
      }

      Rcvr rcvr_;
    };

    template <class Rcvr>
    auto connect(Rcvr rcvr) const -> op<Rcvr>
    {
      return op<Rcvr>{static_cast<Rcvr&&>(rcvr)};
    }
  };

  // A sender that completes with whether its receiver's environment says where
  // it starts
  struct start_scheduler_probe
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t(bool)>;

    template <class Rcvr>
    struct op
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept
      {
        constexpr bool sees_start_scheduler = requires(ex::env_of_t<Rcvr> const & env) {
          ex::get_start_scheduler(env);
        };
        ex::set_value(static_cast<Rcvr&&>(rcvr_), bool{sees_start_scheduler});
      }

      Rcvr rcvr_;
    };

    template <class Rcvr>
    auto connect(Rcvr rcvr) const -> op<Rcvr>
    {
      return op<Rcvr>{static_cast<Rcvr&&>(rcvr)};
    }
  };

  template <class Sndr, class Env>
  concept has_value_completion_scheduler_in = requires(Sndr const & sndr, Env const & env) {
    ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(sndr), env);
  };

  // The secondary sender starts where the predecessor completed with a value,
  // which is where the let_value started only if the predecessor completes with
  // a value where it starts.
  TEST_CASE("let_value hides the receiver's start scheduler from a secondary sender that may "
            "not start there",
            "[adaptors][let_value]")
  {
    ex::run_loop loop;
    auto         env = ex::prop{ex::get_start_scheduler, loop.get_scheduler()};
    using env_t      = decltype(env);

    // just() completes where it starts, which is not known after
    // opaque_sender{}.
    auto after_opaque = ex::let_value(opaque_sender{}, []() noexcept { return ex::just(); });
    static_assert(!has_value_completion_scheduler_in<decltype(after_opaque), env_t>);
    (void) after_opaque;

    // After a predecessor that completes where it starts, it is where the
    // let_value started.
    auto after_just = ex::let_value(ex::just(), []() noexcept { return ex::just(); });
    CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(after_just), env)
          == loop.get_scheduler());

    // At run time, the receiver's start scheduler is hidden from such a sender.
    auto [hidden] = ex::sync_wait(ex::let_value(opaque_sender{},
                                                []() noexcept { return start_scheduler_probe{}; }))
                      .value();
    CHECK_FALSE(hidden);

    auto [visible] = ex::sync_wait(
                       ex::let_value(ex::just(), []() noexcept { return start_scheduler_probe{}; }))
                       .value();
    CHECK(visible);
  }

  TEST_CASE("let_value gives its child the receiver's environment forwarded",
            "[adaptors][let_value]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::let_value(ex::read_env(fwd_query), [](int) { return ex::just(); });
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::let_value(ex::read_env(local_query), [](int) { return ex::just(); });
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }

  TEST_CASE("let_value gives the sender that the function returns the receiver's environment "
            "forwarded",
            "[adaptors][let_value]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The sender that the function returns sees the queries that are forwarded to children...
    auto fwd = ex::let_value(ex::just(), [] { return ex::read_env(fwd_query); });
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::let_value(ex::just(), [] { return ex::read_env(local_query); });
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }

  TEST_CASE("let_value resolves the scheduler on which the predecessor completes as a "
            "completion scheduler is resolved",
            "[adaptors][let_value]")
  {
    // The operation starts on a scheduler whose operations complete on another scheduler,
    // which is where get_completion_scheduler says that a sender that completes where it
    // starts completes.
    using landing_sched_t = basic_inline_scheduler<>;
    using takeoff_sched_t = relaying_inline_scheduler<landing_sched_t>;
    using env_t           = ex::prop<ex::get_start_scheduler_t, takeoff_sched_t>;

    auto pred = ex::just(1) | ex::then([](int i) noexcept { return i; });
    STATIC_REQUIRE(
      std::same_as<ex::__completion_scheduler_of_t<ex::set_value_t, decltype(pred), env_t>,
                   landing_sched_t>);

    // The secondary sender starts where the predecessor completed.
    auto snd = ex::let_value(pred,
                             [](int) noexcept
                             {
                               return ex::read_env(ex::get_start_scheduler)
                                    | ex::then([](landing_sched_t) noexcept {});
                             });
    STATIC_REQUIRE(ex::sender_in<decltype(snd), env_t>);
  }

  // A sender with the given value completions, which all happen on one scheduler. (It is
  // only connected.)
  template <class Sched, class... Values>
  struct many_values_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t(Values)...>;

    struct attrs
    {
      [[nodiscard]]
      auto query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> Sched
      {
        return sched_;
      }

      Sched sched_;
    };

    template <class Receiver>
    struct operation
    {
      void start() & noexcept
      {
        std::terminate();
      }

      Receiver rcvr_;
    };

    template <class Receiver>
    auto connect(Receiver rcvr) const -> operation<Receiver>
    {
      return {static_cast<Receiver&&>(rcvr)};
    }

    [[nodiscard]]
    auto get_env() const noexcept -> attrs
    {
      return {sched_};
    }

    Sched sched_;
  };

  TEST_CASE("let_value keeps one copy of the scheduler on which the predecessor completes, "
            "however many value completions the predecessor has",
            "[adaptors][let_value]")
  {
    using sched_t = runtime_id_scheduler;  // (a scheduler with state)

    auto fn = [](auto) noexcept
    {
      return ex::just();
    };
    auto id = [](auto value) noexcept
    {
      return value;
    };

    // Value completions with results of one size, so that the operations differ only in
    // what they keep for each completion.
    using one_t  = many_values_sender<sched_t, int>;
    using many_t = many_values_sender<sched_t, int, unsigned, float, char32_t, wchar_t>;

    // After a sender that is not a facade sender...
    using one_op_t =
      ex::connect_result_t<decltype(ex::let_value(one_t{{1}}, fn)), empty_recv::recv0>;
    using many_op_t =
      ex::connect_result_t<decltype(ex::let_value(many_t{{1}}, fn)), empty_recv::recv0>;
    STATIC_REQUIRE(sizeof(many_op_t) == sizeof(one_op_t));

    // ...and after one that is.
    using one_facade_op_t =
      ex::connect_result_t<decltype(ex::let_value(one_t{{1}} | ex::then(id), fn)),
                           empty_recv::recv0>;
    using many_facade_op_t =
      ex::connect_result_t<decltype(ex::let_value(many_t{{1}} | ex::then(id), fn)),
                           empty_recv::recv0>;
    STATIC_REQUIRE(sizeof(many_facade_op_t) == sizeof(one_facade_op_t));
  }

  TEST_CASE("let_value tells each secondary sender on which scheduler its value was sent",
            "[adaptors][let_value]")
  {
    struct val_domain
    {};
    struct err_domain
    {};

    using val_sched_t = basic_inline_scheduler<val_domain>;
    using err_sched_t = basic_inline_scheduler<err_domain>;

    // set_value_t(int) is sent on val_sched_t, and set_value_t(double) on err_sched_t,
    // where the function of upon_error is called.
    auto make = [](completion_channel channel)
    {
      return make_per_channel_scheduler_sender(val_sched_t{}, err_sched_t{}, err_sched_t{}, channel)
           | ex::upon_error([](int) noexcept { return 1.5; });
    };
    STATIC_REQUIRE(!has_completion_scheduler<ex::set_value_t,
                                             decltype(make(completion_channel::value)),
                                             ex::env<>>);

    // (It does not compile unless an int comes with val_sched_t as the start scheduler,
    // and a double with err_sched_t.)
    struct fn_t
    {
      auto operator()(int) const
      {
        return ex::read_env(ex::get_start_scheduler) | ex::then([](val_sched_t) { return 1; });
      }

      auto operator()(double) const
      {
        return ex::read_env(ex::get_start_scheduler) | ex::then([](err_sched_t) { return 2; });
      }
    };

    wait_for_value(ex::let_value(make(completion_channel::value), fn_t{}), 1);
    wait_for_value(ex::let_value(make(completion_channel::error), fn_t{}), 2);
  }
}  // namespace
