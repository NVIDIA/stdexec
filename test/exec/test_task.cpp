/*
 * Copyright (c) MAikel Nadolski
 * Copyright (c) 2021-2023 NVIDIA Corporation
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

#include <stdexec/coroutine.hpp>

#if !STDEXEC_NO_STDCPP_COROUTINES()
#  include <exec/async_scope.hpp>
#  include <exec/sender_for.hpp>
#  include <exec/single_thread_context.hpp>
#  include <exec/static_thread_pool.hpp>
#  include <exec/task.hpp>
#  include <exec/timed_thread_scheduler.hpp>

#  include <test_common/schedulers.hpp>

#  include <test_common/catch2.hpp>

#  include <coroutine>
#  include <exception>
#  if __has_include(<stop_token>)
#    include <stop_token>
#  endif
#  include <string>

namespace ex = STDEXEC;
using namespace std::string_literals;

namespace
{
  // This is a work-around for clang-12 bugs in Release mode
  thread_local constinit int thread_id = 0;

  static_assert(STDEXEC::sender<exec::task<void>>);

  // Apple clang and MSVC generate bad code for this function in Release mode,
  // so mark it as noinline as a workaround.
#  if STDEXEC_APPLE_CLANG() || STDEXEC_MSVC()
  STDEXEC_ATTRIBUTE(noinline)
#  endif
  auto get_id() -> int
  {
    return thread_id;
  }

#  if !STDEXEC_APPLE_CLANG()
  auto test_stickiness_for_two_single_thread_contexts_nested(ex::scheduler auto scheduler1,
                                                             ex::scheduler auto,
                                                             auto id1,
                                                             auto id2) -> exec::task<void>
  {
    CHECK(get_id() == id2);                              // This task is started in context2
    co_await ex::schedule(scheduler1);                   // Try to ex::schedule in context1
    CHECK(get_id() == id2);                              // But this task is still in context2
    co_await exec::reschedule_coroutine_on(scheduler1);  // Transition to context1
    CHECK(get_id() == id1);                              // Now we are in context1
  }  // Reschedules back to context2

  auto test_stickiness_for_two_single_thread_contexts_(auto scheduler1,
                                                       auto scheduler2,
                                                       auto id1,
                                                       auto id2) -> exec::task<void>
  {
    CHECK(get_id() == id1);             // This task is start in context1
    co_await ex::schedule(scheduler2);  // Try to ex::schedule in context2
    CHECK(get_id() == id1);             // But this task is still in context1
    co_await (ex::schedule(scheduler1) | ex::then([&] { CHECK(get_id() == id1); }));
    co_await (ex::schedule(scheduler2) | ex::then([&] { CHECK(get_id() == id2); }));
    CHECK(get_id() == id1);
    co_await exec::reschedule_coroutine_on(scheduler2);  // Transition to context2
    CHECK(get_id() == id2);                              // Now we are in context2
    // Child task inherits context2
    co_await test_stickiness_for_two_single_thread_contexts_nested(scheduler1,
                                                                   scheduler2,
                                                                   id1,
                                                                   id2);
    CHECK(get_id() == id2);  // Child task is done, we are still in context2
  }  // Reschedules back to context1

  auto test_stickiness_for_two_single_thread_contexts_with_sender_(auto scheduler1,
                                                                   auto scheduler2,
                                                                   auto id1,
                                                                   auto id2) -> exec::task<void>
  {
    co_await exec::reschedule_coroutine_on(scheduler2);  // Transition to context2
    CHECK(get_id() == id2);                              // Now we are in context2
    // Child task inherits context2
    co_await (
      test_stickiness_for_two_single_thread_contexts_nested(scheduler1, scheduler2, id1, id2)
      | ex::then([&] { CHECK(get_id() == id2); }));
  }

  auto test_stickiness_for_two_single_thread_contexts(auto scheduler1,
                                                      auto scheduler2,
                                                      auto id1,
                                                      auto id2) -> exec::task<void>
  {
    co_await exec::reschedule_coroutine_on(scheduler1);
    CHECK(get_id() == id1);
    co_await test_stickiness_for_two_single_thread_contexts_(scheduler1, scheduler2, id1, id2);
    CHECK(get_id() == id1);
  }

  auto test_stickiness_for_two_single_thread_contexts_with_sender(auto scheduler1,
                                                                  auto scheduler2,
                                                                  auto id1,
                                                                  auto id2) -> exec::task<void>
  {
    co_await exec::reschedule_coroutine_on(scheduler1);
    CHECK(get_id() == id1);
    co_await test_stickiness_for_two_single_thread_contexts_with_sender_(scheduler1,
                                                                         scheduler2,
                                                                         id1,
                                                                         id2);
    CHECK(get_id() == id1);
  }

  TEST_CASE("Test stickiness with two single threads", "[types][sticky][task]")
  {
    [[maybe_unused]]
    // repeat this test 1000 times because it can expose race conditions
    int                         i = GENERATE(repeat(1000, values({1})));
    exec::single_thread_context context1;
    exec::single_thread_context context2;
    ex::scheduler auto          scheduler1 = context1.get_scheduler();
    ex::scheduler auto          scheduler2 = context2.get_scheduler();
    ex::sync_wait(ex::when_all(ex::schedule(scheduler1) | ex::then([] { thread_id = 1; }),
                               ex::schedule(scheduler2) | ex::then([] { thread_id = 2; })));
    auto id1 = 1;
    auto id2 = 2;
    auto t   = test_stickiness_for_two_single_thread_contexts(scheduler1, scheduler2, id1, id2);
    ex::sync_wait(std::move(t));
  }

  TEST_CASE("Test stickiness with two single threads with on", "[types][sticky][task]")
  {
    [[maybe_unused]]
    // repeat this test 1000 times because it can expose race conditions
    int                         i = GENERATE(repeat(1000, values({1})));
    exec::single_thread_context context1;
    exec::single_thread_context context2;
    ex::scheduler auto          scheduler1 = context1.get_scheduler();
    ex::scheduler auto          scheduler2 = context2.get_scheduler();
    ex::sync_wait(ex::when_all(ex::schedule(scheduler1) | ex::then([] { thread_id = 1; }),
                               ex::schedule(scheduler2) | ex::then([] { thread_id = 2; })));
    auto id1 = 1;
    auto id2 = 2;
    auto t   = ex::starts_on(
      scheduler1,
      test_stickiness_for_two_single_thread_contexts_(scheduler1, scheduler2, id1, id2));
    ex::sync_wait(std::move(t) | ex::then([&] { CHECK(get_id() == id1); }));
  }

  TEST_CASE("Test stickiness with two single threads with sender", "[types][sticky][task]")
  {
    [[maybe_unused]]
    // repeat this test 1000 times because it can expose race conditions
    int                         i = GENERATE(repeat(1000, values({1})));
    exec::single_thread_context context1;
    exec::single_thread_context context2;
    ex::scheduler auto          scheduler1 = context1.get_scheduler();
    ex::scheduler auto          scheduler2 = context2.get_scheduler();
    ex::sync_wait(ex::when_all(ex::schedule(scheduler1) | ex::then([] { thread_id = 1; }),
                               ex::schedule(scheduler2) | ex::then([] { thread_id = 2; })));
    auto id1 = 1;
    auto id2 = 2;
    auto t =
      test_stickiness_for_two_single_thread_contexts_with_sender(scheduler1, scheduler2, id1, id2);
    ex::sync_wait(std::move(t));
  }

  TEST_CASE("Test stickiness with two single threads with sender with starts_on",
            "[types][sticky][task]")
  {
    [[maybe_unused]]
    // repeat this test 1000 times because it can expose race conditions
    int                         i = GENERATE(repeat(1000, values({1})));
    exec::single_thread_context context1;
    exec::single_thread_context context2;
    ex::scheduler auto          scheduler1 = context1.get_scheduler();
    ex::scheduler auto          scheduler2 = context2.get_scheduler();
    ex::sync_wait(ex::when_all(ex::schedule(scheduler1) | ex::then([] { thread_id = 1; }),
                               ex::schedule(scheduler2) | ex::then([] { thread_id = 2; })));
    auto id1 = 1;
    auto id2 = 2;
    auto t   = ex::starts_on(scheduler1,
                           test_stickiness_for_two_single_thread_contexts_with_sender_(scheduler1,
                                                                                       scheduler2,
                                                                                       id1,
                                                                                       id2));
    ex::sync_wait(std::move(t) | ex::then([&] { CHECK(get_id() == id1); }));
  }

  TEST_CASE("Use two inline schedulers", "[types][sticky][task]")
  {
    [[maybe_unused]]
    // repeat this test 1000 times because it can expose race conditions
    int                i          = GENERATE(repeat(1000, values({1})));
    ex::scheduler auto scheduler1 = STDEXEC::inline_scheduler{};
    ex::scheduler auto scheduler2 = STDEXEC::inline_scheduler{};
    ex::sync_wait(ex::when_all(ex::schedule(scheduler1) | ex::then([] { thread_id = 0; }),
                               ex::schedule(scheduler2) | ex::then([] { thread_id = 0; })));
    auto id1 = 0;
    auto id2 = 0;
    auto t   = test_stickiness_for_two_single_thread_contexts(scheduler1, scheduler2, id1, id2);
    ex::sync_wait(std::move(t));
  }
#  endif

  auto test_stick_on_main_nested(ex::scheduler auto sched1,
                                 ex::scheduler auto,
                                 auto                  id_main_thread,
                                 [[maybe_unused]] auto id1,
                                 [[maybe_unused]] auto id2) -> exec::task<void>
  {
    CHECK(get_id() == id_main_thread);
    co_await ex::schedule(sched1);
    CHECK(get_id() == id_main_thread);
  }

  auto test_stick_on_main(ex::scheduler auto    sched1,
                          ex::scheduler auto    sched2,
                          auto                  id_main_thread,
                          [[maybe_unused]] auto id1,
                          [[maybe_unused]] auto id2) -> exec::task<void>
  {
    CHECK(get_id() == id_main_thread);
    co_await ex::schedule(sched1);
    CHECK(get_id() == id_main_thread);
    co_await ex::schedule(sched2);
    CHECK(get_id() == id_main_thread);
    co_await test_stick_on_main_nested(sched1, sched2, id_main_thread, id1, id2);
    CHECK(get_id() == id_main_thread);
  }

  TEST_CASE("Stick on main thread if completes_inline is not used", "[types][sticky][task]")
  {
    exec::single_thread_context context1;
    exec::single_thread_context context2;
    ex::scheduler auto          scheduler1 = context1.get_scheduler();
    ex::scheduler auto          scheduler2 = context2.get_scheduler();
    ex::sync_wait(ex::when_all(ex::schedule(scheduler1) | ex::then([] { thread_id = 1; }),
                               ex::schedule(scheduler2) | ex::then([] { thread_id = 2; })));
    auto id1            = 1;
    auto id2            = 2;
    auto id_main_thread = 0;
    auto t              = test_stick_on_main(scheduler1, scheduler2, id_main_thread, id1, id2);
    ex::sync_wait(std::move(t));
  }

  auto check_stop_possible() -> exec::task<void>
  {
    auto stop_token = co_await STDEXEC::get_stop_token();
    CHECK(stop_token.stop_possible());
  }

  TEST_CASE("task - stop token is forwarded", "[types][task]")
  {
    exec::single_thread_context context{};
    exec::async_scope           scope;
    scope.spawn(STDEXEC::starts_on(context.get_scheduler(), check_stop_possible()));
    CHECK(STDEXEC::sync_wait(scope.on_empty()));
  }

  TEST_CASE("task - can stop early", "[types][task]")
  {
    int  count = 0;
    auto work  = [](int& count) -> exec::task<void>
    {
      count += 1;
      co_await [](int& count) -> exec::task<void>
      {
        count += 2;
        co_await STDEXEC::just_stopped();
        count += 4;
      }(count);
      count += 8;
    }(count);

    auto res = STDEXEC::sync_wait(std::move(work));
    CHECK(!res.has_value());
    CHECK(count == 3);
  }

  TEST_CASE("task - can co_await task wrapped in write_env", "[types][task]")
  {
    STDEXEC::sync_wait(
      []() -> exec::task<void>
      {
        co_await STDEXEC::write_env(
          []() -> exec::task<void>
          {
            auto token = co_await STDEXEC::get_stop_token();
            assert(!token.stop_possible());
            (void) token;
          }(),
          STDEXEC::prop{STDEXEC::get_stop_token, STDEXEC::never_stop_token{}});
      }());
  }

  struct test_domain
  {
    template <exec::sender_for<ex::then_t> _Sender>
    static constexpr auto transform_sender(STDEXEC::set_value_t, _Sender&&, auto&&...) noexcept
    {
      return ex::just("goodbye"s);
    }
  };

  struct test_task_context
  {
    constexpr test_task_context(auto&&...) noexcept {}

    template <class _ThisPromise>
    using promise_context_t = test_task_context;

    template <class, class>
    using awaiter_context_t = test_task_context;

    static constexpr auto query(ex::get_start_scheduler_t) noexcept
    {
      return basic_inline_scheduler<test_domain>{};
    }
  };

  template <class T>
  using test_task = exec::basic_task<T, test_task_context>;

  TEST_CASE("task - can co_await a sender adaptor closure object", "[types][task]")
  {
    auto salutation = []() -> test_task<std::string>
    {
      co_return co_await ex::then([] { return "hello"s; });
    }();
    auto [msg] = STDEXEC::sync_wait(std::move(salutation)).value();
    CHECK(msg == "goodbye"s);
  }

#  if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("task - can error early", "[types][task]")
  {
    int  count = 0;
    auto work  = [](int& count) -> exec::task<void>
    {
      count += 1;
      co_await [](int& count) -> exec::task<void>
      {
        count += 2;
        co_await STDEXEC::just_error(std::runtime_error("on noes"));
        count += 4;
      }(count);
      count += 8;
    }(count);

    try
    {
      STDEXEC::sync_wait(std::move(work));
      CHECK(false);
    }
    catch (std::runtime_error const & e)
    {
      CHECK(std::string_view(e.what()) == "on noes");
    }
    CHECK(count == 3);
  }

#    if !STDEXEC_APPLE_CLANG()
  // A scheduler that never manages to schedule anything.
  struct failing_scheduler
  {
    using scheduler_concept = ex::scheduler_tag;

    struct sender
    {
      using sender_concept = ex::sender_tag;
      using completion_signatures =
        ex::completion_signatures<ex::set_value_t(), ex::set_error_t(std::exception_ptr)>;

      template <ex::receiver Receiver>
      struct opstate
      {
        void start() & noexcept
        {
          ex::set_error(std::move(rcvr_),
                        std::make_exception_ptr(std::runtime_error("cannot schedule")));
        }

        Receiver rcvr_;
      };

      template <ex::receiver Receiver>
      auto connect(Receiver rcvr) const -> opstate<Receiver>
      {
        return {std::move(rcvr)};
      }

      [[nodiscard]]
      auto get_env() const noexcept
      {
        return ex::prop{ex::get_completion_scheduler<ex::set_value_t>, failing_scheduler{}};
      }
    };

    [[nodiscard]]
    auto schedule() const noexcept -> sender
    {
      return {};
    }

    auto operator==(failing_scheduler const &) const noexcept -> bool = default;
  };

  TEST_CASE("task - can catch the error of reschedule_coroutine_on", "[types][task]")
  {
    auto work = []() -> exec::task<std::string>
    {
      try
      {
        co_await exec::reschedule_coroutine_on(failing_scheduler{});
      }
      catch (std::runtime_error const & e)
      {
        co_return e.what();
      }
      co_return "";
    };

    auto [what] = STDEXEC::sync_wait(work()).value();
    CHECK(what == "cannot schedule");
  }
#    endif  // !STDEXEC_APPLE_CLANG()
#  endif    // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  // Regression tests for https://github.com/NVIDIA/stdexec/issues/2134: the
  // schedulers of exec::static_thread_pool and exec::timed_thread_context used
  // to be missing the `scheduler_concept` nested alias required by the
  // scheduler concept, which made exec::task's internal __any_scheduler
  // conversion fail to compile when such a task was co_started on them.
  TEST_CASE("task - can be started on a static_thread_pool scheduler", "[types][task]")
  {
    exec::static_thread_pool pool{2};
    bool                     ran = false;
    // Keep the closure a temporary inside the full expression: the task is
    // lazy, so the closure (and its by-reference capture) must outlive the
    // point at which the pool thread resumes the coroutine.
    auto op_state = STDEXEC::sync_wait(STDEXEC::starts_on(pool.get_scheduler(),
                                                          [&]() -> exec::task<void>
                                                          {
                                                            ran = true;
                                                            co_return;
                                                          }()));
    REQUIRE(op_state);
    CHECK(ran);
  }

  TEST_CASE("task - can be started on a timed_thread_context scheduler", "[types][task]")
  {
    exec::timed_thread_context ctx;
    bool                       ran      = false;
    auto                       op_state = STDEXEC::sync_wait(STDEXEC::starts_on(ctx.get_scheduler(),
                                                          [&]() -> exec::task<void>
                                                          {
                                                            ran = true;
                                                            co_return;
                                                          }()));
    REQUIRE(op_state);
    CHECK(ran);
  }

#  if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
  // A minimal coroutine whose environment provides a std::stop_token, for
  // awaiting a task from a parent whose token is not inplace_stop_token.
  struct std_stop_token_parent
  {
    struct env
    {
      [[nodiscard]]
      auto query(ex::get_stop_token_t) const noexcept -> std::stop_token
      {
        return token_;
      }

      [[nodiscard]]
      auto query(ex::get_start_scheduler_t) const noexcept -> ex::inline_scheduler
      {
        return ex::inline_scheduler{};
      }

      std::stop_token token_;
    };

    struct promise_type
    {
      auto get_return_object() noexcept -> std_stop_token_parent
      {
        return {std::coroutine_handle<promise_type>::from_promise(*this)};
      }

      auto initial_suspend() noexcept -> std::suspend_always
      {
        return {};
      }

      auto final_suspend() noexcept -> std::suspend_always
      {
        return {};
      }

      void return_void() noexcept {}

      void unhandled_exception() noexcept
      {
        std::terminate();
      }

      auto unhandled_stopped() noexcept -> std::coroutine_handle<>
      {
        std::terminate();
      }

      template <class Awaitable>
      auto await_transform(Awaitable&& awaitable)
      {
        return ex::as_awaitable(static_cast<Awaitable&&>(awaitable), *this);
      }

      [[nodiscard]]
      auto get_env() const noexcept -> env
      {
        return env{token_};
      }

      std::stop_token token_;
    };

    std::coroutine_handle<promise_type> handle_;
  };

  auto record_stop_requested(bool& stop_requested) -> exec::task<void>
  {
    auto token     = co_await ex::get_stop_token();
    stop_requested = token.stop_requested();
  }

  auto await_task(bool& stop_requested) -> std_stop_token_parent
  {
    co_await record_stop_requested(stop_requested);
  }

  TEST_CASE("task - stop token is forwarded from a std::stop_token parent", "[types][task]")
  {
    for (bool request_stop: {false, true})
    {
      std::stop_source source;
      bool             stop_requested = !request_stop;
      auto             parent         = await_task(stop_requested);
      parent.handle_.promise().token_ = source.get_token();
      if (request_stop)
        source.request_stop();

      parent.handle_.resume();
      CHECK(parent.handle_.done());
      CHECK(stop_requested == request_stop);
      parent.handle_.destroy();
    }
  }
#  endif
}  // namespace

#endif
