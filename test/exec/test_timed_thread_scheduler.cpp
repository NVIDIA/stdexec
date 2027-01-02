/*
 * Copyright (c) 2024 Maikel Nadolski
 * Copyright (c) 2024 NVIDIA Corporation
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

#include <exec/timed_thread_scheduler.hpp>

#include "test_common/catch2.hpp"  // IWYU pragma: keep
#include "test_common/receivers.hpp"

#include <exec/async_scope.hpp>
#include <exec/repeat_until.hpp>
#include <exec/when_any.hpp>

#include <atomic>
#include <chrono>
#include <concepts>
#include <future>
#include <optional>
#if __has_include(<stop_token>)
#  include <stop_token>
#endif
#include <thread>
#include <utility>

// Avoid a TSAN bug in GCC 11 and earlier
#if STDEXEC_GCC() && STDEXEC_GCC_VERSION < 1200 && defined(__SANITIZE_THREAD__)
// nothing
#else
namespace
{
  struct schedule_after_only_scheduler
  {
    using scheduler_concept = STDEXEC::scheduler_tag;
    using time_point        = std::chrono::steady_clock::time_point;
    using duration          = time_point::duration;

    struct sender;

    constexpr auto
    operator==(schedule_after_only_scheduler const &) const noexcept -> bool = default;

    [[nodiscard]]
    auto now() const noexcept -> time_point
    {
      return std::chrono::steady_clock::now();
    }

    [[nodiscard]]
    auto schedule() const noexcept -> sender;

    [[nodiscard]]
    auto schedule_after(duration) const noexcept -> sender;
  };

  struct schedule_after_only_scheduler::sender
  {
    using sender_concept        = STDEXEC::sender_tag;
    using completion_signatures = STDEXEC::completion_signatures<STDEXEC::set_value_t()>;

    struct attrs
    {
      [[nodiscard]]
      auto query(STDEXEC::get_completion_scheduler_t<STDEXEC::set_value_t>) const noexcept
        -> schedule_after_only_scheduler
      {
        return {};
      }
    };

    template <class Receiver>
    struct operation
    {
      void start() & noexcept
      {
        STDEXEC::set_value(static_cast<Receiver &&>(receiver_));
      }

      Receiver receiver_;
    };

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver receiver) const -> operation<Receiver>
    {
      return {static_cast<Receiver &&>(receiver)};
    }

    [[nodiscard]]
    constexpr auto get_env() const noexcept -> attrs
    {
      return {};
    }
  };

  auto schedule_after_only_scheduler::schedule() const noexcept -> sender
  {
    return {};
  }

  auto schedule_after_only_scheduler::schedule_after(duration) const noexcept -> sender
  {
    return {};
  }

  template <class CompletionScheduler>
  struct sender_with_completion_scheduler
  {
    using sender_concept        = STDEXEC::sender_tag;
    using completion_signatures = STDEXEC::completion_signatures<STDEXEC::set_value_t()>;

    struct attrs
    {
      [[nodiscard]]
      auto query(STDEXEC::get_completion_scheduler_t<STDEXEC::set_value_t>) const noexcept
        -> CompletionScheduler
      {
        return {};
      }
    };

    template <class Receiver>
    struct operation
    {
      void start() & noexcept
      {
        STDEXEC::set_value(static_cast<Receiver &&>(receiver_));
      }

      Receiver receiver_;
    };

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver receiver) const -> operation<Receiver>
    {
      return {static_cast<Receiver &&>(receiver)};
    }

    [[nodiscard]]
    constexpr auto get_env() const noexcept -> attrs
    {
      return {};
    }
  };

  struct schedule_after_delegating_scheduler
  {
    using scheduler_concept = STDEXEC::scheduler_tag;
    using time_point        = std::chrono::steady_clock::time_point;
    using duration          = time_point::duration;
    using sender            = sender_with_completion_scheduler<schedule_after_only_scheduler>;

    constexpr auto
    operator==(schedule_after_delegating_scheduler const &) const noexcept -> bool = default;

    [[nodiscard]]
    auto now() const noexcept -> time_point
    {
      return std::chrono::steady_clock::now();
    }

    [[nodiscard]]
    auto schedule() const noexcept -> sender
    {
      return {};
    }

    [[nodiscard]]
    auto schedule_after(duration) const noexcept -> sender
    {
      return {};
    }
  };

  struct schedule_at_delegating_scheduler
  {
    using scheduler_concept = STDEXEC::scheduler_tag;
    using time_point        = std::chrono::steady_clock::time_point;
    using duration          = time_point::duration;
    using sender            = sender_with_completion_scheduler<schedule_after_only_scheduler>;

    constexpr auto
    operator==(schedule_at_delegating_scheduler const &) const noexcept -> bool = default;

    [[nodiscard]]
    auto now() const noexcept -> time_point
    {
      return std::chrono::steady_clock::now();
    }

    [[nodiscard]]
    auto schedule() const noexcept -> sender
    {
      return {};
    }

    [[nodiscard]]
    auto schedule_at(time_point) const noexcept -> sender
    {
      return {};
    }
  };

  TEST_CASE("timed_thread_scheduler - unused context",
            "[types][timed_thread_scheduler][schedulers]")
  {
    using scheduler_t = exec::timed_thread_scheduler;

    static_assert(exec::__timed_scheduler<scheduler_t>);
    static_assert(std::same_as<exec::schedule_after_result_t<scheduler_t>,
                               decltype(exec::schedule_after(
                                 std::declval<scheduler_t>(),
                                 std::declval<exec::duration_of_t<scheduler_t> const &>()))>);
    static_assert(std::same_as<exec::schedule_at_result_t<scheduler_t>,
                               decltype(exec::schedule_at(
                                 std::declval<scheduler_t>(),
                                 std::declval<exec::time_point_of_t<scheduler_t> const &>()))>);
    exec::timed_thread_context context;
  }

  TEST_CASE("timed_thread_scheduler - now", "[timed_thread_scheduler][now]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    auto                         tp        = exec::now(scheduler);
    REQUIRE(tp.time_since_epoch().count() > 0);
  }

  TEST_CASE("timed_thread_scheduler - schedule", "[timed_thread_scheduler][schedule]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    CHECK(STDEXEC::sync_wait(STDEXEC::schedule(scheduler)));
  }

  TEST_CASE("timed_thread_scheduler - schedule_at", "[timed_thread_scheduler][schedule_at]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    auto                         now       = exec::now(scheduler);
    auto                         tp        = now + std::chrono::milliseconds(10);
    CHECK(STDEXEC::sync_wait(exec::schedule_at(scheduler, tp)));
  }

  TEST_CASE("timed_thread_scheduler - schedule_after", "[timed_thread_scheduler][schedule_at]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    auto                         duration  = std::chrono::milliseconds(10);
    CHECK(STDEXEC::sync_wait(exec::schedule_after(scheduler, duration)));
  }

  TEST_CASE("timed scheduler fallbacks advertise completion schedulers",
            "[timed_scheduler][completion_scheduler]")
  {
    static_assert(exec::timed_scheduler<schedule_after_only_scheduler>);

    exec::timed_thread_context   context;
    exec::timed_thread_scheduler timed_scheduler = context.get_scheduler();
    auto after_sender = exec::schedule_after(timed_scheduler, std::chrono::milliseconds(10));

    CHECK(STDEXEC::get_completion_scheduler<STDEXEC::set_value_t>(STDEXEC::get_env(after_sender))
          == timed_scheduler);

    schedule_after_only_scheduler after_only_scheduler;
    auto at_sender = exec::schedule_at(after_only_scheduler, exec::now(after_only_scheduler));

    CHECK(STDEXEC::get_completion_scheduler<STDEXEC::set_value_t>(STDEXEC::get_env(at_sender))
          == after_only_scheduler);
    CHECK(STDEXEC::sync_wait(std::move(at_sender)));
  }

  TEST_CASE("timed scheduler fallbacks do not invent completion schedulers",
            "[timed_scheduler][completion_scheduler]")
  {
    using completion_scheduler_query = STDEXEC::get_completion_scheduler_t<STDEXEC::set_value_t>;

    static_assert(exec::timed_scheduler<schedule_after_delegating_scheduler>);
    using at_sender_t = decltype(exec::schedule_at(
      std::declval<schedule_after_delegating_scheduler>(),
      std::declval<exec::time_point_of_t<schedule_after_delegating_scheduler> const &>()));
    static_assert(!STDEXEC::__callable<completion_scheduler_query, STDEXEC::env_of_t<at_sender_t>>);

    static_assert(exec::timed_scheduler<schedule_at_delegating_scheduler>);
    using after_sender_t = decltype(exec::schedule_after(
      std::declval<schedule_at_delegating_scheduler>(),
      std::declval<exec::duration_of_t<schedule_at_delegating_scheduler> const &>()));
    static_assert(
      !STDEXEC::__callable<completion_scheduler_query, STDEXEC::env_of_t<after_sender_t>>);

    schedule_after_delegating_scheduler after_scheduler;
    CHECK(STDEXEC::sync_wait(exec::schedule_at(after_scheduler, exec::now(after_scheduler))));

    schedule_at_delegating_scheduler at_scheduler;
    CHECK(STDEXEC::sync_wait(exec::schedule_after(at_scheduler, std::chrono::milliseconds(0))));
  }

  TEST_CASE("timed_thread_scheduler - when_any", "[timed_thread_scheduler][when_any]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    auto                         duration1 = std::chrono::milliseconds(10);
    auto                         duration2 = std::chrono::seconds(5);
    auto                         shorter = exec::when_any(exec::schedule_after(scheduler, duration1)
                                    | STDEXEC::then([] { return 1; }),
                                  exec::schedule_after(scheduler, duration2)
                                    | STDEXEC::then([] { return 2; }));
    auto                         t0      = std::chrono::steady_clock::now();
    auto [n]                             = STDEXEC::sync_wait(std::move(shorter)).value();
    auto t1                              = std::chrono::steady_clock::now();
    auto duration                        = t1 - t0;
    CHECK(duration1 <= duration);
    CHECK(n == 1);
  }

  TEST_CASE("timed_thread_scheduler - more when_any", "[timed_thread_scheduler][when_any]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    auto                         duration1 = std::chrono::milliseconds(10);
    auto                         duration2 = std::chrono::seconds(5);
    auto                         shorter =
      exec::when_any(exec::schedule_after(scheduler, duration1) | STDEXEC::then([] { return 1; }),
                     exec::schedule_after(scheduler, duration2) | STDEXEC::then([] { return 2; }),
                     exec::schedule_after(scheduler, duration2) | STDEXEC::then([] { return 3; }),
                     exec::schedule_after(scheduler, duration2) | STDEXEC::then([] { return 4; }),
                     exec::schedule_after(scheduler, duration2) | STDEXEC::then([] { return 5; }),
                     exec::schedule_after(scheduler, duration2) | STDEXEC::then([] { return 6; }),
                     exec::schedule_after(scheduler, duration2) | STDEXEC::then([] { return 7; }));
    auto t0       = std::chrono::steady_clock::now();
    auto [n]      = STDEXEC::sync_wait(std::move(shorter)).value();
    auto t1       = std::chrono::steady_clock::now();
    auto duration = t1 - t0;
    CHECK(duration1 <= duration);
    CHECK(n == 1);
  }

  TEST_CASE("timed_thread_scheduler - stop on the context thread completes inline",
            "[timed_thread_scheduler][when_any]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    exec::async_scope            scope;
    bool                         completed_before_start_returned = false;
    STDEXEC::sync_wait(
      STDEXEC::schedule(scheduler)
      | STDEXEC::then(
        [&]
        {
          bool completed = false;
          scope.spawn(exec::when_any(exec::schedule_after(scheduler, std::chrono::seconds(5)),
                                     STDEXEC::just())
                      | STDEXEC::then([&completed] { completed = true; }));
          completed_before_start_returned = completed;
        }));
    CHECK(completed_before_start_returned);
    CHECK(STDEXEC::sync_wait(scope.on_empty()));
  }

  TEST_CASE("timed_thread_scheduler - destroying the context completes a queued stop",
            "[timed_thread_scheduler][stop]")
  {
    // Each iteration hits the window with high but not certain probability (the context thread
    // can wake up and drain the stop command first); repeat so a regression is reliably caught.
    for (int i = 0; i < 5; ++i)
    {
      bool                                      stopped = false;
      STDEXEC::inplace_stop_source              source;
      std::optional<exec::timed_thread_context> context{std::in_place};
      auto env = STDEXEC::prop{STDEXEC::get_stop_token, source.get_token()};
      auto op  = STDEXEC::connect(exec::schedule_after(context->get_scheduler(),
                                                      std::chrono::hours(1)),
                                 expect_stopped_receiver_ex{env, stopped});
      STDEXEC::start(op);
      // Let the context thread put the operation in its heap and go to sleep.
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
      // Queue a stop command, then stop the context before the sleeping thread can wake and
      // drain it: the thread sees both at once and takes the shutdown path.
      source.request_stop();
      context.reset();
      CHECK(stopped);
    }
  }

  struct atomic_receiver
  {
    using receiver_concept = STDEXEC::receiver_tag;

    enum completion
    {
      none,
      value,
      stopped
    };

    void set_value() noexcept
    {
      completion_->store(value);
    }

    void set_stopped() noexcept
    {
      completion_->store(stopped);
    }

    [[nodiscard]]
    auto get_env() const noexcept
    {
      return STDEXEC::prop{STDEXEC::get_stop_token, token_};
    }

    STDEXEC::inplace_stop_token token_;
    std::atomic<completion>    *completion_;
  };

  TEST_CASE("timed_thread_scheduler - stop requested while the operation starts",
            "[timed_thread_scheduler][stop]")
  {
    exec::timed_thread_context                  context;
    std::atomic<STDEXEC::inplace_stop_source *> to_stop{nullptr};
    std::atomic<bool>                           done{false};
    std::thread                                 stopper{[&]
                        {
                          while (!done.load())
                          {
                            if (auto *source = to_stop.load())
                            {
                              source->request_stop();
                              to_stop.store(nullptr);
                            }
                          }
                        }};

    // The stop command rarely gets into the queue ahead of the schedule command; repeat so a
    // regression is likely caught.
    auto       last   = atomic_receiver::stopped;
    auto const finish = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (last == atomic_receiver::stopped && std::chrono::steady_clock::now() < finish)
    {
      STDEXEC::inplace_stop_source             source;
      std::atomic<atomic_receiver::completion> completion{atomic_receiver::none};
      auto op = STDEXEC::connect(exec::schedule_after(context.get_scheduler(),
                                                      std::chrono::seconds(10)),
                                 atomic_receiver{source.get_token(), &completion});
      to_stop.store(&source);
      STDEXEC::start(op);
      while ((last = completion.load()) == atomic_receiver::none || to_stop.load())
        std::this_thread::yield();
    }
    done.store(true);
    stopper.join();
    CHECK(last == atomic_receiver::stopped);
  }

  TEST_CASE("timed_thread_scheduler - rescheduling on the context thread does not starve others",
            "[timed_thread_scheduler][schedule]")
  {
    // The loop gives up at some point so that a regression fails the test instead of hanging it.
    auto const        give_up   = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool              timed_out = false;
    exec::async_scope scope;
    auto              reschedule_until = [&](exec::timed_thread_scheduler scheduler, auto done)
    {
      scope.spawn(exec::repeat_until(STDEXEC::schedule(scheduler)
                                     | STDEXEC::then(
                                       [&timed_out, give_up, done]() noexcept
                                       {
                                         timed_out = std::chrono::steady_clock::now() > give_up;
                                         return timed_out || done();
                                       })));
    };

    SECTION("a timer and work from another thread run")
    {
      exec::timed_thread_context   context;
      exec::timed_thread_scheduler scheduler = context.get_scheduler();
      std::atomic<bool>            done{false};
      reschedule_until(scheduler, [&done]() noexcept { return done.load(); });
      CHECK(STDEXEC::sync_wait(exec::schedule_after(scheduler, std::chrono::milliseconds(10))));
      CHECK(STDEXEC::sync_wait(STDEXEC::schedule(scheduler)));
      done = true;
      CHECK(STDEXEC::sync_wait(scope.on_empty()));
    }

    SECTION("the context can be destroyed")
    {
      {
        exec::timed_thread_context context;
        reschedule_until(context.get_scheduler(), []() noexcept { return false; });
      }
      CHECK(STDEXEC::sync_wait(scope.on_empty()));
    }

    CHECK_FALSE(timed_out);
  }

  TEST_CASE("timed_thread_scheduler - many timers with async scope",
            "[timed_thread_scheduler][async_scope]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    exec::async_scope            scope;
    int                          counter  = 0;
    int                          ntimers  = 1'000;
    auto                         now      = exec::now(scheduler);
    auto                         deadline = now + std::chrono::milliseconds(100);
    auto                         t0       = std::chrono::steady_clock::now();
    for (int i = 0; i < ntimers; ++i)
    {
      scope.spawn(exec::schedule_at(scheduler, deadline)
                  | STDEXEC::then([&counter] { ++counter; }));
    }
    CHECK(STDEXEC::sync_wait(scope.on_empty()));
    auto t1 = std::chrono::steady_clock::now();
    CHECK(counter == ntimers);
    auto duration = t1 - t0;
    CHECK(duration > std::chrono::milliseconds(100));
  }

#  if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
  // GCC 12 wrongly warns that connect's copy of the receiver's std::stop_token (in the
  // environment it passes to transform_sender) can free the shared stop state before the
  // receiver is moved. The receiver's own reference keeps the state alive.
  STDEXEC_PRAGMA_PUSH()
  STDEXEC_PRAGMA_IGNORE_GNU("-Wuse-after-free")

  enum class completion
  {
    value,
    stopped
  };

  struct std_stop_token_receiver
  {
    using receiver_concept = STDEXEC::receiver_tag;

    void set_value() && noexcept
    {
      done_->set_value(completion::value);
    }

    void set_stopped() && noexcept
    {
      done_->set_value(completion::stopped);
    }

    [[nodiscard]]
    auto get_env() const noexcept
    {
      return STDEXEC::prop{STDEXEC::get_stop_token, token_};
    }

    std::promise<completion> *done_;
    std::stop_token           token_;
  };

  TEST_CASE("timed_thread_scheduler - schedule_after with a std::stop_token receiver",
            "[timed_thread_scheduler][schedule_at]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    std::stop_source             source;
    std::promise<completion>     done;
    auto op = STDEXEC::connect(exec::schedule_after(scheduler, std::chrono::milliseconds(10)),
                               std_stop_token_receiver{&done, source.get_token()});
    STDEXEC::start(op);
    CHECK(done.get_future().get() == completion::value);
  }

  TEST_CASE("timed_thread_scheduler - schedule_after stops through a std::stop_token",
            "[timed_thread_scheduler][schedule_at]")
  {
    exec::timed_thread_context   context;
    exec::timed_thread_scheduler scheduler = context.get_scheduler();
    std::stop_source             source;
    std::promise<completion>     done;
    auto                         future = done.get_future();
    auto op = STDEXEC::connect(exec::schedule_after(scheduler, std::chrono::hours(1)),
                               std_stop_token_receiver{&done, source.get_token()});
    STDEXEC::start(op);
    source.request_stop();
    REQUIRE(future.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    CHECK(future.get() == completion::stopped);
  }

  STDEXEC_PRAGMA_POP()
#  endif
}  // namespace
#endif
