/*
 * Copyright (c) 2026 NVIDIA Corporation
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

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <concepts>
#endif

namespace ex = STDEXEC;

namespace
{
  using rl_sched_t = ex::run_loop::scheduler;

  //! A scheduler whose schedule-sender can complete with an error, and whose
  //! attributes name a completion scheduler for the value channel only.
  struct fallible_scheduler
  {
    using scheduler_concept = ex::scheduler_tag;

    auto operator==(fallible_scheduler const &) const noexcept -> bool = default;

    struct attrs
    {
      [[nodiscard]]
      auto
      query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> fallible_scheduler
      {
        return {};
      }
    };

    template <class Receiver>
    struct opstate
    {
      void start() & noexcept
      {
        ex::set_value(static_cast<Receiver &&>(rcvr_));
      }

      Receiver rcvr_;
    };

    struct sender
    {
      using sender_concept = ex::sender_tag;
      using completion_signatures =
        ex::completion_signatures<ex::set_value_t(), ex::set_error_t(int)>;

      template <class Receiver>
      [[nodiscard]]
      auto connect(Receiver rcvr) const -> opstate<Receiver>
      {
        return {static_cast<Receiver &&>(rcvr)};
      }

      [[nodiscard]]
      auto get_env() const noexcept -> attrs
      {
        return {};
      }
    };

    [[nodiscard]]
    auto schedule() const noexcept -> sender
    {
      return {};
    }

    [[nodiscard]]
    auto query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> fallible_scheduler
    {
      return {};
    }
  };

  //! @test get_completion_scheduler is a forwarding query.
  TEST_CASE("get_completion_scheduler is a forwarding query",
            "[sched_queries][get_completion_scheduler]")
  {
    STATIC_CHECK(ex::forwarding_query(ex::get_completion_scheduler<ex::set_value_t>));
    STATIC_CHECK(ex::forwarding_query(ex::get_completion_scheduler<ex::set_error_t>));
    STATIC_CHECK(ex::forwarding_query(ex::get_completion_scheduler<ex::set_stopped_t>));
  }

  //! @test The attributes of a scheduler's sender report that scheduler as the
  //! completion scheduler of every channel the sender can complete on.
  TEST_CASE("get_completion_scheduler of schedule(sched)",
            "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop;
    auto         sch   = loop.get_scheduler();
    auto         sndr  = ex::schedule(sch);
    auto         attrs = ex::get_env(sndr);

    auto vsch = ex::get_completion_scheduler<ex::set_value_t>(attrs);
    STATIC_CHECK(std::same_as<decltype(vsch), rl_sched_t>);
    CHECK(vsch == sch);

    auto ssch = ex::get_completion_scheduler<ex::set_stopped_t>(attrs);
    STATIC_CHECK(std::same_as<decltype(ssch), rl_sched_t>);
    CHECK(ssch == sch);
  }

  //! @test Asking a scheduler itself for its completion scheduler (with a
  //! non-empty environment) yields the scheduler.
  TEST_CASE("get_completion_scheduler of a scheduler", "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop;
    auto         sch = loop.get_scheduler();
    auto         env = ex::prop{ex::get_start_scheduler, sch};

    auto sch2 = ex::get_completion_scheduler<ex::set_value_t>(sch, env);
    STATIC_CHECK(std::same_as<decltype(sch2), rl_sched_t>);
    CHECK(sch2 == sch);
  }

  //! @test A scheduler is its own completion scheduler for the value channel
  //! only. Its schedule-sender need not have error or stopped completions,
  //! and if it has them they need not happen on the scheduler, so a scheduler
  //! that does not answer for those channels has no completion scheduler for
  //! them, as its schedule-sender has none.
  TEST_CASE("a scheduler has no default error or stopped completion scheduler",
            "[sched_queries][get_completion_scheduler]")
  {
    using sched_t = fallible_scheduler;
    using attrs_t = ex::env_of_t<ex::schedule_result_t<sched_t>>;
    using env_t   = ex::env<>;

    STATIC_CHECK(std::invocable<ex::get_completion_scheduler_t<ex::set_value_t>, sched_t, env_t>);
    STATIC_CHECK(!std::invocable<ex::get_completion_scheduler_t<ex::set_error_t>, sched_t, env_t>);
    STATIC_CHECK(
      !std::invocable<ex::get_completion_scheduler_t<ex::set_stopped_t>, sched_t, env_t>);

    // The scheduler and its schedule-sender agree.
    STATIC_CHECK(std::invocable<ex::get_completion_scheduler_t<ex::set_value_t>, attrs_t, env_t>);
    STATIC_CHECK(!std::invocable<ex::get_completion_scheduler_t<ex::set_error_t>, attrs_t, env_t>);
    STATIC_CHECK(
      !std::invocable<ex::get_completion_scheduler_t<ex::set_stopped_t>, attrs_t, env_t>);
  }

  //! @test continues_on does not claim that an error of its schedule operation
  //! is delivered on the scheduler when the schedule-sender does not say so.
  TEST_CASE("continues_on does not invent an error completion scheduler",
            "[sched_queries][get_completion_scheduler]")
  {
    auto sndr     = ex::continues_on(ex::just(), fallible_scheduler());
    using attrs_t = ex::env_of_t<decltype(sndr)>;
    using env_t   = ex::env<>;

    STATIC_CHECK(std::same_as<ex::completion_signatures_of_t<decltype(sndr), env_t>,
                              ex::completion_signatures<ex::set_value_t(), ex::set_error_t(int)>>);
    STATIC_CHECK(std::invocable<ex::get_completion_scheduler_t<ex::set_value_t>, attrs_t, env_t>);
    STATIC_CHECK(!std::invocable<ex::get_completion_scheduler_t<ex::set_error_t>, attrs_t, env_t>);
  }

  //! @test A sender that completes where it starts reports the start scheduler
  //! from the environment as its completion scheduler.
  TEST_CASE("get_completion_scheduler of an inline sender uses the start scheduler",
            "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop;
    auto         sch   = loop.get_scheduler();
    auto         env   = ex::prop{ex::get_start_scheduler, sch};
    auto         sndr  = ex::just(42);
    auto         attrs = ex::get_env(sndr);

    auto sch2 = ex::get_completion_scheduler<ex::set_value_t>(attrs, env);
    STATIC_CHECK(std::same_as<decltype(sch2), rl_sched_t>);
    CHECK(sch2 == sch);
  }

  //! @test Without a start scheduler in the environment, an inline sender has no
  //! completion scheduler.
  TEST_CASE("get_completion_scheduler is not callable when it cannot be determined",
            "[sched_queries][get_completion_scheduler]")
  {
    auto sndr  = ex::just(42);
    auto attrs = ex::get_env(sndr);
    STATIC_CHECK(!std::invocable<ex::get_completion_scheduler_t<ex::set_value_t>, decltype(attrs)>);
    STATIC_CHECK(
      !std::invocable<ex::get_completion_scheduler_t<ex::set_value_t>, decltype(attrs), ex::env<>>);
  }

  //! @test A completion scheduler that is an inline_scheduler is resolved to
  //! the start scheduler from the environment.
  TEST_CASE("get_completion_scheduler resolves inline_scheduler via the start scheduler",
            "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop;
    auto         sch = loop.get_scheduler();
    auto         env = ex::prop{ex::get_start_scheduler, sch};
    auto attrs = ex::prop{ex::get_completion_scheduler<ex::set_value_t>, ex::inline_scheduler{}};

    auto sch2 = ex::get_completion_scheduler<ex::set_value_t>(attrs, env);
    STATIC_CHECK(std::same_as<decltype(sch2), rl_sched_t>);
    CHECK(sch2 == sch);
  }

  //! @test The completion scheduler of the error channel can differ from that of
  //! the value channel, and an inline_scheduler in the error channel is still
  //! resolved through the environment.
  TEST_CASE("get_completion_scheduler resolves inline_scheduler for the error channel",
            "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop;
    auto         sch = loop.get_scheduler();
    auto         env = ex::prop{ex::get_start_scheduler, sch};
    auto attrs = ex::prop{ex::get_completion_scheduler<ex::set_error_t>, ex::inline_scheduler{}};

    auto sch2 = ex::get_completion_scheduler<ex::set_error_t>(attrs, env);
    STATIC_CHECK(std::same_as<decltype(sch2), rl_sched_t>);
    CHECK(sch2 == sch);
  }

  //! @test Adaptors that complete on their predecessor's completion scheduler
  //! forward the query.
  TEST_CASE("get_completion_scheduler is forwarded through then",
            "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop, other_loop;
    auto         sch   = loop.get_scheduler();
    auto         sndr  = ex::schedule(sch) | ex::then([] { return 42; });
    auto         attrs = ex::get_env(sndr);
    auto         env   = ex::prop{ex::get_start_scheduler, other_loop.get_scheduler()};

    auto sch2 = ex::get_completion_scheduler<ex::set_value_t>(attrs, env);
    STATIC_CHECK(std::same_as<decltype(sch2), rl_sched_t>);
    CHECK(sch2 == sch);
  }

  //! @test A concrete scheduler (not inline_scheduler) in the attributes wins
  //! over the start scheduler in the environment.
  TEST_CASE("get_completion_scheduler prefers the sender's scheduler over the environment's",
            "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop1, loop2;
    auto         sch1  = loop1.get_scheduler();
    auto         sch2  = loop2.get_scheduler();
    auto         env   = ex::prop{ex::get_start_scheduler, sch2};
    auto         sndr  = ex::schedule(sch1);
    auto         attrs = ex::get_env(sndr);

    auto sch = ex::get_completion_scheduler<ex::set_value_t>(attrs, env);
    CHECK(sch == sch1);
    CHECK(sch != sch2);
  }

  //! @test Regression test: an inline_scheduler completion scheduler is
  //! resolved to the parallel_scheduler start scheduler.
  TEST_CASE("get_completion_scheduler returns the correct scheduler",
            "[sched_queries][get_completion_scheduler]")
  {
    auto attrs = ex::prop{ex::get_completion_scheduler<ex::set_error_t>, ex::inline_scheduler{}};
    auto env   = ex::prop{ex::get_start_scheduler, ex::get_parallel_scheduler()};

    auto sch = ex::get_completion_scheduler<ex::set_error_t>(attrs, env);
    STATIC_REQUIRE(std::same_as<decltype(sch), ex::parallel_scheduler>);
  }
}  // namespace
