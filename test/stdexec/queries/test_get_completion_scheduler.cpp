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
    STATIC_CHECK(
      !std::invocable<ex::get_completion_scheduler_t<ex::set_value_t>, decltype(attrs)>);
    STATIC_CHECK(!std::invocable<ex::get_completion_scheduler_t<ex::set_value_t>,
                                 decltype(attrs),
                                 ex::env<>>);
  }

  //! @test A completion scheduler that is an inline_scheduler is resolved to
  //! the start scheduler from the environment.
  TEST_CASE("get_completion_scheduler resolves inline_scheduler via the start scheduler",
            "[sched_queries][get_completion_scheduler]")
  {
    ex::run_loop loop;
    auto         sch   = loop.get_scheduler();
    auto         env   = ex::prop{ex::get_start_scheduler, sch};
    auto         attrs = ex::prop{ex::get_completion_scheduler<ex::set_value_t>,
                          ex::inline_scheduler{}};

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
    auto         sch   = loop.get_scheduler();
    auto         env   = ex::prop{ex::get_start_scheduler, sch};
    auto         attrs = ex::prop{ex::get_completion_scheduler<ex::set_error_t>,
                          ex::inline_scheduler{}};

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
