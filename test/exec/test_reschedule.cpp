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

#include "exec/reschedule.hpp"

#include <test_common/catch2.hpp>
#include <test_common/schedulers.hpp>

#include <exec/static_thread_pool.hpp>

#include <thread>
#include <utility>

namespace ex = STDEXEC;

namespace
{
  using start_env_t = ex::env<ex::prop<ex::get_start_scheduler_t, inline_scheduler>>;

  TEST_CASE("reschedule - continues on the start scheduler", "[adaptors][reschedule]")
  {
    exec::static_thread_pool pool{1};
    auto                     main_id = std::this_thread::get_id();

    // The sender completes on the pool, and the thread that sync_wait runs on is where the
    // operation started
    auto sndr = ex::schedule(pool.get_scheduler())
              | ex::then([]() noexcept { return std::this_thread::get_id(); }) | exec::reschedule()
              | ex::then([](std::thread::id id) noexcept
                         { return std::pair{id, std::this_thread::get_id()}; });
    auto result = ex::sync_wait(std::move(sndr));
    REQUIRE(result.has_value());
    auto [ran_on, resumed_on] = std::get<0>(*result);
    CHECK(ran_on != main_id);
    CHECK(resumed_on == main_id);
  }

  TEST_CASE("reschedule - a closure, passing the values through", "[adaptors][reschedule]")
  {
    auto sndr = ex::just(21, 2) | exec::reschedule() | ex::then([](int x, int y) { return x * y; });
    auto result = ex::sync_wait(
      ex::write_env(std::move(sndr), ex::prop{ex::get_start_scheduler, inline_scheduler{}}));
    REQUIRE(result.has_value());
    CHECK(std::get<0>(*result) == 42);
  }

  TEST_CASE("reschedule - needs a start scheduler", "[adaptors][reschedule]")
  {
    auto sndr = ex::just(1) | exec::reschedule();
    STATIC_REQUIRE(!ex::sender_in<decltype(sndr), ex::env<>>);
    STATIC_REQUIRE(ex::sender_in<decltype(sndr), start_env_t>);
  }
}  // namespace
