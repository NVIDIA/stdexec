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

namespace ex = STDEXEC;

namespace
{
  using start_env_t = ex::env<ex::prop<ex::get_start_scheduler_t, inline_scheduler>>;

  // (exec::reschedule(sndr) itself does not work today: continues_on hides the start scheduler
  // from the schedule operation, which is where this sender looks for it.)
  auto reschedule_sender() noexcept
  {
    return ex::schedule(exec::__resched::__scheduler{});
  }

  TEST_CASE("reschedule - the scheduler's sender schedules on the start scheduler",
            "[adaptors][reschedule]")
  {
    auto sndr   = reschedule_sender() | ex::then([]() noexcept { return 42; });
    auto result = ex::sync_wait(
      ex::write_env(std::move(sndr), ex::prop{ex::get_start_scheduler, inline_scheduler{}}));
    REQUIRE(result.has_value());
    CHECK(std::get<0>(*result) == 42);
  }

  TEST_CASE("reschedule - the scheduler's sender needs a start scheduler", "[adaptors][reschedule]")
  {
    using sndr_t = decltype(reschedule_sender());
    STATIC_REQUIRE(!ex::sender_in<sndr_t, ex::env<>>);
    STATIC_REQUIRE(ex::sender_in<sndr_t, start_env_t>);
  }
}  // namespace
