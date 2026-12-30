/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 * Copyright (c) 2023 NVIDIA Corporation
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

#include "../../include/exec/trampoline_scheduler.hpp"

#include "../test_common/retry.hpp"

#include <memory>
#include <test_common/catch2.hpp>
#include <utility>
#include <vector>

namespace ex = STDEXEC;

namespace
{
  struct try_again
  {};

  struct fails_alot
  {
    using sender_concept = ex::sender_tag;
    using completion_signatures =
      ex::completion_signatures<ex::set_value_t(), ex::set_error_t(try_again)>;

    template <class Receiver>
    struct operation
    {
      Receiver rcvr_;
      int      counter_;

      void start() & noexcept
      {
        if (counter_ == 0)
        {
          ex::set_value(static_cast<Receiver&&>(rcvr_));
        }
        else
        {
          ex::set_error(static_cast<Receiver&&>(rcvr_), try_again{});
        }
      }
    };

    template <ex::receiver_of<completion_signatures> Receiver>
    [[nodiscard]]
    auto connect(Receiver rcvr) const -> operation<Receiver>
    {
      return {static_cast<Receiver&&>(rcvr), --*counter_};
    }

    std::shared_ptr<int> counter_ = std::make_shared<int>(1'000'000);
  };

  // #if defined(REQUIRE_TERMINATE)
  // // For some reason, when compiling with nvc++, the forked process dies with
  // // SIGSEGV but the error code returned from ::wait reports success, so this
  // // test fails.
  // TEST_CASE("running deeply recursing algo blows the stack",
  //           "[schedulers][trampoline_scheduler]")
  // {
  //   auto recurse_deeply = retry(fails_alot{});
  //   REQUIRE_TERMINATE([&] { sync_wait(std::move(recurse_deeply)); });
  // }
  // #endif

  TEST_CASE("running deeply recursing algo on trampoline_scheduler doesn't blow the stack",
            "[schedulers][trampoline_scheduler]")
  {
    exec::trampoline_scheduler sched;
    auto                       recurse_deeply = retry(ex::on(sched, fails_alot{}));
    ex::sync_wait(std::move(recurse_deeply));
  }

  // AddressSanitizer can move locals off the stack to detect their use after a
  // return, and then the stack size that the scheduler measures means nothing.
#if !defined(__SANITIZE_ADDRESS__) && !STDEXEC_HAS_FEATURE(address_sanitizer)
  // Schedules itself again until count_ reaches zero, and records how deep each
  // completion is nested in the ones before it.
  struct reschedule_state
  {
    struct receiver
    {
      using receiver_concept = ex::receiver_tag;

      void set_value() noexcept
      {
        state_->on_value();
      }

      reschedule_state* state_;
    };

    using sender_t = decltype(ex::schedule(std::declval<exec::trampoline_scheduler&>()));
    using op_t     = ex::connect_result_t<sender_t, receiver>;

    void schedule()
    {
      ops_.push_back(
        std::unique_ptr<op_t>(new op_t(ex::connect(ex::schedule(sched_), receiver{this}))));
      ex::start(*ops_.back());
    }

    void on_value() noexcept
    {
      depths_.push_back(++depth_);
      if (--count_ != 0)
      {
        schedule();
      }
      --depth_;
    }

    exec::trampoline_scheduler         sched_;
    int                                count_;
    int                                depth_ = 0;
    std::vector<int>                   depths_{};
    std::vector<std::unique_ptr<op_t>> ops_{};
  };

  TEST_CASE("trampoline_scheduler runs nested schedules inline up to the maximum depth",
            "[schedulers][trampoline_scheduler]")
  {
    auto const       sched = exec::trampoline_scheduler{3, 1'000'000};
    reschedule_state state{sched, 4};
    state.schedule();
    CHECK(state.depths_ == std::vector<int>{1, 2, 3, 1});
  }
#endif

}  // namespace
