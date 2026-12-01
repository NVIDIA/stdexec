/*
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
#pragma once

#include "../stdexec/execution.hpp"
#include "exec/completion_signatures.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace __resched
  {
    using namespace STDEXEC;

    // Continues on the scheduler it is given the sender with
    template <class _Sender>
    struct __continue_fn
    {
      template <class _Scheduler>
      constexpr auto operator()(_Scheduler __sch)
        noexcept(__nothrow_move_constructible<_Sender> && __nothrow_move_constructible<_Scheduler>)
      {
        // (Each operation has its own copy of this function, and calls it once.)
        return STDEXEC::continues_on(static_cast<_Sender&&>(__sndr_),
                                     static_cast<_Scheduler&&>(__sch));
      }

      _Sender __sndr_;
    };

    // reschedule(sndr): when sndr completes, continue on the scheduler where the operation
    // started, which the receiver's environment says (with get_start_scheduler). That is read
    // when the operation starts, not from continues_on's schedule operation, whose environment
    // does not say where the operation started: the schedule operation starts where sndr
    // completed.
    struct reschedule_t
    {
      template <sender _Sender>
      constexpr auto operator()(_Sender&& __sndr) const
      {
        return STDEXEC::let_value(STDEXEC::read_env(get_start_scheduler),
                                  __continue_fn<__decay_t<_Sender>>{
                                    static_cast<_Sender&&>(__sndr)});
      }

      constexpr auto operator()() const noexcept
      {
        return STDEXEC::__closure(*this);
      }
    };
  }  // namespace __resched

  inline constexpr auto reschedule = __resched::reschedule_t{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
