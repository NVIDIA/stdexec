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
  struct _CANNOT_RESCHEDULE_
  {};
  using STDEXEC::_THE_CURRENT_EXECUTION_ENVIRONMENT_DOES_NOT_HAVE_A_START_SCHEDULER_;

  namespace __resched
  {
    using namespace STDEXEC;

    struct reschedule_t;

    template <class _Env>
    using __schedule_sender_t = schedule_result_t<__call_result_t<get_start_scheduler_t, _Env>>;

    struct __algo;

    // The key of the schedule operation that the algorithm's state holds
    struct __sched_op
    {};

    // The tag of the sender that the scheduler returns: it completes where the operation
    // starts (where the receiver's environment says that is), by scheduling on that.
    struct __schedule_t
    {};

    struct __scheduler
    {
      using scheduler_concept = scheduler_tag;

      struct __attrs
      {
        [[nodiscard]]
        constexpr auto query(get_completion_scheduler_t<set_value_t>) const noexcept -> __scheduler
        {
          return __scheduler{};
        }
      };

      [[nodiscard]]
      auto schedule() const noexcept -> __facade::__sender<__schedule_t, __>;

      constexpr auto operator==(__scheduler const &) const noexcept -> bool = default;
    };

    // The operation state: it holds the operation of scheduling on the start scheduler
    template <class _Sender, class _Receiver>
    struct __state
    {
      using __sched_sndr_t = __schedule_sender_t<env_of_t<_Receiver>>;
      using __sched_rcvr_t =
        __facade::__receiver_t<__algo, __sched_op, __state, _Sender, _Receiver>;

      constexpr explicit __state(_Receiver&& __rcvr)
        noexcept(__nothrow_callable<get_start_scheduler_t, env_of_t<_Receiver>>
                 && __nothrow_callable<schedule_t,
                                       __call_result_t<get_start_scheduler_t, env_of_t<_Receiver>>>
                 && __nothrow_connectable<__sched_sndr_t, __sched_rcvr_t>)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __op_(STDEXEC::connect(STDEXEC::schedule(get_start_scheduler(STDEXEC::get_env(__rcvr_))),
                                 __sched_rcvr_t{this}))
      {}

      STDEXEC_IMMOVABLE(__state);

      _Receiver                                        __rcvr_;
      connect_result_t<__sched_sndr_t, __sched_rcvr_t> __op_;
    };

    struct __algo : __facade::__defaults
    {
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      template <class _Sender, class... _Env>
      static consteval auto __get_completion_signatures()
      {
        if constexpr (sizeof...(_Env) == 0)
        {
          return STDEXEC::__throw_dependent_sender_error_r<completion_signatures<>, _Sender>();
        }
        else if constexpr (!(__callable<get_start_scheduler_t, _Env> && ...))
        {
          return exec::throw_compile_time_error<
            _WHAT_(_CANNOT_RESCHEDULE_),
            _WHY_(_THE_CURRENT_EXECUTION_ENVIRONMENT_DOES_NOT_HAVE_A_START_SCHEDULER_),
            _WHERE_(_IN_ALGORITHM_, reschedule_t),
            _WITH_ENVIRONMENT_(_Env)...>();
        }
        else
        {
          return STDEXEC::get_completion_signatures<__schedule_sender_t<_Env>..., _Env...>();
        }
      }

      template <class _Sender>
      static constexpr auto __get_attrs(_Sender const &) noexcept -> __scheduler::__attrs
      {
        return {};
      }

      template <class _Sender, class _Receiver>
      static constexpr auto __get_state(_Sender&&, _Receiver __rcvr)
        noexcept(__nothrow_constructible_from<__state<_Sender, _Receiver>, _Receiver>)
          -> __state<_Sender, _Receiver>
      {
        return __state<_Sender, _Receiver>(static_cast<_Receiver&&>(__rcvr));
      }

      template <class _State, class _Children>
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        return __facade::__start_nested<__sched_op>(__state.__op_);
      }
    };

  }  // namespace __resched
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::__resched::__schedule_t> : exec::__resched::__algo
  {};
}  // namespace STDEXEC

namespace experimental::execution
{
  namespace __resched
  {
    inline auto
    __scheduler::schedule() const noexcept -> STDEXEC::__facade::__sender<__schedule_t, STDEXEC::__>
    {
      return STDEXEC::__facade::__sender{__schedule_t(), STDEXEC::__()};
    }

    struct reschedule_t
    {
      template <sender _Sender>
      constexpr auto operator()(_Sender&& __sndr) const
      {
        return STDEXEC::continues_on(static_cast<_Sender&&>(__sndr), __resched::__scheduler{});
      }

      constexpr auto operator()() const
      {
        return STDEXEC::continues_on(__resched::__scheduler{});
      }
    };
  }  // namespace __resched

  inline constexpr auto reschedule = __resched::reschedule_t{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
