/*
 * Copyright (c) 2023 Maikel Nadolski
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
#pragma once

#include "../stdexec/__detail/__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)
import std;
import stdexec;
#else
#  include "../stdexec/__detail/__execution_fwd.hpp"

#  include "../stdexec/__detail/__concepts.hpp"
#  include "../stdexec/__detail/__env.hpp"
#  include "../stdexec/__detail/__get_completion_signatures.hpp"
#  include "../stdexec/__detail/__just.hpp"
#  include "../stdexec/__detail/__let.hpp"
#  include "../stdexec/__detail/__meta.hpp"
#  include "../stdexec/__detail/__queries.hpp"
#  include "../stdexec/__detail/__schedulers.hpp"
#  include "../stdexec/__detail/__sender_concepts.hpp"
#  include "../stdexec/__detail/__sender_facade.hpp"
#  include "../stdexec/__detail/__sender_introspection.hpp"
#  include "../stdexec/__detail/__type_traits.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <chrono>
#  endif
#endif

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution::__timed_scheduler_fallback
{
  using namespace STDEXEC;

  struct __tag
  {};

  template <class _NativeSender, class _Scheduler>
  concept __completion_scheduler_matches =
    __callable<get_completion_scheduler_t<set_value_t>, env_of_t<_NativeSender>>
    && __decays_to<
      __call_result_t<get_completion_scheduler_t<set_value_t>, env_of_t<_NativeSender>>,
      __decay_t<_Scheduler>>;

  template <class _Data, class _Child>
  struct fallback_sender : STDEXEC::__facade::__sender<__tag, _Data, _Child>
  {};

  template <class _Data, class _Child>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    fallback_sender(__tag, _Data, _Child) -> fallback_sender<_Data, _Child>;

  template <class _Scheduler, class _NativeSender>
  struct __data
  {
    _Scheduler __sched_;
  };

  template <class _Scheduler, class _NativeSender, class _Sender>
  struct __attrs : STDEXEC::__sync_attrs<_Sender>
  {
    using __base_t = STDEXEC::__sync_attrs<_Sender>;
    using __base_t::query;

    constexpr __attrs(_Scheduler __sched, _Sender const &__sndr) noexcept
      : __base_t{__sndr}
      , __sched_{static_cast<_Scheduler &&>(__sched)}
    {}

    [[nodiscard]]
    constexpr auto
    query(STDEXEC::get_completion_scheduler_t<STDEXEC::set_value_t>) const noexcept -> _Scheduler
      requires __completion_scheduler_matches<_NativeSender, _Scheduler>
    {
      return __sched_;
    }

    _Scheduler __sched_;
  };

  template <class _Scheduler, class _NativeSender, class _Child>
  STDEXEC_ATTRIBUTE(always_inline)
  constexpr auto __mk_attrs(__data<_Scheduler, _NativeSender> const &__data,
                            _Child const                            &__child) noexcept
  {
    return __attrs<_Scheduler, _NativeSender, _Child>{__data.__sched_, __child};
  }

  // The fallback for schedule_after (or schedule_at) on a scheduler that has only
  // schedule_at (or schedule_after): its child computes the deadline when it starts, and
  // calls the native function. Its completions are the child's. Its attributes are given, not
  // derived: they are the child's, and the scheduler is the value completion scheduler if the
  // native sender completes on it, which the facade cannot know, because the native sender
  // is made at run time.
  struct __algo : __facade::__defaults
  {
    template <class _Sender>
    STDEXEC_ATTRIBUTE(always_inline)
    static constexpr auto __get_attrs(_Sender const &__sndr) noexcept
    {
      return __timed_scheduler_fallback::__mk_attrs(__facade::__get_data(__sndr),
                                                    __facade::__get_child<0>(__sndr));
    }
  };
}  // namespace experimental::execution::__timed_scheduler_fallback

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<::experimental::execution::__timed_scheduler_fallback::__tag>
    : ::experimental::execution::__timed_scheduler_fallback::__algo
  {};
}  // namespace STDEXEC

namespace experimental::execution
{
  namespace __now
  {
    using namespace STDEXEC;

    template <class _Tp>
    concept time_point = __std::regular<_Tp> && __std::totally_ordered<_Tp>
                      && requires(_Tp __tp, _Tp const __ctp, _Tp::duration __dur) {
                           { __ctp + __dur } -> __std::same_as<_Tp>;
                           { __dur + __ctp } -> __std::same_as<_Tp>;
                           { __ctp - __dur } -> __std::same_as<_Tp>;
                           { __ctp - __ctp } -> __std::same_as<typename _Tp::duration>;
                           { __tp += __dur } -> __std::same_as<_Tp &>;
                           { __tp -= __dur } -> __std::same_as<_Tp &>;
                         };

    template <class _Scheduler>
    concept __has_now = requires(_Scheduler const &__sched) { __sched.now(); };

    struct now_t
    {
      template <class _Scheduler>
        requires __has_now<_Scheduler>
      STDEXEC_ATTRIBUTE(always_inline)
      auto operator()(_Scheduler const &__sched) const noexcept(noexcept(__sched.now()))
        -> __decay_t<decltype(__sched.now())>
      {
        static_assert(time_point<__decay_t<decltype(__sched.now())>>);
        return __sched.now();
      }
    };
  }  // namespace __now

  using __now::now_t;
  inline constexpr now_t now{};

  template <class _TimedScheduler>
  concept __timed_scheduler = STDEXEC::scheduler<_TimedScheduler>
                           && requires(_TimedScheduler &&__sched) {
                                now(static_cast<_TimedScheduler &&>(__sched));
                              };

  template <__timed_scheduler _TimedScheduler>
  using time_point_of_t = decltype(now(STDEXEC::__declval<_TimedScheduler>()));

  template <__timed_scheduler _TimedScheduler>
  using duration_of_t = STDEXEC::__decay_t<time_point_of_t<_TimedScheduler>>::duration;

  namespace __schedule_after
  {
    struct __schedule_after_base_t;
    struct schedule_after_t;
  }  // namespace __schedule_after

  using __schedule_after::__schedule_after_base_t;
  using __schedule_after::schedule_after_t;
  extern inline schedule_after_t const schedule_after;

  namespace __schedule_at
  {
    struct __schedule_at_base_t;
    struct schedule_at_t;
  }  // namespace __schedule_at

  using __schedule_at::__schedule_at_base_t;
  using __schedule_at::schedule_at_t;
  extern inline schedule_at_t const schedule_at;

  namespace __schedule_after
  {
    using namespace STDEXEC;

    template <class _Scheduler>
    concept __has_schedule_after_member = requires(_Scheduler                     &&__sched,
                                                   duration_of_t<_Scheduler> const &__duration) {
      __sched.schedule_after(__duration);
    };

    struct __schedule_after_base_t
    {
      template <class _Scheduler>
        requires __has_schedule_after_member<_Scheduler>
      STDEXEC_ATTRIBUTE(always_inline)
      auto operator()(_Scheduler &&__sched, duration_of_t<_Scheduler> const &__duration) const
        noexcept(noexcept(__sched.schedule_after(__duration)))
          -> decltype(__sched.schedule_after(__duration))
      {
        static_assert(sender<decltype(__sched.schedule_after(__duration))>);
        return __sched.schedule_after(__duration);
      }
    };

    struct schedule_after_t : __schedule_after_base_t
    {
#if !STDEXEC_CLANG() || STDEXEC_CLANG_VERSION >= 1600
      using __schedule_after_base_t::operator();
#else
      // clang prior to 16 is not able to find the correct overload in the
      // __schedule_after_base_t class.
      template <class _Scheduler>
        requires __callable<__schedule_after_base_t, _Scheduler, duration_of_t<_Scheduler> const &>
      auto operator()(_Scheduler &&__sched, duration_of_t<_Scheduler> const &__time_point) const
        noexcept(__nothrow_callable<__schedule_after_base_t,
                                    _Scheduler,
                                    duration_of_t<_Scheduler> const &>)
          -> __call_result_t<__schedule_after_base_t, _Scheduler, duration_of_t<_Scheduler> const &>
      {
        return __schedule_after_base_t{}(static_cast<_Scheduler &&>(__sched), __time_point);
      }
#endif

      template <class _Scheduler>
        requires(!__callable<__schedule_after_base_t, _Scheduler, const duration_of_t<_Scheduler> &>)
             && __callable<__schedule_at_base_t, _Scheduler, const time_point_of_t<_Scheduler> &>
      STDEXEC_ATTRIBUTE(always_inline)
      auto
      operator()(_Scheduler &&__sched, const duration_of_t<_Scheduler> &__duration) const noexcept
      {
        using __sched_t = __decay_t<_Scheduler>;
        // The let_value sender below invokes the native CPO with the captured
        // scheduler as a `const __sched_t&`. Probe the native sender type the
        // same way, so instead-of-inventory such as the completion-scheduler
        // claim is computed from the overload the deferred call resolves to.
        using __native_sender_t =
          __call_result_t<__schedule_at_base_t, __sched_t const &, time_point_of_t<_Scheduler>>;

        return __timed_scheduler_fallback::fallback_sender{
          __timed_scheduler_fallback::__tag(),
          __timed_scheduler_fallback::__data<__sched_t, __native_sender_t>{__sched},
          let_value(
            just(),
            [__sched, __duration]() noexcept(
              __nothrow_callable<schedule_at_t, __sched_t const &, time_point_of_t<_Scheduler>>
                &&__nothrow_callable<now_t, __sched_t const &>)
            { return schedule_at(__sched, now(__sched) + __duration); })};
      }
    };
  }  // namespace __schedule_after

  inline constexpr schedule_after_t schedule_after{};

  namespace __schedule_at
  {
    using namespace STDEXEC;

    template <class _Scheduler>
    concept __has_schedule_at_member = requires(_Scheduler                       &&__sched,
                                                time_point_of_t<_Scheduler> const &__time_point) {
      __sched.schedule_at(__time_point);
    };

    struct __schedule_at_base_t
    {
      template <class _Scheduler>
        requires __has_schedule_at_member<_Scheduler>
      STDEXEC_ATTRIBUTE(always_inline)
      auto operator()(_Scheduler &&__sched, time_point_of_t<_Scheduler> const &__time_point) const
        noexcept(noexcept(__sched.schedule_at(__time_point)))
          -> decltype(__sched.schedule_at(__time_point))
      {
        static_assert(sender<decltype(__sched.schedule_at(__time_point))>);
        return __sched.schedule_at(__time_point);
      }
    };

    struct schedule_at_t : __schedule_at_base_t
    {
#if !STDEXEC_CLANG() || STDEXEC_CLANG_VERSION >= 1600
      using __schedule_at_base_t::operator();
#else
      // clang prior to 16 is not able to find the correct overload in the
      // __schedule_at_base_t class.
      template <class _Scheduler>
        requires __callable<__schedule_at_base_t, _Scheduler, time_point_of_t<_Scheduler> const &>
      auto operator()(_Scheduler &&__sched, time_point_of_t<_Scheduler> const &__time_point) const
        noexcept(
          __nothrow_callable<__schedule_at_base_t, _Scheduler, time_point_of_t<_Scheduler> const &>)
          -> __call_result_t<__schedule_at_base_t, _Scheduler, time_point_of_t<_Scheduler> const &>
      {
        return __schedule_at_base_t{}(static_cast<_Scheduler &&>(__sched), __time_point);
      }
#endif

      template <class _Scheduler>
        requires(!__callable<__schedule_at_base_t, _Scheduler, const time_point_of_t<_Scheduler> &>)
             && __callable<__schedule_after_base_t, _Scheduler, const duration_of_t<_Scheduler> &>
      auto operator()(_Scheduler &&__sched, const time_point_of_t<_Scheduler> &__time_point) const
        noexcept(noexcept(schedule_after(__sched, __time_point - now(__sched))))
      {
        using __sched_t = __decay_t<_Scheduler>;
        // Same as above: probe through the const-qualified lvalue the
        // deferred lambda captures, not the call site's value category.
        using __native_sender_t =
          __call_result_t<__schedule_after_base_t, __sched_t const &, duration_of_t<_Scheduler>>;

        return __timed_scheduler_fallback::fallback_sender{
          __timed_scheduler_fallback::__tag(),
          __timed_scheduler_fallback::__data<__sched_t, __native_sender_t>{__sched},
          let_value(just(),
                    [__sched, __time_point]() noexcept(
                      noexcept(schedule_after(__sched, __time_point - now(__sched))))
                    { return schedule_after(__sched, __time_point - now(__sched)); })};
      }
    };
  }  // namespace __schedule_at

  inline constexpr schedule_at_t schedule_at{};

  template <class _Scheduler>
  concept __has_schedule_after = requires(_Scheduler                     &&__sched,
                                          duration_of_t<_Scheduler> const &__duration) {
    { schedule_after(static_cast<_Scheduler &&>(__sched), __duration) } -> STDEXEC::sender;
  };

  template <class _Scheduler>
  concept __has_schedule_at = requires(_Scheduler                       &&__sched,
                                       time_point_of_t<_Scheduler> const &__time_point) {
    { schedule_at(static_cast<_Scheduler &&>(__sched), __time_point) } -> STDEXEC::sender;
  };

  template <class _Scheduler, class _Clock = std::chrono::system_clock>
  concept timed_scheduler = __timed_scheduler<_Scheduler> && __has_schedule_after<_Scheduler>
                         && __has_schedule_at<_Scheduler>;

  template <timed_scheduler _Scheduler>
  using schedule_after_result_t =
    STDEXEC::__call_result_t<schedule_after_t, _Scheduler, duration_of_t<_Scheduler> const &>;

  template <timed_scheduler _Scheduler>
  using schedule_at_result_t =
    STDEXEC::__call_result_t<schedule_at_t, _Scheduler, time_point_of_t<_Scheduler> const &>;
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
