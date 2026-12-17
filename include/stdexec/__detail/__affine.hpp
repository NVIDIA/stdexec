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
#pragma once

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__completion_behavior.hpp"
#  include "__finally.hpp"
#  include "__schedulers.hpp"
#  include "__sender_adaptor_closure.hpp"
#  include "__sender_facade.hpp"
#  include "__senders.hpp"
#  include "__unstoppable.hpp"

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  struct _CANNOT_MAKE_SENDER_AFFINE_TO_THE_STARTING_SCHEDULER_;
  struct _THE_SCHEDULER_IN_THE_CURRENT_EXECUTION_ENVIRONMENT_IS_NOT_INFALLIBLE_;

  namespace __affine
  {
    template <class _Sender>
    concept __has_affine_member = requires(_Sender &&__sndr) {
      { static_cast<_Sender &&>(__sndr).affine() } -> sender;
    };

    // For a given completion tag, a sender is "already affine" if either it
    // doesn't send that tag, or if its completion behavior for that tag is
    // already "inline" or "__asynchronous_affine".
    template <class _Tag, class _Sender, class _Env>
    concept __already_affine = __never_sends<_Tag, _Sender, _Env>
                            || __completion_behavior::__is_affine(
                                 __get_completion_behavior<_Tag, _Sender, _Env>());

    // For the purpose of the affine algorithm, a sender that is "already
    // affine" for all three of the standard completion tags does not need to be
    // adapted to become affine.
    template <class _Sender, class _Env>
    concept __is_affine = __already_affine<set_value_t, _Sender, _Env>
                       && __already_affine<set_error_t, _Sender, _Env>
                       && __already_affine<set_stopped_t, _Sender, _Env>;
  }  // namespace __affine

  template <class _Sender>
  struct __affine_sender : __facade::__sender<affine_t, __, _Sender>
  {};

  template <class _Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    __affine_sender(affine_t, __, _Sender) -> __affine_sender<_Sender>;

  // affine takes only one argument, so it is a sender adaptor closure object
  // ([exec.adapt.obj]/4) and `sndr | affine` works.
  struct affine_t : sender_adaptor_closure<affine_t>
  {
    template <sender _Sender>
    constexpr auto operator()(_Sender &&__sndr) const noexcept(__nothrow_decay_copyable<_Sender>)
      -> __well_formed_sender auto
    {
      return __affine_sender{affine_t(), __(), static_cast<_Sender &&>(__sndr)};
    }

    // Keeps the older spelling `sndr | affine()` working.
    constexpr auto operator()() const noexcept -> affine_t
    {
      return *this;
    }

    template <class _Sender, class _Env>
    static constexpr auto transform_sender(set_value_t, _Sender &&__sndr, _Env const &__env)
    {
      static_assert(__sender_for<_Sender, affine_t>);
      auto &[__tag, __ign, __child] = __sndr;
      using __child_t               = decltype(__child);
      using __cv_child_t            = __copy_cvref_t<_Sender, __child_t>;
      using __sched_t =
        __call_result_or_t<get_start_scheduler_t, __not_a_scheduler<>, _Env const &>;

      if constexpr (!sender_in<__cv_child_t, _Env>)
      {  // NOLINT(bugprone-branch-clone)
        // The child sender is not compatible with the environment, so we can't
        // adapt it. Instead, just return the child as-is, which will result in
        // an appropriate compile-time error when the child sender is used.
        return STDEXEC::__forward_like<_Sender>(__child);
      }
      else if constexpr (__affine::__is_affine<__cv_child_t, _Env>)
      {
        // Check the child's completion behavior. If it is "inline" or
        // "async_affine", then we can just return the child sender. Otherwise,
        // we need to wrap it.
        return STDEXEC::__forward_like<_Sender>(__child);
      }
      else if constexpr (__affine::__has_affine_member<__cv_child_t>)
      {
        // If the child has member function `affine`, We use it.
        return STDEXEC::__forward_like<_Sender>(__child).affine();
      }
      else if constexpr (__same_as<__sched_t, __not_a_scheduler<>>)
      {
        // The environment doesn't have a scheduler, so we can't adapt the
        // sender to be affine. Instead, return a type describing the problem.
        return __not_a_sender<  //
          _WHAT_(_CANNOT_MAKE_SENDER_AFFINE_TO_THE_STARTING_SCHEDULER_),
          _WHY_(_THE_CURRENT_EXECUTION_ENVIRONMENT_DOES_NOT_HAVE_A_START_SCHEDULER_),
          _WHERE_(_IN_ALGORITHM_, affine_t),
          _WITH_SENDER_(__cv_child_t),
          _WITH_ENVIRONMENT_(_Env)>{};
      }
      else if constexpr (!__infallible_scheduler<__sched_t, __unstoppable_env_t<_Env>>)
      {
        // The scheduler in the environment isn't infallible, so we can't adapt
        // the sender to be affine. Instead, return a type describing the
        // problem.
        return __not_a_sender<
          _WHAT_(_CANNOT_MAKE_SENDER_AFFINE_TO_THE_STARTING_SCHEDULER_),
          _WHY_(_THE_SCHEDULER_IN_THE_CURRENT_EXECUTION_ENVIRONMENT_IS_NOT_INFALLIBLE_),
          _WHERE_(_IN_ALGORITHM_, affine_t),
          _WITH_SENDER_(__cv_child_t),
          _WITH_SCHEDULER_(__sched_t)>{};
      }
      else
      {
        // The child sender is compatible with the environment, but isn't
        // already affine, and the environment has an infallible scheduler, so
        // we can adapt the sender to run on that scheduler, which will make it
        // affine.
        return STDEXEC::__finally_(STDEXEC::__forward_like<_Sender>(__child),
                                   unstoppable(schedule(get_start_scheduler(__env))));
      }
    }
  };

  STDEXEC_GLOBAL_CONSTANT affine_t affine{};

  namespace __affine
  {
    template <class _Sender>
    struct __attrs
    {
      template <class _Tag, class... _Env>
        requires __callable<__get_completion_behavior_t<_Tag>, env_of_t<_Sender>, _Env const &...>
      constexpr auto query(__get_completion_behavior_t<_Tag>, _Env const &...) const noexcept
      {
        constexpr auto __behavior = __get_completion_behavior<_Tag, _Sender, _Env...>();

        // When the child sender completes inline, we can return "inline" here
        // instead of "__asynchronous_affine".
        if constexpr (__behavior == __completion_behavior::__inline_completion)
        {
          return __completion_behavior::__inline_completion;
        }
        else
        {
          return __completion_behavior::__asynchronous_affine;
        }
      }

      template <__forwarding_query _Query, class... _Args>
        requires(!__completion_query<_Query>)
             && __queryable_with<env_of_t<_Sender>, _Query, _Args...>
      STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
      constexpr auto query(_Query, _Args &&...__args) const
        noexcept(__nothrow_queryable_with<env_of_t<_Sender>, _Query, _Args...>) -> decltype(auto)
      {
        return STDEXEC::get_env(__sndr_).query(_Query(), static_cast<_Args &&>(__args)...);
      }

      _Sender const &__sndr_;
    };

    template <class _Sender>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __attrs(_Sender const &) -> __attrs<_Sender>;

    // affine(sndr) is lowered by transform_sender, to sndr or to a sender that completes on
    // the start scheduler (see affine_t::transform_sender), so its completions are the
    // child's. Its attributes are given, not derived: its completions happen where the
    // operation started, unless they happen inline, which the attributes of the sender it is
    // lowered to cannot say. (A schedule operation on the start scheduler does not say that
    // it completes where it starts.)
    struct __algo : __facade::__defaults
    {
      template <class _Sender>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __get_attrs(_Sender const &__sndr) noexcept
      {
        return __attrs{__facade::__get_child<0>(__sndr)};
      }
    };
  }  // namespace __affine

  template <>
  struct __facade::__algorithm<affine_t> : __affine::__algo
  {};
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
