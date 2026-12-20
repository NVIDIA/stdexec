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

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "__concepts.hpp"
#  include "__domain.hpp"
#  include "__facade_ctx.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_join.hpp"
#  include "__receivers.hpp"
#  include "__typeinfo.hpp"

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    ////////////////////////////////////////////////////////////////////////////////////////
    // Attribute derivation: resolve each provenance to what the attributes
    // report about the completions that happen there: a behavior, a domain, and
    // a scheduler expression. (Then join them over the events of a channel: see
    // __facade_attrs.hpp.)
    //
    // Each is computed by a function of its own, so that asking for one (a
    // behavior, say) does not compute the others. _Ctx is the context of the
    // walk (see __ctx).

    ////////////////////////////////////////////////////////////////////////////////////////
    // Completions that happen synchronously within start()
    template <class _Ctx>
    consteval auto __behavior_at(__from_start) noexcept -> __behavior_t
    {
      return __behavior_t::__inline_completion;
    }

    // Do they happen where the operation started?
    template <class _Ctx>
    consteval auto __at_start(__from_start) noexcept -> bool
    {
      return true;
    }

    template <class _Ctx>
    consteval auto __scheduler_at(__from_start) noexcept
    {
      if constexpr (_Ctx::__has_start_scheduler())
        return __mtype<__start_scheduler>();
      else
        return __mtype<void>();
    }

    template <class _Ctx>
    consteval auto __domain_at(__from_start) noexcept
    {
      return _Ctx::__start_domain();
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // Completions that happen within the _Tag completion of the child or nested
    // operation keyed by _Key, which was started from _Src
    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __behavior_at(__via<_Key, _Tag, _Src>) noexcept -> __behavior_t
    {
      return __facade::__seq(__facade::__behavior_at<_Ctx>(_Src()),
                             _Ctx::__behavior(_Key(), _Tag()));
    }

    // Does the nested operation complete where the operation started?
    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __at_start(__via<_Key, _Tag, _Src>) noexcept -> bool
    {
      if constexpr (__facade::__is_affine(_Ctx::__behavior(_Key(), _Tag())))
        return __facade::__at_start<_Ctx>(_Src());
      else
        return false;
    }

    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __scheduler_at(__via<_Key, _Tag, _Src>) noexcept;

    // If the nested operation completes where it started, it completes on the
    // scheduler on which it was started (at _Src), when that is known. Then its
    // scheduler and domain are those of _Src. (So completions that started in
    // the same place agree, even when they come from different operations.)
    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __at_src(__via<_Key, _Tag, _Src>) noexcept -> bool
    {
      if constexpr (__facade::__is_affine(_Ctx::__behavior(_Key(), _Tag())))
        return __facade::__known(__facade::__scheduler_at<_Ctx>(_Src()));
      else
        return false;
    }

    // Otherwise, it completes where its own scheduler says, if it has one; or,
    // if it completes where it started, where it was started. But an operation
    // that completes where it starts, in an environment that does not say
    // where, can name a scheduler only relative to wherever it started:
    // inline_scheduler names itself, which the one who asks takes to mean its
    // own start scheduler. That is true only of an operation that was started
    // where the operation started. If it was started somewhere else, nothing
    // says where it completes.
    //
    // (A nested sender created at run time cannot be asked for its scheduler.)
    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __believes_own_scheduler(__via<_Key, _Tag, _Src>) noexcept -> bool
    {
      if constexpr (!_Ctx::__names_scheduler(_Key(), _Tag()))
        return false;  // NOLINT(bugprone-branch-clone)
      else if constexpr (_Ctx::template __nested<_Key>::__type_only)
        return false;
      else if constexpr (!__facade::__is_affine(_Ctx::__behavior(_Key(), _Tag())))
        return true;  // NOLINT(bugprone-branch-clone)
      else if constexpr (_Ctx::__env_says_where(_Key()))
        return true;
      else
        return __facade::__at_start<_Ctx>(_Src());
    }

    // The expression that names the scheduler of the nested operation's _Tag
    // completions: the completion scheduler of the first of its kinds of
    // completion whose completions get their scheduler from the same place as
    // its _Tag completions do. So completions of different kinds that the
    // nested operation completes on the same scheduler are seen to complete on
    // the same scheduler. (The value and error completions of
    // then(schedule(sch), fn) do, for example.)
    template <class _Ctx, class _Key, class _Tag>
    consteval auto __own_scheduler(_Key, _Tag) noexcept
    {
      if constexpr (__same_as<_Tag, set_value_t>)
        return __mtype<__completion_scheduler_of<_Key, _Tag>>();  // NOLINT(bugprone-branch-clone)
      else if constexpr (!__facade::__known(_Ctx::__sched_place(_Key(), _Tag())))
        return __mtype<__completion_scheduler_of<_Key, _Tag>>();
      else if constexpr (__facade::__same(_Ctx::__sched_place(_Key(), _Tag()),
                                          _Ctx::__sched_place(_Key(), set_value_t())))
        return __mtype<__completion_scheduler_of<_Key, set_value_t>>();
      else if constexpr (__same_as<_Tag, set_stopped_t>
                         && __facade::__same(_Ctx::__sched_place(_Key(), _Tag()),
                                             _Ctx::__sched_place(_Key(), set_error_t())))
        return __mtype<__completion_scheduler_of<_Key, set_error_t>>();
      else
        return __mtype<__completion_scheduler_of<_Key, _Tag>>();
    }

    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __scheduler_at(__via<_Key, _Tag, _Src>) noexcept
    {
      if constexpr (__facade::__at_src<_Ctx>(__via<_Key, _Tag, _Src>()))
        return __facade::__scheduler_at<_Ctx>(_Src());
      else if constexpr (__facade::__believes_own_scheduler<_Ctx>(__via<_Key, _Tag, _Src>()))
        return __facade::__own_scheduler<_Ctx>(_Key(), _Tag());
      else
        return __mtype<void>();
    }

    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __domain_at(__via<_Key, _Tag, _Src>) noexcept
    {
      if constexpr (__facade::__at_src<_Ctx>(__via<_Key, _Tag, _Src>()))
        return __facade::__domain_at<_Ctx>(_Src());
      else if constexpr (__facade::__believes_own_scheduler<_Ctx>(__via<_Key, _Tag, _Src>())
                         && _Ctx::__answers(_Key(), get_completion_domain_t<_Tag>()))
        return _Ctx::__answer(_Key(), get_completion_domain_t<_Tag>());
      else if constexpr (__facade::__is_affine(_Ctx::__behavior(_Key(), _Tag())))
        return __facade::__domain_at<_Ctx>(_Src());
      else if constexpr ((_Ctx::__names_domain(_Key(), _Tag())
                          || _Ctx::__names_scheduler(_Key(), _Tag()))
                         && _Ctx::__answers(_Key(), get_completion_domain_t<_Tag>()))
        return _Ctx::__answer(_Key(), get_completion_domain_t<_Tag>());
      // Otherwise, nothing says where the nested operation completes this way.
      // It completes as the domain that implements it completes it, which can
      // be in ways that its sender's attributes do not mention. (A CUDA stream
      // operation adds error completions, for example, which happen on the
      // stream.) So it completes in that domain: the nested operation's
      // dispatch domain, in which its customizations are found.
      else if constexpr (_Ctx::__has_env() && _Ctx::__answers(_Key(), get_completion_domain_t<>()))
        return _Ctx::__answer(_Key(), get_completion_domain_t<>());
      else if constexpr (_Ctx::__has_env())
        return __mtype<default_domain>();
      else
        return __mtype<void>();
    }

    // Do the operations that are started from two provenances start in the same
    // place, as the attributes see it in the walk's environment?
    template <class _Ctx, class _Src, class _Src2>
    consteval auto __same_place(_Src, _Src2) noexcept -> bool
    {
      if constexpr (__facade::__behavior_at<_Ctx>(_Src()) != __facade::__behavior_at<_Ctx>(_Src2()))
        return false;  // NOLINT(bugprone-branch-clone)
      else if constexpr (!__facade::__same(__facade::__domain_at<_Ctx>(_Src()),
                                           __facade::__domain_at<_Ctx>(_Src2())))
        return false;
      else
        return __facade::__same(__facade::__scheduler_at<_Ctx>(_Src()),
                                __facade::__scheduler_at<_Ctx>(_Src2()));
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // The domain in which customizations of an algorithm are found, when the
    // algorithm names the provenance whose completion domain it is (see
    // __defaults::__dispatch_source): that domain, or none
    template <class _Ctx>
    consteval auto __dispatch_domain(__mtype<void>) noexcept -> __mtype<void>
    {
      return {};
    }

    template <class _Ctx, class _Src>
    consteval auto __dispatch_domain(__mtype<_Src>) noexcept
    {
      return __facade::__domain_at<_Ctx>(_Src());
    }

    // The domain of a nested operation's completion, if it can complete that
    // way, or if its attributes say where it would (as the standard's
    // SCHED-ATTRS do for continues_on, of a child that never completes with a
    // value)
    template <class _Ctx, class _Key, class _Tag, class _Src>
    consteval auto __dispatch_domain(__mtype<__via<_Key, _Tag, _Src>>) noexcept
    {
      if constexpr (_Ctx::__sends(_Key(), _Tag()))
        return __facade::__domain_at<_Ctx>(__via<_Key, _Tag, _Src>());
      else if constexpr (_Ctx::__names_domain(_Key(), _Tag())
                         || (_Ctx::__names_scheduler(_Key(), _Tag())
                             && !_Ctx::template __nested<_Key>::__type_only))
        return __facade::__domain_at<_Ctx>(__via<_Key, _Tag, _Src>());
      else
        return __mtype<void>();
    }
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
