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
#  include "__completion_signatures.hpp"
#  include "__concepts.hpp"
#  include "__diagnostics.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__facade_join.hpp"
#  include "__facade_opstate.hpp"
#  include "__facade_resolve.hpp"
#  include "__meta.hpp"
#  include "__type_traits.hpp"
#  include "__typeinfo.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    ////////////////////////////////////////////////////////////////////////////////////////
    // The walk: a consteval traversal from start() through the effect tokens
    // that finds every (signature, provenance) event. It evaluates each nested
    // sender's get_completion_signatures, so an ill-typed nested sender fails
    // the walk the same way it would fail any other algorithm: by throwing, or
    // by returning the error.
    //
    // _Ctx is the context of the walk (see __ctx): the algorithm, its sender,
    // and the environment, if there is one.

    // The events that a walk finds
    template <class... _Events>
    struct __events
    {};

    // Concatenates lists of events, or returns the first error. (Errors are
    // returned only when constexpr exceptions are not available; otherwise they
    // are thrown.)
    template <class... _Results>
    consteval auto __concat_events(_Results...) noexcept
    {
      using __error_t = __mfind_error<_Results...>;
      if constexpr (__merror<__error_t>)
        return __error_t();
      else
        return __mcall<__mconcat<__q<__events>>, _Results...>();
    }

    // The type of the algorithm's state in the walk. It is named only once the
    // children are known to type-check, because it may depend on their
    // completions, and once the algorithm has any environment it needs.
    template <class _Ctx>
    using __state_of_t =
      __state_type_t<typename _Ctx::__algo_t, typename _Ctx::__sndr_t, typename _Ctx::__rcvr_t>;

    template <class _Ctx, class _Src, class... _Items>
    consteval auto __token_events(_Src, __effects<_Items...>);

    // The events of one completion of the child or nested operation keyed by
    // _Key, which was started from _Src: the events of the algorithm's handler
    // for it
    template <class _Ctx, class _Key, class _Src, class _Tag, class... _Args>
    consteval auto __sig_events(_Key, _Src, __mtype<_Tag(_Args...)>)
    {
      using __token_t = decltype(_Ctx::__algo_t::__complete(_Key(),
                                                            __declval<__state_of_t<_Ctx> &>(),
                                                            _Tag(),
                                                            __declval<_Args>()...));
      return __facade::__token_events<_Ctx>(__via<_Key, _Tag, _Src>(), __token_t());
    }

    template <class _Ctx, class _Key, class _Src, class... _Sigs>
    consteval auto __sigs_events(_Key, _Src, completion_signatures<_Sigs...>)
    {
      return __facade::__concat_events(
        __facade::__sig_events<_Ctx>(_Key(), _Src(), __mtype<_Sigs>())...);
    }

    // The events of starting the child or nested operation keyed by _Key from
    // _Src
    template <class _Ctx, class _Key, class _Src>
    consteval auto __nested_events(_Key, _Src)
    {
      auto __sigs = _Ctx::__nested_completions(_Key());
      STDEXEC_IF_OK(__sigs)
      {
        return __facade::__sigs_events<_Ctx>(_Key(), _Src(), __sigs);
      }
    }

    // Is the operation keyed by a key on the path to a provenance? (Then
    // starting it again from there is a loop.)
    template <class _Key>
    consteval auto __on_path(_Key, __from_start) noexcept -> bool
    {
      return false;
    }

    template <class _Key, class _Key2, class _Tag, class _Src>
    consteval auto __on_path(_Key, __via<_Key2, _Tag, _Src>) noexcept -> bool
    {
      if constexpr (__same_as<_Key, _Key2>)
        return true;
      else
        return __facade::__on_path(_Key(), _Src());
    }

    // Was the operation keyed by a key started, earlier on the path to a
    // provenance, in the place where the operations that are started from _Now
    // start? (See __same_place.)
    template <class _Ctx, class _Key, class _Now>
    consteval auto __started_in_place_of(_Key, _Now, __from_start) noexcept -> bool
    {
      return false;
    }

    template <class _Ctx, class _Key, class _Now, class _Key2, class _Tag, class _Src>
    consteval auto __started_in_place_of(_Key, _Now, __via<_Key2, _Tag, _Src>) noexcept -> bool
    {
      if constexpr (!__same_as<_Key, _Key2>)
        return __facade::__started_in_place_of<_Ctx>(_Key(), _Now(), _Src());
      else if constexpr (__facade::__same_place<_Ctx>(_Now(), _Src()))
        return true;
      else
        return __facade::__started_in_place_of<_Ctx>(_Key(), _Now(), _Src());
    }

    // A completion that the algorithm sends from _Src is an event.
    template <class _Ctx, class _Src, class _Sig>
    consteval auto __item_events(_Src, __mtype<_Sig>) noexcept -> __events<__walk_event<_Sig, _Src>>
    {
      return {};
    }

    // A nested operation that is started again from one of its own completions
    // (directly, or through other operations) is a loop. An iteration starts
    // where the one before it ended, which can be somewhere other than where
    // the first one started, so the iterations can complete in different
    // places. But the attributes of a place are few (a behavior, a domain, and
    // a scheduler expression), and those of the completions of an operation
    // depend only on those of the place where it starts (see
    // __facade_resolve.hpp). So the walk follows the loop until an iteration
    // starts in a place where an earlier iteration on the same path started.
    // From then on, the iterations complete as earlier ones did, so starting
    // the operation there adds no events.
    template <class _Ctx, class _Src, class _Key>
    consteval auto __item_events(_Src, __mtype<__starts<_Key>>)
    {
      if constexpr (!__facade::__on_path(_Key(), _Src()))
        return __facade::__nested_events<_Ctx>(_Key(), _Src());  // NOLINT(bugprone-branch-clone)
      else if constexpr (__facade::__started_in_place_of<_Ctx>(_Key(), _Src(), _Src()))
        return __events<>();
      else
        return __facade::__nested_events<_Ctx>(_Key(), _Src());
    }

    // The events of what a handler did when it ran from _Src
    template <class _Ctx, class _Src, class... _Items>
    consteval auto __token_events(_Src, __effects<_Items...>)
    {
      using __error_t = __mfind_error<_Items...>;
      if constexpr (__merror<__error_t>)  // a handler reported a type error
        return STDEXEC::__throw_compile_time_error_r<__events<>>(__error_t());
      else
        return __facade::__concat_events(
          __facade::__item_events<_Ctx>(_Src(), __mtype<_Items>())...);
    }

    template <class _Sigs>
    consteval auto __error_or_nothing(_Sigs __sigs)
    {
      if constexpr (__merror<_Sigs>)
        return __sigs;
      else
        return __events<>();
    }

    template <class _Ctx, std::size_t... _Is>
    consteval auto __walk_impl(__indices<_Is...>)
    {
      if constexpr (!(_Ctx::template __nested<__child<_Is>>::__ok && ...))
      {
        // Evaluating an ill-typed child's get_completion_signatures throws its
        // error (or returns it), which becomes this sender's error.
        return __facade::__concat_events(
          __facade::__error_or_nothing(_Ctx::__nested_completions(__child<_Is>()))...);
      }
      else if constexpr (_Ctx::__dependent())
      {
        // Checked after the children, so that a child's type error is still
        // reported when the sender is constructed.
        return STDEXEC::__throw_dependent_sender_error_r<__events<>, typename _Ctx::__sndr_t>();
      }
      else if constexpr (__merror<__state_of_t<_Ctx>>)
      {
        // __state_type names a type error
        return STDEXEC::__throw_compile_time_error_r<__events<>>(__state_of_t<_Ctx>());
      }
      else
      {
        using __children_t =
          __children_ref<__connected_children_v<typename _Ctx::__algo_t, typename _Ctx::__sndr_t>,
                         void>;
        using __token_t = decltype(_Ctx::__algo_t::__start(__declval<__state_of_t<_Ctx> &>(),
                                                           __declval<__children_t &>()));
        return __facade::__token_events<_Ctx>(__from_start(), __token_t());
      }
    }

    // The events of the operation of the context's sender: __events<...>. If
    // the sender does not type-check, this throws the error (or returns it).
    template <class _Ctx>
    consteval auto __walk()
    {
      return __facade::__walk_impl<_Ctx>(
        __make_indices<__nbr_children_v<typename _Ctx::__sndr_t>>());
    }

    consteval auto __is_ok(auto __result) noexcept -> bool
    {
      return !__merror<decltype(__result)>;
    }

    // Did the walk succeed? This is false, rather than a hard error, when the
    // walk throws. (The same technique as __constant_completion_signatures.)
    template <class _Ctx>
    concept __walk_ok = requires { typename __mbool<__facade::__is_ok(__facade::__walk<_Ctx>())>; }
                     && __facade::__is_ok(__facade::__walk<_Ctx>());

    // The events of a walk that succeeded. (The walk's result is its type, so
    // this names it without walking again.)
    template <class _Ctx>
      requires __walk_ok<_Ctx>
    consteval auto __events_of() noexcept
    {
      return decltype(__facade::__walk<_Ctx>())();
    }

    // The completion signatures of the events
    template <class... _Sigs, class... _Srcs>
    consteval auto __signatures_of(__events<__walk_event<_Sigs, _Srcs>...>) noexcept
      -> __mcall<__munique<__q<completion_signatures>>, _Sigs...>
    {
      return {};
    }

    // The provenance of an event, if the event is a _Tag completion
    template <class _Tag, class _Event>
    consteval auto __source_if(_Tag, _Event) noexcept -> __list<>
    {
      return {};
    }

    template <class _Tag, class... _Args, class _Src>
    consteval auto __source_if(_Tag, __walk_event<_Tag(_Args...), _Src>) noexcept -> __list<_Src>
    {
      return {};
    }

    // The provenances of the _Tag completions among the events
    template <class _Tag, class... _Events>
    consteval auto __sources_of(_Tag, __events<_Events...>) noexcept
    {
      return __facade::__unique(__facade::__concat(__facade::__source_if(_Tag(), _Events())...));
    }

    // The provenance of an event, if the event is a _Tag completion whose
    // arguments, decayed, are _Ts...
    template <class _Tag, class _Args, class _Event>
    consteval auto __source_if_sig(_Tag, _Args, _Event) noexcept -> __list<>
    {
      return {};
    }

    template <class _Tag, class... _Ts, class... _Args, class _Src>
      requires __same_as<__list<__decay_t<_Args>...>, __list<_Ts...>>
    consteval auto
    __source_if_sig(_Tag, __list<_Ts...>, __walk_event<_Tag(_Args...), _Src>) noexcept
      -> __list<_Src>
    {
      return {};
    }

    // The provenances of the _Tag completions among the events whose arguments,
    // decayed, are those of the list _Args
    template <class _Tag, class _Args, class... _Events>
    consteval auto __sources_of_sig(_Tag, _Args, __events<_Events...>) noexcept
    {
      return __facade::__unique(
        __facade::__concat(__facade::__source_if_sig(_Tag(), _Args(), _Events())...));
    }
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
