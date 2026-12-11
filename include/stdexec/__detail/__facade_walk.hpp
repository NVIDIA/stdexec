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
#  include "__completion_behavior.hpp"
#  include "__concepts.hpp"
#  include "__diagnostics.hpp"
#  include "__domain.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__facade_opstate.hpp"
#  include "__facade_receiver.hpp"
#  include "__get_completion_signatures.hpp"
#  include "__meta.hpp"
#  include "__receivers.hpp"
#  include "__schedulers.hpp"
#  include "__sender_concepts.hpp"
#  include "__transform_sender.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"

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
    // The walk: a consteval traversal from start() through the effect tokens that finds
    // every (signature, provenance) event. It evaluates each nested sender's
    // get_completion_signatures, so an ill-typed nested sender fails the walk the same way
    // it would fail any other algorithm: by throwing, or by returning the error.

    // The sender of the child or nested operation keyed by _Key. A child's is
    // the child. For a key of its own, the algorithm says what the sender is
    // with a hook, __nested_sender(key, sndr, env...). It is used for its type,
    // and by the attributes for its own attributes. (A nested sender that is
    // created at run time is returned as an __mtype.)
    template <class _Algo, class _Sender, class _Key, class... _Env>
    struct __nested_sender_of
    {
      using __t =
        __unwrap_type<decltype(_Algo::__nested_sender(_Key(),
                                                      __declval<__cref_t<_Sender>>(),
                                                      __declval<__cref_t<_Env>>()...))>::__t;
    };

    template <class _Algo, class _Sender, std::size_t _Idx, class... _Env>
    struct __nested_sender_of<_Algo, _Sender, __child<_Idx>, _Env...>
    {
      using __t = __nth_child_of_t<_Sender, _Idx>;
    };

    // Is the nested sender keyed by _Key known only by its type (because it is created at
    // run time), or can attribute queries inspect it?
    template <class _Algo, class _Sender, class _Key, class... _Env>
    inline constexpr bool __type_only_v =
      __is_instance_of<decltype(_Algo::__nested_sender(_Key(),
                                                       __declval<__cref_t<_Sender>>(),
                                                       __declval<__cref_t<_Env>>()...)),
                       __mtype>;

    template <class _Algo, class _Sender, std::size_t _Idx, class... _Env>
    inline constexpr bool __type_only_v<_Algo, _Sender, __child<_Idx>, _Env...> = false;

    // The receiver archetype of a walk that has no environment. Its environment is env<>,
    // but __completions_of_t recognizes it, and asks for completions without one.
    STDEXEC_MODULE_EXPORT_AUTHORING
    struct __no_env_receiver : __receiver_archetype_base
    {
      STDEXEC_ATTRIBUTE(nodiscard, host, device) constexpr auto get_env() const noexcept -> env<>
      {
        return {};
      }
    };

    template <class... _Env>
    struct __walk_receiver
    {
      using __t = __no_env_receiver;
    };

    template <class _Env>
    struct __walk_receiver<_Env>
    {
      using __t = __receiver_archetype<_Env>;
    };

    // The completion signatures of the child or nested operation keyed by _Key of a sender
    // connected to a receiver of type _Receiver, as the walk sees them. An algorithm whose
    // operation state depends on them must use this, so that its state agrees with the
    // walk even when the walk has no environment.
    template <class _Algo, class _Key, class _Sender, class _Receiver>
    struct __completions_of
    {
      using __env_t = env_of_t<_Receiver>;
      using __t     = __completion_signatures_of_t<
            typename __nested_sender_of<_Algo, _Sender, _Key, __env_t>::__t,
            __facade::__env_t<_Algo, _Key, _Sender, __env_t>>;
    };

    template <class _Algo, class _Key, class _Sender>
    struct __completions_of<_Algo, _Key, _Sender, __no_env_receiver>
    {
      using __t =
        __completion_signatures_of_t<typename __nested_sender_of<_Algo, _Sender, _Key>::__t>;
    };

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Key, class _Sender, class _Receiver>
    using __completions_of_t = __completions_of<_Algo, _Key, _Sender, _Receiver>::__t;

    template <class _Algo, class _Sender, class... _Env>
    struct __ctx
    {
      using __algo_t = _Algo;
      using __sndr_t = _Sender;
      using __rcvr_t = __walk_receiver<_Env...>::__t;

      template <class _Key>
      using __nested_sender_t = __nested_sender_of<_Algo, _Sender, _Key, _Env...>::__t;

      // A nested sender is asked for its completions in its environment, or in none if
      // there is none, so that a dependent child makes the walk dependent.
      template <class _Key>
      static consteval auto __nested_completions()
      {
        return STDEXEC::get_completion_signatures<
          __nested_sender_t<_Key>,
          __facade::__env_t<_Algo, _Key, _Sender, _Env>...>();
      }

      template <class _Key>
      static constexpr bool __nested_ok =
        sender_in<__nested_sender_t<_Key>, __facade::__env_t<_Algo, _Key, _Sender, _Env>...>;

      // The algorithm's own completions depend on an environment, and there is none.
      static constexpr bool __dependent = sizeof...(_Env) == 0
                                       && _Algo::template __depends_on_env<__decay_t<_Sender>>;
    };

    // Computed only once the children are known to type-check, because the state type may
    // depend on their completions, and once the algorithm has any environment it needs.
    template <class _Ctx>
    using __state_of_t =
      __state_type_t<typename _Ctx::__algo_t, typename _Ctx::__sndr_t, typename _Ctx::__rcvr_t>;

    // Concatenates lists of events, or returns the first error. (Errors are returned only
    // when constexpr exceptions are not available; otherwise they are thrown.) The walk
    // passes a list of events as a value of type __mtype<__mlist<_Events...>>.
    template <class... _Results>
    consteval auto __concat_events(_Results...) noexcept
    {
      using __error_t = __mfind_error<_Results...>;
      if constexpr (__merror<__error_t>)
        return __error_t();
      else
        return __mtype<__mcall<__mconcat<>, __t<_Results>...>>();
    }

    template <class _Ctx, class _Src, class... _Items>
    consteval auto __token_events(__effects<_Items...>);

    template <class _Ctx, class _Key, class _Src, class _Tag, class... _Args>
    consteval auto __sig_events(__mtype<_Tag(_Args...)>)
    {
      using __token_t = decltype(_Ctx::__algo_t::__complete(_Key(),
                                                            __declval<__state_of_t<_Ctx> &>(),
                                                            _Tag(),
                                                            __declval<_Args>()...));
      return __facade::__token_events<_Ctx, __via<_Key, _Tag, _Src>>(__token_t());
    }

    template <class _Ctx, class _Key, class _Src, class... _Sigs>
    consteval auto __sigs_events(completion_signatures<_Sigs...>)
    {
      return __facade::__concat_events(
        __facade::__sig_events<_Ctx, _Key, _Src>(__mtype<_Sigs>())...);
    }

    template <class _Ctx, class _Key, class _Src>
    consteval auto __nested_events()
    {
      auto __sigs = _Ctx::template __nested_completions<_Key>();
      STDEXEC_IF_OK(__sigs)
      {
        return __facade::__sigs_events<_Ctx, _Key, _Src>(__sigs);
      }
    }

    template <class _Ctx, class _Src, class _Item>
    consteval auto __item_events(__mtype<_Item>)
    {
      return __mtype<__mlist<__walk_event<_Item, _Src>>>();
    }

    // Is the operation keyed by _Key on the path to _Src? (Then starting it again from _Src
    // is a loop.)
    template <class _Key, class _Src>
    inline constexpr bool __on_path_v = false;

    template <class _Key, class _Tag, class _Src>
    inline constexpr bool __on_path_v<_Key, __via<_Key, _Tag, _Src>> = true;

    template <class _Key, class _Key2, class _Tag, class _Src>
    inline constexpr bool __on_path_v<_Key, __via<_Key2, _Tag, _Src>> = __on_path_v<_Key, _Src>;

    // (See "Attribute derivation" below.)
    template <class _Ctx, class _Src, class... _QEnv>
    struct __resolve;

    // The place where the operations that are started from _Src start, as the attributes
    // see it in the walk's environment: a behavior, a domain, and a scheduler expression
    template <class _Ctx, class _Src>
    struct __place_of;

    template <class _Algo, class _Sender, class... _Env, class _Src>
    struct __place_of<__ctx<_Algo, _Sender, _Env...>, _Src>
    {
      using __resolved_t = __resolve<__ctx<_Algo, _Sender, _Env...>, _Src, _Env...>;
      using __t          = __mlist<__completion_behavior::__constant_t<__resolved_t::__behavior>,
                                   typename __resolved_t::__domain_t,
                                   typename __resolved_t::__sched_t>;
    };

    // Was the operation keyed by _Key started in the place _Place earlier on the path to
    // _Src?
    template <class _Ctx, class _Key, class _Place, class _Src>
    inline constexpr bool __started_in_v = false;

    template <class _Ctx, class _Key, class _Place, class _Key2, class _Tag, class _Src>
    inline constexpr bool __started_in_v<_Ctx, _Key, _Place, __via<_Key2, _Tag, _Src>> =
      __started_in_v<_Ctx, _Key, _Place, _Src>;

    template <class _Ctx, class _Key, class _Place, class _Tag, class _Src>
    inline constexpr bool __started_in_v<_Ctx, _Key, _Place, __via<_Key, _Tag, _Src>> =
      __same_as<_Place, __t<__place_of<_Ctx, _Src>>> || __started_in_v<_Ctx, _Key, _Place, _Src>;

    // A nested operation that is started again from one of its own completions (directly,
    // or through other operations) is a loop. An iteration starts where the one before it
    // ended, which can be somewhere other than where the first one started, so the
    // iterations can complete in different places. But the attributes of a place are few (a
    // behavior, a domain, and a scheduler expression), and those of the completions of an
    // operation depend only on those of the place where it starts (see __resolve). So the
    // walk follows the loop until an iteration starts in a place where an earlier iteration
    // on the same path started. From then on, the iterations complete as earlier ones did, so
    // starting the operation there adds no events.
    template <class _Ctx, class _Src, class _Key>
    consteval auto __item_events(__mtype<__starts<_Key>>)
    {
      if constexpr (!__on_path_v<_Key, _Src>)
        return __facade::__nested_events<_Ctx, _Key, _Src>();  // NOLINT(bugprone-branch-clone)
      else if constexpr (__started_in_v<_Ctx, _Key, __t<__place_of<_Ctx, _Src>>, _Src>)
        return __mtype<__mlist<>>();
      else
        return __facade::__nested_events<_Ctx, _Key, _Src>();
    }

    template <class _Ctx, class _Src, class... _Items>
    consteval auto __token_events(__effects<_Items...>)
    {
      using __error_t = __mfind_error<_Items...>;
      if constexpr (__merror<__error_t>)  // a handler reported a type error
        return STDEXEC::__throw_compile_time_error_r<__mtype<__mlist<>>>(__error_t());
      else
        return __facade::__concat_events(__facade::__item_events<_Ctx, _Src>(__mtype<_Items>())...);
    }

    template <class _Sigs>
    consteval auto __error_or_nothing(_Sigs __sigs)
    {
      if constexpr (__merror<_Sigs>)
        return __sigs;
      else
        return __mtype<__mlist<>>();
    }

    template <class _Ctx, std::size_t... _Is>
    consteval auto __walk_impl(__indices<_Is...>)
    {
      if constexpr (!(_Ctx::template __nested_ok<__child<_Is>> && ...))
      {
        // Evaluating an ill-typed child's get_completion_signatures throws its error (or
        // returns it), which becomes this sender's error.
        return __facade::__concat_events(
          __facade::__error_or_nothing(_Ctx::template __nested_completions<__child<_Is>>())...);
      }
      else if constexpr (_Ctx::__dependent)
      {
        // Checked after the children, so that a child's type error is still reported when
        // the sender is constructed.
        return STDEXEC::__throw_dependent_sender_error_r<__mtype<__mlist<>>,
                                                         typename _Ctx::__sndr_t>();
      }
      else if constexpr (__merror<__state_of_t<_Ctx>>)  // __state_type names a type error
      {
        return STDEXEC::__throw_compile_time_error_r<__mtype<__mlist<>>>(__state_of_t<_Ctx>());
      }
      else
      {
        using __children_t =
          __children_ref<__connected_children_v<typename _Ctx::__algo_t, typename _Ctx::__sndr_t>,
                         void>;
        using __start_token_t = decltype(_Ctx::__algo_t::__start(__declval<__state_of_t<_Ctx> &>(),
                                                                 __declval<__children_t &>()));
        return __facade::__token_events<_Ctx, __from_start>(__start_token_t());
      }
    }

    template <class _Algo, class _Sender, class... _Env>
    consteval auto __walk()
    {
      return __facade::__walk_impl<__ctx<_Algo, _Sender, _Env...>>(
        __make_indices<__nbr_children_v<_Sender>>());
    }

    consteval auto __is_ok(auto __result) noexcept -> bool
    {
      return !__merror<decltype(__result)>;
    }

    // Did the walk succeed? This is false, rather than a hard error, when the walk throws.
    // (The same technique as __constant_completion_signatures.)
    template <class _Algo, class _Sender, class... _Env>
    concept __walk_ok = requires {
      typename __mbool<__facade::__is_ok(__facade::__walk<_Algo, _Sender, _Env...>())>;
    } && __facade::__is_ok(__facade::__walk<_Algo, _Sender, _Env...>());

    template <class _Algo, class _Sender, class... _Env>
    using __events_t = __t<decltype(__facade::__walk<_Algo, _Sender, _Env...>())>;

    template <class _Events>
    struct __sigs_of;

    template <class... _Sigs, class... _Srcs>
    struct __sigs_of<__mlist<__walk_event<_Sigs, _Srcs>...>>
    {
      using __t = __mcall<__munique<__q<completion_signatures>>, _Sigs...>;
    };
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
