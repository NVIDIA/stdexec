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
#  include "__connect.hpp"
#  include "__domain.hpp"
#  include "__env.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__facade_join.hpp"
#  include "__facade_opstate.hpp"
#  include "__facade_receiver.hpp"
#  include "__facade_resolve.hpp"
#  include "__facade_walk.hpp"
#  include "__get_completion_signatures.hpp"
#  include "__meta.hpp"
#  include "__query.hpp"
#  include "__receivers.hpp"
#  include "__schedulers.hpp"
#  include "__sender_concepts.hpp"
#  include "__transform_sender.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"
#  include "__utility.hpp"
#  include "__variant.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    template <class _Tag, class _Event>
    struct __source_if
    {
      using __t = __mlist<>;
    };

    template <class _Tag, class... _Args, class _Src>
    struct __source_if<_Tag, __walk_event<_Tag(_Args...), _Src>>
    {
      using __t = __mlist<_Src>;
    };

    template <class _Tag, class _Events>
    struct __sources_of;

    template <class _Tag, class... _Events>
    struct __sources_of<_Tag, __mlist<_Events...>>
    {
      using __t = __mcall<__mconcat<__munique<>>, typename __source_if<_Tag, _Events>::__t...>;
    };

    // The sources of a channel's completions. A channel that has none has the source that
    // the algorithm names for it, if any (see __defaults::__empty_channel_source).
    template <class _Algo, class _Tag, class _Sources>
    struct __channel_sources
    {
      using __t = _Sources;
    };

    template <class _Algo, class _Tag>
      requires(!__same_as<typename _Algo::template __empty_channel_source<_Tag>, void>)
    struct __channel_sources<_Algo, _Tag, __mlist<>>
    {
      using __t = __mlist<typename _Algo::template __empty_channel_source<_Tag>>;
    };

    template <class _Scheds>
    struct __the_one_scheduler
    {
      using __t = void;
    };

    template <class _Sched>
    struct __the_one_scheduler<__mlist<_Sched>>
    {
      using __t = _Sched;
    };

    template <class _Ctx, class _Sources, class... _QEnv>
    struct __channel_join;

    template <class _Ctx, class... _Srcs, class... _QEnv>
    struct __channel_join<_Ctx, __mlist<_Srcs...>, _QEnv...>
    {
      static constexpr bool __has_events = sizeof...(_Srcs) != 0;

      static constexpr __behavior_t __behavior = __facade::__join(
        __resolve<_Ctx, _Srcs, _QEnv...>::__behavior...);

      static consteval auto __get_domain() noexcept
      {
        if constexpr ((__same_as<typename __resolve<_Ctx, _Srcs, _QEnv...>::__domain_t, void>
                       || ...))
          return __mtype<void>();
        else
          return __mtype<
            __domain_join_t<typename __resolve<_Ctx, _Srcs, _QEnv...>::__domain_t...>>();
      }

      using __domain_t = decltype(__get_domain())::__t;

      // A completion scheduler is a runtime value, so report one only if every event on
      // this channel gets its scheduler from the same place.
      using __sched_t = __the_one_scheduler<
        __mcall<__munique<>, typename __resolve<_Ctx, _Srcs, _QEnv...>::__sched_t...>>::__t;
    };

    template <class _Ctx, class _Src, class... _QEnv>
    struct __dispatch_domain
    {
      using __t = __resolve<_Ctx, _Src, _QEnv...>::__domain_t;
    };

    template <class _Ctx, class... _QEnv>
    struct __dispatch_domain<_Ctx, void, _QEnv...>
    {
      using __t = void;
    };

    // The domain of a nested operation's completion, if it can complete that way, or if its
    // attributes say where it would (as the standard's SCHED-ATTRS do for continues_on, of a
    // child that never completes with a value)
    template <class _Ctx, class _Key, class _Tag, class _Src, class... _QEnv>
    struct __dispatch_domain<_Ctx, __via<_Key, _Tag, _Src>, _QEnv...>
    {
      using __algo_t     = _Ctx::__algo_t;
      using __sndr_t     = _Ctx::__sndr_t;
      using __resolved_t = __resolve<_Ctx, __via<_Key, _Tag, _Src>, _QEnv...>;

      static consteval auto __get() noexcept
      {
        if constexpr (__sends<_Tag,
                              typename _Ctx::template __nested_sender_t<_Key>,
                              __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>)
          return __mtype<typename __resolved_t::__domain_t>();
        else if constexpr (__resolved_t::__has_own_domain || __resolved_t::__own_sched)
          return __mtype<typename __resolved_t::__domain_t>();
        else
          return __mtype<void>();
      }

      using __t = decltype(__get())::__t;
    };

    // An object with no attributes
    struct __no_attrs
    {
      void query() const noexcept = delete;
    };

    // The sender whose attributes answer forwarding queries that are not
    // completion queries, given the key of the algorithm's item source: the
    // item source, if the algorithm names one (see __defaults::__item_source),
    // and otherwise the child, if there is exactly one.
    template <std::size_t _Idx, class _Sender>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __fwd_sender(__child<_Idx> const *, _Sender const &__sndr) noexcept
      -> decltype(auto)
    {
      return __facade::__get_child<_Idx>(__sndr);
    }

    template <class _Sender>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __fwd_sender(void const *, _Sender const &__sndr) noexcept -> decltype(auto)
    {
      if constexpr (__nbr_children_v<_Sender> == 1)
        return __facade::__get_child<0>(__sndr);
      else
        return __no_attrs();
    }

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Sender>
    struct __attrs
    {
      template <class _Tag, class... _QEnv>
      using __join_t = __channel_join<
        __ctx<_Algo, _Sender, _QEnv...>,
        typename __channel_sources<
          _Algo,
          _Tag,
          typename __sources_of<_Tag, __events_t<_Algo, _Sender, _QEnv...>>::__t>::__t,
        _QEnv...>;

      template <class... _QEnv>
      using __dispatch_domain_t = __dispatch_domain<__ctx<_Algo, _Sender, _QEnv...>,
                                                    typename _Algo::__dispatch_source,
                                                    _QEnv...>::__t;

      using __item_source_ptr_t = __item_source_t<_Algo, _Sender> const *;

      using __fwd_attrs_t = env_of_t<
        decltype(__facade::__fwd_sender(__item_source_ptr_t(), __declval<_Sender const &>()))>;

      // The domain in which to look for customizations of the algorithm: the dispatch domain,
      // if the algorithm names one, and otherwise the domain of its value completions. Since
      // it decides the customization, it is the sender's own, not the customized sender's.
      template <class... _QEnv>
      static consteval auto __get_customizing_domain() noexcept
      {
        if constexpr (!__same_as<__dispatch_domain_t<_QEnv...>, void>)
          return __mtype<__dispatch_domain_t<_QEnv...>>();
        else if constexpr (__walk_ok<_Algo, _Sender, _QEnv...>)
          return __mtype<typename __join_t<set_value_t, _QEnv...>::__domain_t>();
        else
          return __mtype<void>();
      }

      template <class... _QEnv>
      using __customizing_domain_t = decltype(__get_customizing_domain<_QEnv...>())::__t;

      // The algorithm of the sender as a domain that re-tags customizes it in the
      // environment, or void if none does. (Only the sender's own algorithm asks: a
      // customized sender's attributes are not customized again.) The customizing domain is
      // checked first, so that the attributes answer get_completion_domain<>() before the
      // domain is asked how it customizes the sender. (Otherwise that query would fall back
      // to the value completion domain, which would ask how the domain customizes the
      // sender.)
      template <class... _QEnv>
      static consteval auto __get_customized_algo() noexcept
      {
        if constexpr (sizeof...(_QEnv) != 1
                      || !__same_as<_Algo, __algorithm<typename _Sender::__tag_t>>)
          return __mtype<void>();  // NOLINT(bugprone-branch-clone)
        else if constexpr (!__retagging_domain<__customizing_domain_t<_QEnv...>>)
          return __mtype<void>();
        else
          return __mtype<__customized_algo_t<_Sender, _QEnv...>>();
      }

      template <class... _QEnv>
      using __customized_t = decltype(__get_customized_algo<_QEnv...>())::__t;

      template <class... _QEnv>
      static constexpr bool __customized_v = !__same_as<__customized_t<_QEnv...>, void>;

      // Without an environment, a sender is not customized, so a sender that a domain that
      // re-tags customizes in an environment can answer differently there. And a query
      // function that gets no answer in an environment asks again without one (see
      // get_completion_domain_t::__read_query_t), which would mix the customized sender's
      // answers with the uncustomized sender's. So a sender that such a domain would
      // customize (its customizing domain without an environment is one, and that domain
      // changes it in an empty environment) does not answer the completion queries without
      // an environment. (A sender that the domain has customized already, it leaves as it is.)
      template <class... _QEnv>
      static consteval auto __answers_without_env() noexcept -> bool
      {
        if constexpr (sizeof...(_QEnv) != 0
                      || !__same_as<_Algo, __algorithm<typename _Sender::__tag_t>>)
          return true;  // NOLINT(bugprone-branch-clone)
        else if constexpr (!__retagging_domain<__customizing_domain_t<>>)
          return true;
        else if constexpr (__callable<transform_sender_t, _Sender, env<> const &>)
          return __same_as<__decay_t<__call_result_t<transform_sender_t, _Sender, env<> const &>>,
                           _Sender>;
        else
          return false;
      }

      // Where the sender's _Tag completions get their completion scheduler from: the
      // scheduler expression that the get_completion_scheduler<_Tag> query below evaluates,
      // or void if the query has no answer. (See __sched_place_of.)
      template <class _Tag, class... _QEnv>
      static consteval auto __get_sched_place() noexcept
      {
        if constexpr (sizeof...(_QEnv) > 1)
          return __mtype<void>();  // NOLINT(bugprone-branch-clone)
        else if constexpr (__customized_v<_QEnv...>)
          return __mtype<typename __attrs<__customized_t<_QEnv...>,
                                          _Sender>::template __sched_place_t<_Tag, _QEnv...>>();
        else if constexpr (!__answers_without_env<_QEnv...>()
                           || !__walk_ok<_Algo, _Sender, _QEnv...>)
          return __mtype<void>();
        else
          return __mtype<typename __join_t<_Tag, _QEnv...>::__sched_t>();
      }

      template <class _Tag, class... _QEnv>
      using __sched_place_t = decltype(__get_sched_place<_Tag, _QEnv...>())::__t;

      // Each completion query is available only if the sender type-checks in the query's
      // environment.
      template <class _Tag, class... _QEnv>
        requires(sizeof...(_QEnv) <= 1) && (!__customized_v<_QEnv...>)
             && (__answers_without_env<_QEnv...>())
             && __walk_ok<_Algo, _Sender, _QEnv...> && __join_t<_Tag, _QEnv...>::__has_events
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(__get_completion_behavior_t<_Tag>, _QEnv const &...) const noexcept
      {
        return __completion_behavior::__constant_t<__join_t<_Tag, _QEnv...>::__behavior>();
      }

      // (get_completion_domain<>(), whose _Tag is void, is answered below.)
      template <class _Tag, class... _QEnv>
        requires(sizeof...(_QEnv) <= 1) && (!__same_as<_Tag, void>) && (!__customized_v<_QEnv...>)
             && (__answers_without_env<_QEnv...>()) && __walk_ok<_Algo, _Sender, _QEnv...>
             && (!__same_as<typename __join_t<_Tag, _QEnv...>::__domain_t, void>)
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(get_completion_domain_t<_Tag>, _QEnv const &...) const noexcept ->
        typename __join_t<_Tag, _QEnv...>::__domain_t
      {
        return {};
      }

      // The domain in which to look for customizations of the algorithm (see
      // __get_customizing_domain). When the algorithm names a dispatch domain, this does not
      // require the sender to type-check in the query's environment, unlike the other
      // completion queries, because a customization can be what makes it type-check (for
      // example, by giving a child a different environment).
      template <class... _QEnv>
        requires(sizeof...(_QEnv) <= 1) && (!__same_as<__customizing_domain_t<_QEnv...>, void>)
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(get_completion_domain_t<>, _QEnv const &...) const noexcept
        -> __customizing_domain_t<_QEnv...>
      {
        return {};
      }

      template <class _Tag, class... _QEnv>
        requires(sizeof...(_QEnv) <= 1) && (!__customized_v<_QEnv...>)
             && (__answers_without_env<_QEnv...>()) && __walk_ok<_Algo, _Sender, _QEnv...>
             && (!__same_as<typename __join_t<_Tag, _QEnv...>::__sched_t, void>)
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(get_completion_scheduler_t<_Tag>, _QEnv const &...__env) const noexcept
      {
        return __join_t<_Tag, _QEnv...>::__sched_t::template __eval<_Algo>(__sndr_, __env...);
      }

      // In an environment in which a domain that re-tags customizes the sender, the
      // completion queries other than get_completion_domain<>() are answered as the
      // customized sender's are. (Its algorithm computes them from the sender as it is: the
      // parts of a re-tagged sender are the same.)
      template <class _Query, class _QEnv>
        requires __completion_query<_Query> && (!__same_as<_Query, get_completion_domain_t<>>)
              && __customized_v<_QEnv>
              && __queryable_with<__attrs<__customized_t<_QEnv>, _Sender>, _Query, _QEnv const &>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(_Query, _QEnv const &__env) const noexcept -> decltype(auto)
      {
        return __attrs<__customized_t<_QEnv>, _Sender>{__sndr_}.query(_Query(), __env);
      }

      // Other forwarding queries are answered by the attributes the algorithm names. (The
      // attributes' type is a template parameter so that it is checked only on use. The result
      // type is deduced: compilers that substitute into the return type before checking the
      // constraints, as Clang does through version 19, would otherwise ask those attributes a
      // completion query, such as get_completion_domain<>(), in the environment of the query.
      // The child must be asked in the environment that the algorithm gives it.)
      template <class _FwdAttrs = __fwd_attrs_t, __forwarding_query _Query, class... _Args>
        requires(!__completion_query<_Query>) && __queryable_with<_FwdAttrs, _Query, _Args...>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(_Query, _Args &&...__args) const
        noexcept(__nothrow_queryable_with<_FwdAttrs, _Query, _Args...>) -> decltype(auto)
      {
        return STDEXEC::get_env(__facade::__fwd_sender(__item_source_ptr_t(), __sndr_))
          .query(_Query(), static_cast<_Args &&>(__args)...);
      }

      _Sender const &__sndr_;
    };
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
