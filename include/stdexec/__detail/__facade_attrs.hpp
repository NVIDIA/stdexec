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
#  include "__domain.hpp"
#  include "__env.hpp"
#  include "__facade_ctx.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__facade_join.hpp"
#  include "__facade_receiver.hpp"
#  include "__facade_resolve.hpp"
#  include "__facade_walk.hpp"
#  include "__meta.hpp"
#  include "__query.hpp"
#  include "__schedulers.hpp"
#  include "__transform_sender.hpp"
#  include "__type_traits.hpp"
#  include "__typeinfo.hpp"
#  include "__utility.hpp"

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
    // Attribute derivation: the attributes of a channel are the join, over the
    // provenances of the channel's completions, of what the attributes report
    // about each (see __facade_resolve.hpp). _Ctx is the context of a walk that
    // succeeded.

    // The provenances of the _Tag completions. A channel that has no
    // completions has the provenance that the algorithm names for it, if any
    // (see __defaults::__empty_channel_source).
    template <class _Ctx, class _Tag>
    consteval auto __channel(_Tag) noexcept
    {
      constexpr auto __srcs = __facade::__sources_of(_Tag(), __facade::__events_of<_Ctx>());
      if constexpr (__srcs.__size() != 0)
        return __srcs;  // NOLINT(bugprone-branch-clone)
      else if constexpr (__same_as<typename _Ctx::__algo_t::template __empty_channel_source<_Tag>,
                                   void>)
        return __srcs;
      else
        return __list<typename _Ctx::__algo_t::template __empty_channel_source<_Tag>>();
    }

    template <class _Ctx, class _Tag, class... _Ts>
    consteval auto __sig_channel(_Tag, __list<_Ts...>) noexcept
    {
      constexpr auto __srcs = __facade::__sources_of_sig(_Tag(),
                                                         __list<_Ts...>(),
                                                         __facade::__events_of<_Ctx>());
      if constexpr (__srcs.__size() != 0)
        return __srcs;
      else
        return __facade::__channel<_Ctx>(_Tag());
    }

    template <class _Tag, class... _Ts>
    struct __get_completion_scheduler_for_t
    { };

    template <class _Ctx, class... _Srcs>
    consteval auto __channel_behavior(__list<_Srcs...>) noexcept -> __behavior_t
    {
      return __facade::__join(__facade::__behavior_at<_Ctx>(_Srcs())...);
    }

    template <class _Ctx, class... _Srcs>
    consteval auto __channel_domain(__list<_Srcs...>) noexcept
    {
      return __facade::__join_domains(__facade::__domain_at<_Ctx>(_Srcs())...);
    }

    template <class _Ctx, class... _Srcs>
    consteval auto __channel_scheduler(__list<_Srcs...>) noexcept
    {
      return __facade::__join_schedulers(__facade::__scheduler_at<_Ctx>(_Srcs())...);
    }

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

    ////////////////////////////////////////////////////////////////////////////////////////
    // The attributes of a sender of a facade algorithm
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Sender>
    struct __attrs
    {
      template <class... _QEnv>
      using __ctx_t = __ctx<_Algo, _Sender, _QEnv...>;

      using __item_source_ptr_t = __item_source_t<_Algo, _Sender> const *;

      using __fwd_attrs_t = env_of_t<
        decltype(__facade::__fwd_sender(__item_source_ptr_t(), __declval<_Sender const &>()))>;

      // The domain in which to look for customizations of the algorithm: the
      // dispatch domain, if the algorithm names one, and otherwise the domain
      // of its value completions. Since it decides the customization, it is the
      // sender's own, not the customized sender's.
      template <class... _QEnv>
      static consteval auto __customizing_domain() noexcept
      {
        if constexpr (__facade::__known(__facade::__dispatch_domain<__ctx_t<_QEnv...>>(
                        __mtype<typename _Algo::__dispatch_source>())))
          return __facade::__dispatch_domain<__ctx_t<_QEnv...>>(
            __mtype<typename _Algo::__dispatch_source>());
        else if constexpr (__walk_ok<__ctx_t<_QEnv...>>)
          return __facade::__channel_domain<__ctx_t<_QEnv...>>(
            __facade::__channel<__ctx_t<_QEnv...>>(set_value_t()));
        else
          return __mtype<void>();
      }

      // The algorithm of the sender as a domain that re-tags customizes it in
      // the environment, or none. (Only the sender's own algorithm asks: a
      // customized sender's attributes are not customized again.) The
      // customizing domain is checked first, so that the attributes answer
      // get_completion_domain<>() before the domain is asked how it customizes
      // the sender. (Otherwise that query would fall back to the value
      // completion domain, which would ask how the domain customizes the
      // sender.)
      template <class... _QEnv>
      static consteval auto __customized_algo() noexcept
      {
        if constexpr (sizeof...(_QEnv) != 1
                      || !__same_as<_Algo, __algorithm<typename _Sender::__tag_t>>)
          return __mtype<void>();  // NOLINT(bugprone-branch-clone)
        else if constexpr (!__facade::__retags(__customizing_domain<_QEnv...>()))
          return __mtype<void>();
        else
          return __facade::__customized_algo<_Sender, _QEnv...>();
      }

      // Is the sender customized, in the environment, by a domain that re-tags?
      template <class... _QEnv>
      static consteval auto __customized() noexcept -> bool
      {
        return __facade::__known(__customized_algo<_QEnv...>());
      }

      // The attributes of the customized sender
      template <class... _QEnv>
      using __customized_attrs_t = __attrs<__t<decltype(__customized_algo<_QEnv...>())>, _Sender>;

      // Without an environment, a sender is not customized, so a sender that a
      // domain that re-tags customizes in an environment can answer differently
      // there. And a query function that gets no answer in an environment asks
      // again without one (see get_completion_domain_t::__read_query_t), which
      // would mix the customized sender's answers with the uncustomized
      // sender's. So a sender that such a domain would customize (its
      // customizing domain without an environment is one, and that domain
      // changes it in an empty environment) does not answer the completion
      // queries without an environment. (A sender that the domain has
      // customized already, it leaves as it is.)
      template <class... _QEnv>
      static consteval auto __answers_without_env() noexcept -> bool
      {
        if constexpr (sizeof...(_QEnv) != 0
                      || !__same_as<_Algo, __algorithm<typename _Sender::__tag_t>>)
          return true;  // NOLINT(bugprone-branch-clone)
        else if constexpr (!__facade::__retags(__customizing_domain<>()))
          return true;
        else if constexpr (__callable<transform_sender_t, _Sender, env<> const &>)
          return __same_as<__decay_t<__call_result_t<transform_sender_t, _Sender, env<> const &>>,
                           _Sender>;
        else
          return false;
      }

      // Do the attributes derive the answers to the completion queries from the
      // sender's events in the environment? They do if the sender type-checks
      // there, unless they are the customized sender's there, or the sender
      // does not answer without an environment.
      template <class... _QEnv>
      static consteval auto __derives() noexcept -> bool
      {
        if constexpr (sizeof...(_QEnv) > 1)
          return false;  // NOLINT(bugprone-branch-clone)
        else if constexpr (__customized<_QEnv...>())
          return false;
        else if constexpr (!__answers_without_env<_QEnv...>())
          return false;
        else
          return __walk_ok<__ctx_t<_QEnv...>>;
      }

      // How the sender's _Tag completions happen in the environment:
      // __behavior_t(), if it has none, or if the attributes do not say
      template <class _Tag, class... _QEnv>
      static consteval auto __behavior() noexcept -> __behavior_t
      {
        if constexpr (__derives<_QEnv...>())
          return __facade::__channel_behavior<__ctx_t<_QEnv...>>(
            __facade::__channel<__ctx_t<_QEnv...>>(_Tag()));
        else
          return __behavior_t();
      }

      // The domain in which they happen, or none. (get_completion_domain<>(),
      // whose _Tag is void, is not about a kind of completion.)
      template <class _Tag, class... _QEnv>
      static consteval auto __domain() noexcept
      {
        if constexpr (__same_as<_Tag, void>)
          return __mtype<void>();
        else if constexpr (__derives<_QEnv...>())
          return __facade::__channel_domain<__ctx_t<_QEnv...>>(
            __facade::__channel<__ctx_t<_QEnv...>>(_Tag()));
        else
          return __mtype<void>();
      }

      // Where the sender's _Tag completions get their completion scheduler
      // from: the scheduler expression that the get_completion_scheduler<_Tag>
      // query below evaluates, or none if the query has no answer. (See
      // __sched_place_of.)
      template <class _Tag, class... _QEnv>
      static consteval auto __scheduler() noexcept
      {
        if constexpr (sizeof...(_QEnv) > 1)
          return __mtype<void>();  // NOLINT(bugprone-branch-clone)
        else if constexpr (__customized<_QEnv...>())
          return __customized_attrs_t<_QEnv...>::template __scheduler<_Tag, _QEnv...>();
        else if constexpr (!__derives<_QEnv...>())
          return __mtype<void>();
        else
          return __facade::__channel_scheduler<__ctx_t<_QEnv...>>(
            __facade::__channel<__ctx_t<_QEnv...>>(_Tag()));
      }

      // Each completion query is available only if the sender type-checks in
      // the query's environment.
      template <class _Tag, class... _QEnv>
        requires(__behavior<_Tag, _QEnv...>() != __behavior_t())
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(__get_completion_behavior_t<_Tag>, _QEnv const &...) const noexcept
      {
        return __completion_behavior::__constant_t<__behavior<_Tag, _QEnv...>()>();
      }

      // (get_completion_domain<>(), whose _Tag is void, is answered below.)
      template <class _Tag, class... _QEnv>
        requires(__facade::__known(__domain<_Tag, _QEnv...>()))
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(get_completion_domain_t<_Tag>, _QEnv const &...) const noexcept
        -> __t<decltype(__domain<_Tag, _QEnv...>())>
      {
        return {};
      }

      // The domain in which to look for customizations of the algorithm (see
      // __customizing_domain). When the algorithm names a dispatch domain, this
      // does not require the sender to type-check in the query's environment,
      // unlike the other completion queries, because a customization can be
      // what makes it type-check (for example, by giving a child a different
      // environment).
      template <class... _QEnv>
        requires(sizeof...(_QEnv) <= 1) && (__facade::__known(__customizing_domain<_QEnv...>()))
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(get_completion_domain_t<>, _QEnv const &...) const noexcept
        -> __t<decltype(__customizing_domain<_QEnv...>())>
      {
        return {};
      }

      template <class _Tag, class... _QEnv>
        requires(__derives<_QEnv...>()) && (__facade::__known(__scheduler<_Tag, _QEnv...>()))
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(get_completion_scheduler_t<_Tag>, _QEnv const &...__env) const noexcept
      {
        using __sched_t = __t<decltype(__scheduler<_Tag, _QEnv...>())>;
        return __sched_t::template __eval<_Algo>(__sndr_, __env...);
      }

      template <class _Tag, class _SigList, class... _QEnv>
      static consteval auto __sig_scheduler() noexcept
      {
        if constexpr (sizeof...(_QEnv) > 1)
          return __mtype<void>();  // NOLINT(bugprone-branch-clone)
        else if constexpr (__customized<_QEnv...>())
          return __scheduler<_Tag, _QEnv...>();
        else if constexpr (!__derives<_QEnv...>())
          return __mtype<void>();
        else
          return __facade::__channel_scheduler<__ctx_t<_QEnv...>>(
            __facade::__sig_channel<__ctx_t<_QEnv...>>(_Tag(), _SigList()));
      }

      template <class _Tag, class... _Ts, class... _QEnv>
        requires(__derives<_QEnv...>())
             && (__facade::__known(__sig_scheduler<_Tag, __list<_Ts...>, _QEnv...>()))
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(__get_completion_scheduler_for_t<_Tag, _Ts...>,
                           _QEnv const &...__env) const noexcept
      {
        using __sched_t = __t<decltype(__sig_scheduler<_Tag, __list<_Ts...>, _QEnv...>())>;
        return __sched_t::template __eval<_Algo>(__sndr_, __env...);
      }

      // In an environment in which a domain that re-tags customizes the sender,
      // the completion queries other than get_completion_domain<>() are
      // answered as the customized sender's are. (Its algorithm computes them
      // from the sender as it is: the parts of a re-tagged sender are the
      // same.)
      template <class _Query, class _QEnv>
        requires __completion_query<_Query> && (!__same_as<_Query, get_completion_domain_t<>>)
              && (__customized<_QEnv>())
              && __queryable_with<__customized_attrs_t<_QEnv>, _Query, _QEnv const &>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(_Query, _QEnv const &__env) const noexcept -> decltype(auto)
      {
        return __customized_attrs_t<_QEnv>{__sndr_}.query(_Query(), __env);
      }

      // Other forwarding queries are answered by the attributes the algorithm
      // names. (The attributes' type is a template parameter so that it is
      // checked only on use. The result type is deduced: compilers that
      // substitute into the return type before checking the constraints, as
      // Clang does through version 19, would otherwise ask those attributes a
      // completion query, such as get_completion_domain<>(), in the environment
      // of the query. The child must be asked in the environment that the
      // algorithm gives it.)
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
