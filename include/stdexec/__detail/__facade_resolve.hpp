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
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__facade_join.hpp"
#  include "__facade_opstate.hpp"
#  include "__facade_receiver.hpp"
#  include "__facade_walk.hpp"
#  include "__get_completion_signatures.hpp"
#  include "__meta.hpp"
#  include "__query.hpp"
#  include "__receivers.hpp"
#  include "__schedulers.hpp"
#  include "__transform_sender.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"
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
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Sender>
    struct __attrs;

    // The facade sender that a sender is (it may be of a type derived from one)
    template <class _Tag, class _Data, class... _Child>
    auto __as_facade_sender(__sender<_Tag, _Data, _Child...> const &)
      -> __sender<_Tag, _Data, _Child...>;

    template <class _Sender>
    struct __facade_sender_of
    {
      using __t = void;
    };

    template <class _Sender>
      requires requires { __facade::__as_facade_sender(__declval<__cref_t<_Sender>>()); }
    struct __facade_sender_of<_Sender>
    {
      using __t = decltype(__facade::__as_facade_sender(__declval<__cref_t<_Sender>>()));
    };

    template <class _Sender>
    using __facade_sender_t = __facade_sender_of<_Sender>::__t;

    // A domain may customize a facade sender by giving its data and children to another
    // facade algorithm (that is, by transforming __sender<Tag, Data, Child...> into
    // __sender<Tag2, Data, Child...>). Then the sender's operation is that algorithm's, and
    // so are its completions and attributes. And because the parts are the same, the
    // attributes can be computed from the sender as it is, without transforming it.
    template <class _Sender, class _Transformed>
    struct __retag
    {
      using __t = void;
    };

    template <class _Tag, class _Tag2, class _Data, class... _Child>
      requires(!__same_as<_Tag, _Tag2>)
    struct __retag<__sender<_Tag, _Data, _Child...>, __sender<_Tag2, _Data, _Child...>>
    {
      using __t = __algorithm<_Tag2>;
    };

    // A domain that customizes facade algorithms by re-tagging their senders says so, with a
    // member `static constexpr bool __retags_facade_senders = true;`. Then the facade sees
    // through its customizations: in an environment in which such a domain customizes a
    // sender by re-tagging it, the sender's completion attributes are the re-tagged
    // sender's (see __attrs), as are its completion signatures (which get_completion_signatures
    // computes for the customized sender). Seeing through a customization means asking the
    // domain how it would customize the sender, so the facade asks only the domains that
    // say they re-tag: a domain that decides how to customize a sender by asking the sender
    // for its own attributes (as task_scheduler_domain does for bulk) would be asked again.
    // And asking every domain would cost every attribute query a transformation.
    template <class _Domain>
    concept __retagging_domain = requires { requires bool(_Domain::__retags_facade_senders); };

    // The algorithm of the sender as the domain customizes it in the environment, if that
    // is a re-tagging by a domain that says it re-tags; otherwise void
    template <class _Sender, class... _Env>
    struct __customized_algo
    {
      using __t = void;
    };

    template <class _Sender, class _Env>
      requires(!__same_as<__facade_sender_t<_Sender>, void>)
           && __retagging_domain<
                __call_result_t<get_completion_domain_t<>, env_of_t<_Sender>, _Env const &>>
           && __callable<transform_sender_t, __decay_t<_Sender>, _Env const &>
    struct __customized_algo<_Sender, _Env>
    {
      using __t = __retag<
        __facade_sender_t<_Sender>,
        __facade_sender_t<transform_sender_result_t<__decay_t<_Sender>, _Env const &>>>::__t;
    };

    template <class _Sender, class... _Env>
    using __customized_algo_t = __customized_algo<_Sender, _Env...>::__t;

    // Asks the attributes of the child or nested operation keyed by _Key a
    // query and returns the answer. The query is called as
    // __query(attrs, __env_for(_Key(), __sndr, __env)...).
    //
    // (The attributes are not returned because they can refer to the nested
    // sender, which can be a temporary: it and the attributes live until the
    // end of the call.)
    //
    // A child's attributes are those of the child, as its domain customizes it
    // if that is a re-tagging.
    template <class _Algo, class _Query, std::size_t _Idx, class _Sender, class... _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __query_nested_attrs_of(_Query         __query,
                                           __child<_Idx>  __key,
                                           _Sender const &__sndr,
                                           _Env const &...__env) noexcept
    {
      using __child_t = __nth_child_of_t<_Sender const &, _Idx>;
      using __algo2_t =
        __customized_algo_t<__child_t,
                            __facade::__env_t<_Algo, __child<_Idx>, _Sender, _Env const &>...>;
      if constexpr (!__same_as<__algo2_t, void>)
      {
        using __base_t = __facade_sender_t<__child_t>;
        return __query(__attrs<__algo2_t, __base_t>{__facade::__get_child<_Idx>(__sndr)},
                       _Algo::__env_for(__key, __sndr, __env)...);
      }
      else
      {
        return __query(STDEXEC::get_env(__facade::__get_child<_Idx>(__sndr)),
                       _Algo::__env_for(__key, __sndr, __env)...);
      }
    }

    // A nested operation's attributes are those of the sender that the
    // algorithm's __nested_sender hook returns.
    template <class _Algo, class _Query, class _Key, class _Sender, class... _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __query_nested_attrs_of(_Query         __query,
                                           _Key           __key,
                                           _Sender const &__sndr,
                                           _Env const &...__env) noexcept
    {
      return __query(STDEXEC::get_env(_Algo::__nested_sender(__key, __sndr, __env...)),
                     _Algo::__env_for(__key, __sndr, __env)...);
    }

    // A query that answers with the type of the attributes that it is asked
    struct __attrs_type_query
    {
      template <class _Attrs, class... _QEnv>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr auto
      operator()(_Attrs const &, _QEnv const &...) const noexcept -> __mtype<__decay_t<_Attrs>>
      {
        return {};
      }
    };

    // The type of the attributes of the child or nested operation keyed by _Key
    template <class _Algo, class _Key, class _Sender, class... _Env>
    using __nested_attrs_t =
      decltype(__facade::__query_nested_attrs_of<_Algo>(__attrs_type_query(),
                                                        _Key(),
                                                        __declval<_Sender const &>(),
                                                        __declval<_Env const &>()...))::__t;

    // Scheduler expressions, evaluated when the attributes are queried
    struct __start_scheduler
    {
      template <class _Algo, class _Sender, class _Env>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __eval(_Sender const &, _Env const &__env) noexcept
      {
        return STDEXEC::get_start_scheduler(__env);
      }
    };

    template <class _Key, class _Tag>
    struct __completion_scheduler_of
    {
      template <class _Algo, class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __eval(_Sender const &__sndr, _Env const &...__env) noexcept
      {
        return __facade::__query_nested_attrs_of<_Algo>(STDEXEC::get_completion_scheduler<_Tag>,
                                                        _Key(),
                                                        __sndr,
                                                        __env...);
      }
    };

    // Attributes that report the same completion scheduler for every kind of completion that
    // they report one for can say so, with a static data member:
    //
    //   static constexpr bool __one_completion_scheduler = true;
    //
    // (A schedule sender's attributes, which report the scheduler on which its operation
    // completes, however it completes, can.) Only the type of the attributes says so, so that
    // attributes that join them with others, which may report other schedulers for some
    // kinds of completion, do not.
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Attrs>
    concept __reports_one_completion_scheduler = requires {
      requires bool(_Attrs::__one_completion_scheduler);
    };

    // Where the _Tag completions of a sender with the attributes _Attrs get their completion
    // scheduler from, in the environment _Env: the scheduler expression that its
    // get_completion_scheduler<_Tag> query evaluates, if the sender is a facade sender (see
    // __attrs::__sched_place_t); the attributes, if they report one completion scheduler
    // and report one for _Tag; and otherwise void. Completions that get their scheduler from
    // the same place get the same scheduler.
    template <class _Attrs, class _Tag, class... _Env>
    struct __sched_place_of
    {
      using __t = void;
    };

    template <class _Algo, class _Sender, class _Tag, class... _Env>
    struct __sched_place_of<__attrs<_Algo, _Sender>, _Tag, _Env...>
    {
      using __t = __attrs<_Algo, _Sender>::template __sched_place_t<_Tag, __decay_t<_Env>...>;
    };

    template <class _Attrs, class _Tag, class... _Env>
      requires __reports_one_completion_scheduler<_Attrs>
            && __callable<typename get_completion_scheduler_t<_Tag>::__read_query_t,
                          _Attrs const &,
                          _Env...>
    struct __sched_place_of<_Attrs, _Tag, _Env...>
    {
      using __t = _Attrs;
    };

    template <class _Ctx, class _Src, class... _QEnv>
    struct __resolve;

    template <class _Ctx, class... _QEnv>
    struct __resolve<_Ctx, __from_start, _QEnv...>
    {
      static constexpr __behavior_t __behavior = __behavior_t::__inline_completion;
      static constexpr bool         __at_start = true;

      static constexpr bool __has_start_sched = sizeof...(_QEnv) == 1
                                             && __callable<get_start_scheduler_t, _QEnv const &...>;

      // Agrees with the start scheduler, if there is one (see __check_domain).
      static consteval auto __get_domain() noexcept
      {
        if constexpr (__has_start_sched)
        {
          using __sch_t = __call_result_t<get_start_scheduler_t, _QEnv const &...>;
          return __mtype<
            __call_result_t<get_completion_domain_t<set_value_t>, __sch_t, _QEnv const &...>>();
        }
        else if constexpr (sizeof...(_QEnv) == 1 && __callable<get_domain_t, _QEnv const &...>)
          return __mtype<__call_result_t<get_domain_t, _QEnv const &...>>();
        else if constexpr (sizeof...(_QEnv) == 1)
          return __mtype<default_domain>();
        else
          return __mtype<void>();
      }

      static consteval auto __get_sched() noexcept
      {
        if constexpr (__has_start_sched)
          return __mtype<__start_scheduler>();
        else
          return __mtype<void>();
      }

      using __domain_t = decltype(__get_domain())::__t;
      using __sched_t  = decltype(__get_sched())::__t;
    };

    template <class _Ctx, class _Key, class _Tag, class _Src, class... _QEnv>
    struct __resolve<_Ctx, __via<_Key, _Tag, _Src>, _QEnv...>
    {
      using __algo_t = _Ctx::__algo_t;
      using __sndr_t = _Ctx::__sndr_t;
      using __up_t   = __resolve<_Ctx, _Src, _QEnv...>;
      // A nested sender that is created at run time has only the attributes of its type.
      using __attrs_t = __if_c<__type_only_v<__algo_t, __sndr_t, _Key, _QEnv...>,
                               env_of_t<typename _Ctx::template __nested_sender_t<_Key>>,
                               __nested_attrs_t<__algo_t, _Key, __decay_t<__sndr_t>, _QEnv...>>;

      // (The nested operation's environment is computed from _QEnv, as the walk computes it
      // and as connect does, not from _QEnv const &. An algorithm that joins the environment
      // with another one, as starts_on does, gives a reference a different type, and the
      // nested sender would be walked again in that environment.)
      using __own_behavior_t =
        __call_result_t<__get_completion_behavior_t<_Tag>,
                        __attrs_t const &,
                        __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>;
      static constexpr bool __affine = __completion_behavior::__is_affine(__own_behavior_t());
      static constexpr __behavior_t __behavior = __facade::__seq(__up_t::__behavior,
                                                                 __own_behavior_t::value);

      static constexpr bool __has_own_domain =
        __callable<typename get_completion_domain_t<_Tag>::__read_query_t,
                   __attrs_t const &,
                   __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>;
      static constexpr bool __has_own_sched =
        __callable<typename get_completion_scheduler_t<_Tag>::__read_query_t,
                   __attrs_t const &,
                   __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>;

      // A nested sender created at run time cannot be asked for its scheduler.
      static constexpr bool __type_only = __type_only_v<__algo_t, __sndr_t, _Key, _QEnv...>;
      static constexpr bool __own_sched = __has_own_sched && !__type_only;

      static constexpr bool __has_domain =
        __callable<get_completion_domain_t<_Tag>,
                   __attrs_t const &,
                   __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>;

      // The nested operation's dispatch domain: the domain in which its customizations are
      // found, which is the domain that implements it
      static constexpr bool __has_dispatch_domain =
        sizeof...(_QEnv) == 1
        && __callable<get_completion_domain_t<>,
                      __attrs_t const &,
                      __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>;

      // If the nested operation completes where it started, it completes on the scheduler
      // on which it was started (at _Src), when that is known. Then its scheduler and domain
      // are those of _Src. (So completions that started in the same place agree, even when
      // they come from different operations.)
      static constexpr bool __at_src = __affine && !__same_as<typename __up_t::__sched_t, void>;

      // Does the nested operation complete where the operation started?
      static constexpr bool __at_start = __affine && __up_t::__at_start;

      // Does the environment of the nested operation say where it starts? (An algorithm must
      // not give a nested operation the receiver's start scheduler if it does not start it
      // there.)
      static constexpr bool __env_says_where =
        sizeof...(_QEnv) != 0
        && (__callable<get_start_scheduler_t, __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>>
            && ...);

      // Otherwise, it completes where its own scheduler says, if it has one; or, if it
      // completes where it started, where it was started. But an operation that completes
      // where it starts, in an environment that does not say where, can name a scheduler
      // only relative to wherever it started: inline_scheduler names itself, which the one
      // who asks takes to mean its own start scheduler. That is true only of an operation
      // that was started where the operation started. If it was started somewhere else,
      // nothing says where it completes.
      static constexpr bool __believe_own_sched = __own_sched
                                               && (!__affine || __env_says_where
                                                   || __up_t::__at_start);

      static consteval auto __get_domain() noexcept
      {
        if constexpr (__at_src)
          return __mtype<typename __up_t::__domain_t>();
        else if constexpr (__believe_own_sched && __has_domain)
          return __mtype<__call_result_t<get_completion_domain_t<_Tag>,
                                         __attrs_t const &,
                                         __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>>();
        else if constexpr (__affine)
          return __mtype<typename __up_t::__domain_t>();
        else if constexpr ((__has_own_domain || __has_own_sched) && __has_domain)
          return __mtype<__call_result_t<get_completion_domain_t<_Tag>,
                                         __attrs_t const &,
                                         __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>>();
        // Otherwise, nothing says where the nested operation completes this way. It completes
        // as the domain that implements it completes it, which can be in ways that its
        // sender's attributes do not mention. (A CUDA stream operation adds error completions,
        // for example, which happen on the stream.) So it completes in that domain.
        else if constexpr (__has_dispatch_domain)
          return __mtype<__call_result_t<get_completion_domain_t<>,
                                         __attrs_t const &,
                                         __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>>();
        else if constexpr (sizeof...(_QEnv) == 1)
          return __mtype<default_domain>();
        else
          return __mtype<void>();
      }

      // Where the nested operation's _Tag2 completions get their scheduler from (see
      // __sched_place_of)
      template <class _Tag2>
      using __sched_place_t =
        __sched_place_of<__attrs_t,
                         _Tag2,
                         __facade::__env_t<__algo_t, _Key, __sndr_t, _QEnv>...>::__t;

      // The first of the nested operation's kinds of completion whose completions get their
      // scheduler from the same place as its _Tag completions do. Their scheduler names the
      // scheduler of its _Tag completions, so that completions of different kinds that the
      // nested operation completes on the same scheduler are seen to complete on the same
      // scheduler. (The value and error completions of then(schedule(sch), fn) do, for
      // example.)
      static consteval auto __get_sched_tag() noexcept
      {
        if constexpr (__same_as<_Tag, set_value_t>)
          return __mtype<_Tag>();
        else if constexpr (__same_as<__sched_place_t<_Tag>, void>)
          return __mtype<_Tag>();
        else if constexpr (__same_as<__sched_place_t<_Tag>, __sched_place_t<set_value_t>>)
          return __mtype<set_value_t>();
        else if constexpr (__same_as<_Tag, set_stopped_t>
                           && __same_as<__sched_place_t<_Tag>, __sched_place_t<set_error_t>>)
          return __mtype<set_error_t>();
        else
          return __mtype<_Tag>();
      }

      static consteval auto __get_sched() noexcept
      {
        if constexpr (__at_src)
          return __mtype<typename __up_t::__sched_t>();
        else if constexpr (__believe_own_sched)
          return __mtype<
            __completion_scheduler_of<_Key, typename decltype(__get_sched_tag())::__t>>();
        else
          return __mtype<void>();
      }

      using __domain_t = decltype(__get_domain())::__t;
      using __sched_t  = decltype(__get_sched())::__t;
    };
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
