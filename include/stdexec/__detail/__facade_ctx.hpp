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
#  include "__facade_receiver.hpp"
#  include "__get_completion_signatures.hpp"
#  include "__receivers.hpp"
#  include "__schedulers.hpp"
#  include "__sender_concepts.hpp"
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
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Sender>
    struct __attrs;

    ////////////////////////////////////////////////////////////////////////////////////////
    // Customizations of facade senders

    // The facade sender that a sender is (it may be of a type derived from
    // one), or none
    template <class _Tag, class _Data, class... _Child>
    consteval auto __facade_sender_of(__sender<_Tag, _Data, _Child...> const *) noexcept
      -> __mtype<__sender<_Tag, _Data, _Child...>>
    {
      return {};
    }

    consteval auto __facade_sender_of(void const *) noexcept -> __mtype<void>
    {
      return {};
    }

    template <class _Sender>
    consteval auto __facade_sender() noexcept
    {
      return __facade::__facade_sender_of(static_cast<__decay_t<_Sender> const *>(nullptr));
    }

    // (That sender's type, or void, for code that takes facade senders apart.)
    template <class _Sender>
    using __facade_sender_t = decltype(__facade::__facade_sender<_Sender>())::__t;

    // A domain may customize a facade sender by giving its data and children to
    // another facade algorithm (that is, by transforming __sender<Tag, Data,
    // Child...> into __sender<Tag2, Data, Child...>). Then the sender's
    // operation is that algorithm's, and so are its completions and attributes.
    // And because the parts are the same, the attributes can be computed from
    // the sender as it is, without transforming it.
    //
    // The algorithm of a sender that is transformed into another, if that
    // re-tags it, or none
    template <class _Sender, class _Transformed>
    consteval auto
    __retagged_algo(__mtype<_Sender>, __mtype<_Transformed>) noexcept -> __mtype<void>
    {
      return {};
    }

    template <class _Tag, class _Tag2, class _Data, class... _Child>
    consteval auto __retagged_algo(__mtype<__sender<_Tag, _Data, _Child...>>,
                                   __mtype<__sender<_Tag2, _Data, _Child...>>) noexcept
    {
      if constexpr (__same_as<_Tag, _Tag2>)
        return __mtype<void>();
      else
        return __mtype<__algorithm<_Tag2>>();
    }

    // A domain that customizes facade algorithms by re-tagging their senders
    // says so, with a member `static constexpr bool __retags_facade_senders =
    // true;`. Then the facade sees through its customizations: in an
    // environment in which such a domain customizes a sender by re-tagging it,
    // the sender's completion attributes are the re-tagged sender's (see
    // __attrs), as are its completion signatures (which
    // get_completion_signatures computes for the customized sender). Seeing
    // through a customization means asking the domain how it would customize
    // the sender, so the facade asks only the domains that say they re-tag: a
    // domain that decides how to customize a sender by asking the sender for
    // its own attributes (as task_scheduler_domain does for bulk) would be
    // asked again. And asking every domain would cost every attribute query a
    // transformation.
    template <class _Domain>
    concept __retagging_domain = requires { requires bool(_Domain::__retags_facade_senders); };

    template <class _Domain>
    consteval auto __retags(__mtype<_Domain>) noexcept -> bool
    {
      return __retagging_domain<_Domain>;
    }

    // The algorithm of the sender as the domain customizes it in the
    // environment, if that is a re-tagging by a domain that says it re-tags;
    // otherwise none
    template <class _Sender, class... _Env>
    consteval auto __customized_algo() noexcept
    {
      if constexpr (sizeof...(_Env) != 1)
        return __mtype<void>();  // NOLINT(bugprone-branch-clone)
      else if constexpr (!__facade::__known(__facade::__facade_sender<_Sender>()))
        return __mtype<void>();
      else if constexpr (!requires {
                           requires __retagging_domain<__call_result_t<get_completion_domain_t<>,
                                                                       env_of_t<_Sender>,
                                                                       _Env const &...>>;
                         })
        return __mtype<void>();
      else if constexpr (!__callable<transform_sender_t, __decay_t<_Sender>, _Env const &...>)
        return __mtype<void>();
      else
        return __facade::__retagged_algo(
          __facade::__facade_sender<_Sender>(),
          __facade::__facade_sender<
            __call_result_t<transform_sender_t, __decay_t<_Sender>, _Env const &...>>());
    }

    template <class _Sender, class... _Env>
    using __customized_algo_t = decltype(__facade::__customized_algo<_Sender, _Env...>())::__t;

    ////////////////////////////////////////////////////////////////////////////////////////
    // The attributes of an algorithm's child and nested operations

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

    // Scheduler expressions: the types that name a completion scheduler. They
    // are evaluated when the attributes are queried.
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

    // Attributes that report the same completion scheduler for every kind of
    // completion that they report one for can say so, with a static data
    // member:
    //
    //   static constexpr bool __one_completion_scheduler = true;
    //
    // (A schedule sender's attributes, which report the scheduler on which its
    // operation completes, however it completes, can.) Only the type of the
    // attributes says so, so that attributes that join them with others, which
    // may report other schedulers for some kinds of completion, do not.
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Attrs>
    concept __reports_one_completion_scheduler = requires {
      requires bool(_Attrs::__one_completion_scheduler);
    };

    // Where the _Tag completions of a sender with the attributes _Attrs get
    // their completion scheduler from, in the environment _Env: the scheduler
    // expression that its get_completion_scheduler<_Tag> query evaluates, if
    // the sender is a facade sender (see __attrs::__scheduler); the attributes,
    // if they report one completion scheduler and report one for _Tag; and
    // otherwise none. Completions that get their scheduler from the same place
    // get the same scheduler.
    template <class _Attrs, class _Tag, class... _Env>
    consteval auto __sched_place_of(__mtype<_Attrs>, _Tag, __mtype<_Env>...) noexcept
    {
      if constexpr (!__reports_one_completion_scheduler<_Attrs>)
        return __mtype<void>();  // NOLINT(bugprone-branch-clone)
      else if constexpr (__callable<typename get_completion_scheduler_t<_Tag>::__read_query_t,
                                    _Attrs const &,
                                    _Env...>)
        return __mtype<_Attrs>();
      else
        return __mtype<void>();
    }

    template <class _Algo, class _Sender, class _Tag, class... _Env>
    consteval auto
    __sched_place_of(__mtype<__attrs<_Algo, _Sender>>, _Tag, __mtype<_Env>...) noexcept
    {
      return __attrs<_Algo, _Sender>::template __scheduler<_Tag, __decay_t<_Env>...>();
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // The context of a walk

    // The receiver archetype of a walk that has no environment. Its environment
    // is env<>, but __completions_of_t recognizes it, and asks for completions
    // without one.
    STDEXEC_MODULE_EXPORT_AUTHORING
    struct __no_env_receiver : __receiver_archetype_base
    {
      STDEXEC_ATTRIBUTE(nodiscard, host, device) constexpr auto get_env() const noexcept -> env<>
      {
        return {};
      }
    };

    // The receiver archetype of a walk: one that has the walk's environment, if
    // it has one
    consteval auto __walk_receiver() noexcept -> __mtype<__no_env_receiver>
    {
      return {};
    }

    template <class _Env>
    consteval auto __walk_receiver(__mtype<_Env>) noexcept -> __mtype<__receiver_archetype<_Env>>
    {
      return {};
    }

    // The context of a walk: an algorithm, a sender of that algorithm, and the
    // environment of the receiver that the sender is connected to, if there is
    // one. Its functions say, as values, what the walk and the attributes need
    // to know about the three: what the environment says about where the
    // operation starts; and the senders, completions and attributes of the
    // children and nested operations (which are named by their keys).
    template <class _Algo, class _Sender, class... _Env>
    struct __ctx
    {
      using __algo_t = _Algo;
      using __sndr_t = _Sender;
      using __rcvr_t = decltype(__facade::__walk_receiver(__mtype<_Env>()...))::__t;

      //////////////////////////////////////////////////////////////////////////////////////
      // The environment

      static consteval auto __has_env() noexcept -> bool
      {
        return sizeof...(_Env) == 1;
      }

      // Does the environment say on which scheduler the operation starts?
      static consteval auto __has_start_scheduler() noexcept -> bool
      {
        return sizeof...(_Env) == 1 && __callable<get_start_scheduler_t, _Env const &...>;
      }

      // The domain in which the operation starts. It agrees with the start
      // scheduler, if there is one (see __check_domain).
      static consteval auto __start_domain() noexcept
      {
        if constexpr (__has_start_scheduler())
        {
          using __sch_t = __call_result_t<get_start_scheduler_t, _Env const &...>;
          return __mtype<
            __call_result_t<get_completion_domain_t<set_value_t>, __sch_t, _Env const &...>>();
        }
        else if constexpr (sizeof...(_Env) == 1 && __callable<get_domain_t, _Env const &...>)
          return __mtype<__call_result_t<get_domain_t, _Env const &...>>();
        else if constexpr (sizeof...(_Env) == 1)
          return __mtype<default_domain>();
        else
          return __mtype<void>();
      }

      //////////////////////////////////////////////////////////////////////////////////////
      // The senders of the children and nested operations

      // The type of the sender of the child or nested operation keyed by a key.
      // A child's is the child. For a key of its own, the algorithm says what
      // the sender is with a hook, __nested_sender(key, sndr, env...). It is
      // used for its type, and by the attributes for its own attributes. (A
      // nested sender that is created at run time is returned as an __mtype.)
      template <std::size_t _Idx>
      static consteval auto __nested_sender(__child<_Idx>) noexcept
      {
        return __mtype<__nth_child_of_t<_Sender, _Idx>>();
      }

      template <class _Key>
      static consteval auto __nested_sender(_Key) noexcept
      {
        return __mtype<typename __unwrap_type<
          decltype(_Algo::__nested_sender(_Key(),
                                          __declval<__cref_t<_Sender>>(),
                                          __declval<__cref_t<_Env>>()...))>::__t>();
      }

      template <class _Key>
      using __nested_sender_t = decltype(__nested_sender(_Key()))::__t;

      // Is the nested sender keyed by a key known only by its type (because it
      // is created at run time), or can attribute queries inspect it?
      template <std::size_t _Idx>
      static consteval auto __type_only(__child<_Idx>) noexcept -> bool
      {
        return false;
      }

      template <class _Key>
      static consteval auto __type_only(_Key) noexcept -> bool
      {
        return __is_instance_of<decltype(_Algo::__nested_sender(_Key(),
                                                                __declval<__cref_t<_Sender>>(),
                                                                __declval<__cref_t<_Env>>()...)),
                                __mtype>;
      }

      // The completions of a nested sender. It is asked for them in its
      // environment, or in none if there is none, so that a dependent child
      // makes the walk dependent. (If the nested sender is ill-typed, this
      // throws its error, or returns it.)
      template <class _Key>
      static consteval auto __nested_completions(_Key)
      {
        return STDEXEC::get_completion_signatures<
          __nested_sender_t<_Key>,
          __facade::__env_t<_Algo, _Key, _Sender, _Env>...>();
      }

      template <class _Key>
      static consteval auto __nested_ok(_Key) noexcept -> bool
      {
        return sender_in<__nested_sender_t<_Key>, __facade::__env_t<_Algo, _Key, _Sender, _Env>...>;
      }

      // Can the nested operation complete this way?
      template <class _Key, class _Tag>
      static consteval auto __sends(_Key, _Tag) noexcept -> bool
      {
        return STDEXEC::__sends<_Tag,
                                __nested_sender_t<_Key>,
                                __facade::__env_t<_Algo, _Key, _Sender, _Env>...>;
      }

      // Do the algorithm's own completions depend on an environment, and there
      // is none?
      static consteval auto __dependent() noexcept -> bool
      {
        return sizeof...(_Env) == 0 && _Algo::template __depends_on_env<__decay_t<_Sender>>;
      }

      //////////////////////////////////////////////////////////////////////////////////////
      // The attributes of the children and nested operations

      // The type of the attributes of the child or nested operation keyed by a
      // key. (A nested sender that is created at run time has only the
      // attributes of its type.)
      template <class _Key>
      static consteval auto __nested_attrs(_Key) noexcept
      {
        if constexpr (__type_only(_Key()))
          return __mtype<env_of_t<__nested_sender_t<_Key>>>();
        else
          return __mtype<__facade::__nested_attrs_t<_Algo, _Key, __decay_t<_Sender>, _Env...>>();
      }

      template <class _Key>
      using __nested_attrs_t = decltype(__nested_attrs(_Key()))::__t;

      // Do those attributes answer a query (a function object that takes the
      // attributes and an environment), in the environment that the algorithm
      // gives the operation?
      //
      // (That environment is computed from _Env, as the walk computes it and as
      // connect does, not from _Env const &. An algorithm that joins the
      // environment with another one, as starts_on does, gives a reference a
      // different type, and the nested sender would be walked again in that
      // environment.)
      template <class _Key, class _Query>
      static consteval auto __answers(_Key, _Query) noexcept -> bool
      {
        return __callable<_Query,
                          __nested_attrs_t<_Key> const &,
                          __facade::__env_t<_Algo, _Key, _Sender, _Env>...>;
      }

      // The type of the answer
      template <class _Key, class _Query>
      static consteval auto __answer(_Key, _Query) noexcept
      {
        return __mtype<__call_result_t<_Query,
                                       __nested_attrs_t<_Key> const &,
                                       __facade::__env_t<_Algo, _Key, _Sender, _Env>...>>();
      }

      // How the nested operation's _Tag completions happen, relative to its
      // start
      template <class _Key, class _Tag>
      static consteval auto __behavior(_Key, _Tag) noexcept -> __behavior_t
      {
        return __call_result_t<__get_completion_behavior_t<_Tag>,
                               __nested_attrs_t<_Key> const &,
                               __facade::__env_t<_Algo, _Key, _Sender, _Env>...>::value;
      }

      // Do the nested operation's attributes say on which scheduler they
      // happen?
      template <class _Key, class _Tag>
      static consteval auto __names_scheduler(_Key, _Tag) noexcept -> bool
      {
        return __callable<typename get_completion_scheduler_t<_Tag>::__read_query_t,
                          __nested_attrs_t<_Key> const &,
                          __facade::__env_t<_Algo, _Key, _Sender, _Env>...>;
      }

      // Do they say in which domain?
      template <class _Key, class _Tag>
      static consteval auto __names_domain(_Key, _Tag) noexcept -> bool
      {
        return __callable<typename get_completion_domain_t<_Tag>::__read_query_t,
                          __nested_attrs_t<_Key> const &,
                          __facade::__env_t<_Algo, _Key, _Sender, _Env>...>;
      }

      // Does the environment of the nested operation say where it starts? (An
      // algorithm must not give a nested operation the receiver's start
      // scheduler if it does not start it there.)
      template <class _Key>
      static consteval auto __env_says_where(_Key) noexcept -> bool
      {
        return sizeof...(_Env) != 0
            && (__callable<get_start_scheduler_t, __facade::__env_t<_Algo, _Key, _Sender, _Env>>
                && ...);
      }

      // Where the nested operation's _Tag completions get their scheduler from
      // (see __sched_place_of)
      template <class _Key, class _Tag>
      static consteval auto __sched_place(_Key, _Tag) noexcept
      {
        return __facade::__sched_place_of(
          __nested_attrs(_Key()),
          _Tag(),
          __mtype<__facade::__env_t<_Algo, _Key, _Sender, _Env>>()...);
      }
    };

    // The completion signatures of the child or nested operation keyed by _Key
    // of a sender connected to a receiver of type _Receiver, as the walk sees
    // them. An algorithm whose operation state depends on them must use this,
    // so that its state agrees with the walk even when the walk has no
    // environment.
    //
    // (This is a class template, not an alias or a function, because an
    // algorithm names the type many times: a class is instantiated once, and
    // an alias is substituted again wherever it is named.)
    template <class _Algo, class _Key, class _Sender, class _Receiver>
    struct __completions_of
    {
      using __env_t = env_of_t<_Receiver>;
      using __t     = __completion_signatures_of_t<
            typename __ctx<_Algo, _Sender, __env_t>::template __nested_sender_t<_Key>,
            __facade::__env_t<_Algo, _Key, _Sender, __env_t>>;
    };

    template <class _Algo, class _Key, class _Sender>
    struct __completions_of<_Algo, _Key, _Sender, __no_env_receiver>
    {
      using __t = __completion_signatures_of_t<
        typename __ctx<_Algo, _Sender>::template __nested_sender_t<_Key>>;
    };

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Key, class _Sender, class _Receiver>
    using __completions_of_t = __completions_of<_Algo, _Key, _Sender, _Receiver>::__t;
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
