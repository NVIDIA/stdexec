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
#  include "__meta.hpp"
#  include "__query.hpp"
#  include "__schedulers.hpp"
#  include "__sender_concepts.hpp"
#  include "__type_traits.hpp"
#  include "__typeinfo.hpp"
#  include "__utility.hpp"

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    ////////////////////////////////////////////////////////////////////////////////////////
    // The attributes of an operation that schedules onto a scheduler. Where the
    // operation completes is reported by the scheduler (a scheduler is the
    // completion scheduler of its schedule sender), and how it completes by the
    // schedule sender. _Scheduler may be a reference type.
    template <class _Scheduler>
    struct __schedule_attrs
    {
      using __scheduler_t = __decay_t<_Scheduler>;

      template <class _Tag, class... _Env>
        requires __callable<get_completion_scheduler_t<_Tag>, __scheduler_t const &, _Env const &...>
      [[nodiscard]] STDEXEC_ATTRIBUTE(host, device) constexpr auto query(
        get_completion_scheduler_t<_Tag>,
        _Env const &...__env) const noexcept
      {
        return STDEXEC::get_completion_scheduler<_Tag>(__sch_, __env...);
      }

      template <class _Tag, class... _Env>
        requires __callable<get_completion_domain_t<_Tag>, __scheduler_t const &, _Env const &...>
      [[nodiscard]] STDEXEC_ATTRIBUTE(host,
                                      device) constexpr auto query(get_completion_domain_t<_Tag>,
                                                                   _Env const &...) const noexcept
        -> __call_result_t<get_completion_domain_t<_Tag>, __scheduler_t const &, _Env const &...>
      {
        return {};
      }

      template <class _Tag, class... _Env>
      [[nodiscard]] STDEXEC_ATTRIBUTE(host, device) constexpr auto query(
        __get_completion_behavior_t<_Tag>,
        _Env const &...) const noexcept
      {
        return STDEXEC::__get_completion_behavior<_Tag,
                                                  schedule_result_t<__scheduler_t const &>,
                                                  _Env...>();
      }

      _Scheduler __sch_;
    };

    // A nested operation that schedules onto a scheduler, for an algorithm's
    // __nested_sender hook. Its sender is schedule(sch), and its attributes are
    // the ones above, which know better where the operation completes than the
    // schedule sender's do. _Scheduler may be a reference type.
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Scheduler>
    struct __schedule_op
    {
      [[nodiscard]]
      STDEXEC_ATTRIBUTE(always_inline, host, device) constexpr auto get_env() const noexcept
        -> __schedule_attrs<_Scheduler>
      {
        return {__sch_};
      }

      _Scheduler __sch_;
    };

    // (The type that it names is the schedule sender's: see __unwrap_type.)
    template <class _Scheduler>
    struct __unwrap_type<__schedule_op<_Scheduler>>
    {
      using __t = schedule_result_t<_Scheduler>;
    };

    ////////////////////////////////////////////////////////////////////////////////////////
    // The environment of an operation that is started when another completes
    //
    // Such an operation starts where its predecessor completed, and its
    // environment says so: it is what is known about where the predecessor
    // completed (the secondary environment), joined with the environment of the
    // receiver. An algorithm makes the secondary environment with __mk_env2_t,
    // and keeps it in its state, so that its two environment hooks build the
    // same environment from the same parts:
    //
    //   __env_for(key, sndr, env):
    //     __mk_env2_t<Tags...>()(pred, env).__join(static_cast<Env&&>(env))
    //   __get_env(key, state):
    //     state.__env2_.__join(get_env(state.__rcvr_))

    // A secondary environment. _Where says where the predecessor completed: its
    // completion scheduler, or only its completion domain, or nothing. _AtStart
    // says whether that is where the predecessor started.
    template <class _Where, bool _AtStart>
    struct __env2
    {
      // The environment of the operation, given the environment of the
      // receiver. Unless the predecessor completes where it starts, the
      // receiver's start scheduler and domain are not the operation's, so they
      // are hidden. (Otherwise, after a predecessor that does not say where it
      // completes, a sender that completes where it starts would claim to
      // complete where the whole operation started.)
      template <class _Env>
      STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
      constexpr auto __join(_Env &&__env) const noexcept
      {
        if constexpr (_AtStart)
          return __env::__join(_Where(__where_), static_cast<_Env &&>(__env));
        else
          return __env::__join(_Where(__where_), __hide_scheduler{static_cast<_Env &&>(__env)});
      }

      _Where __where_;
    };

    // The completion tag _Tag, in a list, unless the predecessor never
    // completes that way in the environment
    template <class _Pred, class _Env, class _Tag>
    consteval auto __tag_if_sent(_Tag) noexcept
    {
      if constexpr (__never_sends<_Tag, _Pred, _Env>)
        return __list<>();
      else
        return __list<_Tag>();
    }

    // The first of the completion tags in a list, if completions of those
    // kinds all get their completion scheduler from one place (see
    // __sched_place_of), and so all complete on the scheduler that any one of
    // them reports. Otherwise, none.
    template <class _Attrs, class _Env>
    consteval auto __one_sched_tag(__list<>) noexcept -> __mtype<void>
    {
      return {};
    }

    template <class _Attrs, class _Env, class _Tag, class... _Tags>
    consteval auto __one_sched_tag(__list<_Tag, _Tags...>) noexcept
    {
      if constexpr (!__facade::__known(
                      __facade::__sched_place_of(__mtype<_Attrs>(), _Tag(), __mtype<_Env>())))
        return __mtype<void>();  // NOLINT(bugprone-branch-clone)
      else if constexpr ((__facade::__same(
                            __facade::__sched_place_of(__mtype<_Attrs>(), _Tag(), __mtype<_Env>()),
                            __facade::__sched_place_of(__mtype<_Attrs>(), _Tags(), __mtype<_Env>()))
                          && ...))
        return __mtype<_Tag>();
      else
        return __mtype<void>();
    }

    // That tag, for the kinds of completion among _Tags that the predecessor
    // sends in the environment
    template <class _Pred, class _Env, class... _Tags>
    consteval auto __one_sched_tag_of() noexcept
    {
      return __facade::__one_sched_tag<__decay_t<env_of_t<_Pred>>, _Env>(
        __facade::__concat(__facade::__tag_if_sent<_Pred, _Env>(_Tags())...));
    }

    template <class _Pred, class _Env, class... _Tags>
    using __one_sched_tag_t = decltype(__facade::__one_sched_tag_of<_Pred, _Env, _Tags...>())::__t;

    // Makes the secondary environment of an operation that is started when the
    // predecessor completes in one of the ways _Tags: for let_value, with a
    // value; for finally, in any way. Where the predecessor completes is:
    //
    //   * the scheduler on which it completes, if its _Tags completions all get
    //     their scheduler from one place;
    //   * or else what __mk_secondary_env_t says: its completion scheduler if
    //     it completes in only one of the ways _Tags, or else the domain in
    //     which it completes;
    //   * or nothing, if the predecessor does not type-check in the
    //     environment. (Such a sender cannot be connected, but the facade still
    //     computes its attributes, and its state type when the walk has no
    //     environment.)
    //
    // All of this is asked in one environment: the receiver's, forwarded, which
    // is the one that __mk_secondary_env_t asks in.
    template <class... _Tags>
    struct __mk_env2_t
    {
      template <class _Pred, class _Env>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto operator()(_Pred const &__pred, _Env const &__env) const noexcept
      {
        using __env_t = __fwd_env_t<_Env const &>;
        // (__mk_secondary_env_t asks whether the predecessor type-checks with
        // the decayed type.)
        if constexpr (!sender_in<_Pred, __decay_t<__env_t>>)
        {
          return __env2<env<>, false>{};
        }
        else
        {
          constexpr bool __at_start = (__stays_put_for<_Tags, _Pred, __env_t> && ...);
          if constexpr (__not_same_as<__one_sched_tag_t<_Pred, __env_t, _Tags...>, void>)
          {
            using __tag_t = __one_sched_tag_t<_Pred, __env_t, _Tags...>;
            auto __where  = STDEXEC::__mk_sch_env(
              get_completion_scheduler<__tag_t>(get_env(__pred), __fwd_env(__env)),
              __fwd_env(__env));
            return __env2<decltype(__where), __at_start>{
              static_cast<decltype(__where) &&>(__where)};
          }
          else
          {
            auto __where = __mk_secondary_env_t<_Tags...>()(__pred, __fwd_env(__env));
            return __env2<decltype(__where), __at_start>{
              static_cast<decltype(__where) &&>(__where)};
          }
        }
      }
    };

    ////////////////////////////////////////////////////////////////////////////////////////
    // The environment of an operation that is started when another completes
    // with one signature
    //
    // The predecessor's completions of one kind can happen in several places.
    // (The errors of then(sndr, fn) are those of sndr, and the exception that
    // fn threw where sndr completed with a value.) Then nothing says where an
    // operation starts that is started when the predecessor completes that
    // way, and __mk_env2_t<_Tag> names no scheduler. But an algorithm that
    // starts a different operation for each list of results, as let_value
    // does, knows more about each of them: it is started by the completions
    // with one signature, which may all happen in one place.

    // Attributes that answer get_completion_scheduler<_Tag> with the scheduler
    // of the completions whose signature, once their arguments are decayed, is
    // _Tag(_Ts...). (See __get_completion_scheduler_for_t.) They are asked with
    // get_completion_scheduler<_Tag>, so that the scheduler is resolved as any
    // other completion scheduler is.
    template <class _Attrs, class _Tag, class... _Ts>
    struct __sig_attrs
    {
      template <class... _Env>
        requires __queryable_with<_Attrs,
                                  __get_completion_scheduler_for_t<_Tag, _Ts...>,
                                  _Env const &...>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto query(get_completion_scheduler_t<_Tag>, _Env const &...__env) const noexcept
      {
        return __attrs_.query(__get_completion_scheduler_for_t<_Tag, _Ts...>(), __env...);
      }

      _Attrs __attrs_;
    };

    // Does a secondary environment say on which scheduler the predecessor
    // completed?
    template <class _Where, bool _AtStart>
    consteval auto __names_start_scheduler(__mtype<__env2<_Where, _AtStart>>) noexcept -> bool
    {
      return __queryable_with<_Where, get_start_scheduler_t>;
    }

    // Makes the secondary environment of an operation that is started when the
    // predecessor completes with _Tag and with results whose decayed types are
    // _Ts. It is the one that __mk_env2_t<_Tag> makes, unless that one does not
    // say on which scheduler the predecessor completes and the predecessor's
    // completions with that signature all get their scheduler from one place.
    // Then it names that scheduler. (Only a facade sender says where its
    // completions with one signature get their scheduler from.)
    //
    // The algorithm keeps the secondary environments in its state, in an
    // __env2s, and its two environment hooks build the same environment from
    // the same parts:
    //
    //   __env_for(key<Ts...>, sndr, env):
    //     __mk_env2_for_t<Tag, Ts...>()(pred, env).__join(static_cast<Env&&>(env))
    //   __get_env(key<Ts...>, state):
    //     state.__env2s_.template __get<Ts...>().__join(get_env(state.__rcvr_))
    template <class _Tag, class... _Ts>
    struct __mk_env2_for_t
    {
      template <class _Pred>
      using __attrs_t = __sig_attrs<env_of_t<_Pred const &>, _Tag, _Ts...>;

      // Is the environment its own, and not the one that __mk_env2_t<_Tag>
      // makes? (_Pred and _Env are not references.)
      template <class _Pred, class _Env>
      static consteval auto __refines() noexcept -> bool
      {
        using __env_t = __fwd_env_t<_Env const &>;
        if constexpr (__facade::__names_start_scheduler(
                        __mtype<__call_result_t<__mk_env2_t<_Tag>, _Pred const &, _Env const &>>()))
          return false;
        else
          return __queryable_with<__attrs_t<_Pred>, get_completion_scheduler_t<_Tag>, __env_t>;
      }

      template <class _Pred, class _Env>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto operator()(_Pred const &__pred, _Env const &__env) const noexcept
      {
        if constexpr (__refines<_Pred, _Env>())
        {
          using __env_t             = __fwd_env_t<_Env const &>;
          constexpr bool __at_start = __stays_put_for<_Tag, _Pred, __env_t>;
          auto           __where    = STDEXEC::__mk_sch_env(
            get_completion_scheduler<_Tag>(__attrs_t<_Pred>{STDEXEC::get_env(__pred)},
                                           __fwd_env(__env)),
            __fwd_env(__env));
          return __env2<decltype(__where), __at_start>{static_cast<decltype(__where) &&>(__where)};
        }
        else
        {
          return __mk_env2_t<_Tag>()(__pred, __env);
        }
      }
    };

    // The secondary environment of the operation that is started when the
    // predecessor completes with _Tag and with the results in _List (an
    // __mlist of decayed types), if that operation has one of its own (see
    // __mk_env2_for_t). Otherwise its secondary environment is the one that all
    // such operations share, and this is empty.
    template <class _Tag, class _Pred, class _Env, class _List>
    struct __env2_slot
    {
      constexpr explicit __env2_slot(_Pred const &, _Env const &) noexcept {}
    };

    template <class _Tag, class _Pred, class _Env, class... _Ts>
      requires(__mk_env2_for_t<_Tag, _Ts...>::template __refines<_Pred, _Env>())
    struct __env2_slot<_Tag, _Pred, _Env, __mlist<_Ts...>>
    {
      using __env2_t = __call_result_t<__mk_env2_for_t<_Tag, _Ts...>, _Pred const &, _Env const &>;

      constexpr explicit __env2_slot(_Pred const &__pred, _Env const &__env) noexcept
        : __env2_(__mk_env2_for_t<_Tag, _Ts...>()(__pred, __env))
      {}

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __env2_t const __env2_;
    };

    // The secondary environments of the operations that an algorithm starts
    // when its predecessor completes with _Tag: one operation for each list of
    // results in _Lists (an __mlist of __mlists of decayed types). It keeps the
    // one that __mk_env2_t<_Tag> makes, which most of them share, and one more
    // for each list of results whose operation has one of its own. So when the
    // predecessor's _Tag completions all get their scheduler from one place,
    // which is the usual case, one scheduler is kept, however many kinds of
    // results there are. (_Pred and _Env are not references.)
    //
    // (MSVC heeds empty_bases on a partial specialization only if the primary
    // template is declared with it too.)
    template <class _Tag, class _Pred, class _Env, class _Lists>
    struct STDEXEC_ATTRIBUTE(empty_bases) __env2s;

    template <class _Tag, class _Pred, class _Env, class... _Lists>
    struct STDEXEC_ATTRIBUTE(empty_bases)
      __env2s<_Tag, _Pred, _Env, __mlist<_Lists...>> : __env2_slot<_Tag, _Pred, _Env, _Lists>...
    {
      using __env2_t = __call_result_t<__mk_env2_t<_Tag>, _Pred const &, _Env const &>;

      constexpr explicit __env2s(_Pred const &__pred, _Env const &__env) noexcept
        : __env2_slot<_Tag, _Pred, _Env, _Lists>(__pred, __env)...
        , __env2_(__mk_env2_t<_Tag>()(__pred, __env))
      {}

      // The secondary environment of the operation that is started with
      // results whose decayed types are _Ts: what __mk_env2_for_t<_Tag,
      // _Ts...> makes
      template <class... _Ts>
      STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
      constexpr auto __get() const noexcept -> decltype(auto)
      {
        if constexpr (__mk_env2_for_t<_Tag, _Ts...>::template __refines<_Pred, _Env>())
          return (
            static_cast<__env2_slot<_Tag, _Pred, _Env, __mlist<_Ts...>> const &>(*this).__env2_);
        else
          return (__env2_);
      }

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      __env2_t const __env2_;
    };
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
