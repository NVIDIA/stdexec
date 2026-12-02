/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2025 Robert Leahy. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * Licensed under the Apache License, Version 2.0 with LLVM Exceptions (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/__detail/__storage_for_completion_signatures.hpp"
#include "../stdexec/execution.hpp"
#include "enter_scope_sender.hpp"
#include "exit_scope_sender.hpp"
#include "variant_sender.hpp"

#include <cstddef>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct enter_scopes_t;

  namespace _enter_scopes
  {
    using namespace STDEXEC;

    // The key of the operation that enters the scopes (in parallel, as if by when_all)
    struct __enter_op
    {};

    // The key of the operation that exits the scopes that were entered, when entering
    // another failed
    struct __rollback_op
    {};

    struct __algo;

    // Stores the exit scope sender that an enter scope sender sends
    template <class _Storage>
    struct __store_exit
    {
      template <class _Exit>
      constexpr void operator()(_Exit&& __exit) const noexcept
      {
        __storage_->emplace(static_cast<_Exit&&>(__exit));
      }

      _Storage* __storage_;
    };

    // When entering one scope fails, those of the others that were entered are exited, and
    // those that were not are skipped.
    template <class _Exit>
    using __rollback_child_t = __if_c<std::is_same_v<_Exit, __call_result_t<just_t>>,
                                      variant_sender<_Exit>,
                                      variant_sender<__call_result_t<just_t>, _Exit>>;

    // The types that enter_scopes(children...) uses, given the receiver's environment, _Env
    template <class _Sender, class _Env, class = __make_indices<__nbr_children_of<_Sender>>>
    struct __types;

    template <class _Sender, class _Env, std::size_t... _Is>
    struct __types<_Sender, _Env, __indices<_Is...>>
    {
      template <std::size_t _Idx>
      using __child_t = __decay_t<__facade::__nth_child_of_t<_Sender, _Idx>>;

      template <std::size_t _Idx>
      using __exit_t = exit_scope_sender_of_t<__child_t<_Idx>, _Env>;

      template <std::size_t _Idx>
      using __exit_storage_t = std::optional<__exit_t<_Idx>>;

      using __exits_t = std::tuple<__exit_storage_t<_Is>...>;

      using __enter_sender_t = __call_result_t<
        when_all_t,
        __call_result_t<then_t, __child_t<_Is>, __store_exit<__exit_storage_t<_Is>>>...>;

      using __rollback_sender_t = __call_result_t<when_all_t, __rollback_child_t<__exit_t<_Is>>...>;

      // What the operation sends when the scopes were entered
      using __exit_sender_t = __call_result_t<when_all_t, __exit_t<_Is>...>;
    };

    // (Without an environment, which the walk asks for when it has none, env<>.)
    template <class _Sender, class... _Env>
    using __types_t = __types<__decay_t<_Sender>, __m_at_c<0, __decay_t<_Env>..., env<>>>;

    // The completions of entering the scopes which are not values: one of these is stored
    // (and the scopes which were entered are exited) before it's sent.
    template <class _Sig>
    struct __non_value
    {
      using __t = completion_signatures<_Sig>;
    };

    template <class... _Args>
    struct __non_value<set_value_t(_Args...)>
    {
      using __t = completion_signatures<>;
    };

    template <class _Sigs>
    struct __non_values;

    template <class... _Sigs>
    struct __non_values<completion_signatures<_Sigs...>>
    {
      using __t = __concat_completion_signatures_t<completion_signatures<>,
                                                   typename __non_value<_Sigs>::__t...>;
    };

    template <class _Sender, class _Receiver, class = __make_indices<__nbr_children_of<_Sender>>>
    struct __state;

    template <class _Sender, class _Receiver, std::size_t... _Is>
    struct __state<_Sender, _Receiver, __indices<_Is...>>
    {
      using __types_t           = _enter_scopes::__types_t<_Sender, env_of_t<_Receiver>>;
      using __enter_sender_t    = __types_t::__enter_sender_t;
      using __rollback_sender_t = __types_t::__rollback_sender_t;
      using __enter_rcvr_t =
        __facade::__receiver_t<__algo, __enter_op, __state, _Sender, _Receiver>;
      using __rollback_rcvr_t =
        __facade::__receiver_t<__algo, __rollback_op, __state, _Sender, _Receiver>;
      using __storage_t = __storage_for_completion_signatures<typename __non_values<
        __facade::__completions_of_t<__algo, __enter_op, _Sender, _Receiver>>::__t>;

      // The operation that enters the scopes, and then the one that exits them if entering
      // one of them failed. (A walk needs only the state's type, so it does not name them.)
      struct __ops_lazy
      {
        using __t = __variant<connect_result_t<__enter_sender_t, __enter_rcvr_t>,
                              connect_result_t<__rollback_sender_t, __rollback_rcvr_t>>;
      };
      using __ops_t =
        __facade::__lazy_state_ops_t<_Receiver, __ops_lazy, __variant<__facade::__walk_op>>;

      static consteval auto __walking() noexcept -> bool
      {
        return __facade::__walking_receiver<_Receiver>;
      }

      static constexpr bool __nothrow_v =
        (__nothrow_decay_copyable<__facade::__nth_child_of_t<_Sender, _Is>> && ...)
        && __nothrow_connectable<__enter_sender_t, __enter_rcvr_t>;

      constexpr explicit __state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept(__nothrow_v)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
      {
        __facade::__emplace_state_op<_Receiver>(
          __ops_,
          STDEXEC::connect,
          STDEXEC::when_all(
            STDEXEC::then(__facade::__get_child<_Is>(static_cast<_Sender&&>(__sndr)),
                          __store_exit<typename __types_t::template __exit_storage_t<_Is>>{
                            &std::get<_Is>(__exits_)})...),
          __enter_rcvr_t{this});
      }

      STDEXEC_IMMOVABLE(__state);

      // Exits the scopes that were entered
      constexpr auto __make_rollback_sender() noexcept -> __rollback_sender_t
      {
        return STDEXEC::when_all(__make_rollback_child<_Is>()...);
      }

      template <std::size_t _Idx>
      constexpr auto __make_rollback_child() noexcept
      {
        using __exit_t   = __types_t::template __exit_t<_Idx>;
        using __result_t = __rollback_child_t<__exit_t>;
        if (auto& __exit = std::get<_Idx>(__exits_))
          return __result_t(static_cast<__exit_t&&>(*__exit));
        return __result_t(STDEXEC::just());
      }

      // Exits all the scopes, which were all entered
      constexpr auto __make_exit_sender() noexcept
      {
        return STDEXEC::when_all(std::move(*std::get<_Is>(__exits_))...);
      }

      _Receiver                     __rcvr_;
      typename __types_t::__exits_t __exits_{};
      __storage_t                   __storage_{};
      __ops_t                       __ops_{__no_init};
    };

    // enter_scopes(children...): the enter scope senders are started in parallel, as if by
    // when_all. If they all complete with a value, the operation sends an exit scope sender
    // which exits all the scopes (in parallel, as if by when_all). Otherwise the first of
    // their other completions is stored, stop is requested of the others, the scopes which
    // were entered are exited, and then the stored completion is sent.
    struct __algo : __facade::__defaults
    {
      // The types of the exit scope senders depend on the environment.
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      // The children are connected (to when_all) in the state.
      static constexpr bool __connects_children = false;

      // The senders that enter and exit the scopes are created at run time, so they are
      // known only by their types.
      template <class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__enter_op, _Sender const &, _Env const &...) noexcept
        -> __mtype<typename __types_t<_Sender, _Env...>::__enter_sender_t>
      {
        return {};
      }

      template <class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__rollback_op,
                                            _Sender const &,
                                            _Env const &...) noexcept
        -> __mtype<typename __types_t<_Sender, _Env...>::__rollback_sender_t>
      {
        return {};
      }

      using __facade::__defaults::__nested_sender;

      // (See __facade::__state_type_t.)
      template <class _Sender, class _Receiver>
      using __state_type = __state<_Sender, _Receiver>;

      template <class _Sender, class _Receiver>
      static constexpr auto __get_state(_Sender&& __sndr, _Receiver __rcvr)
        noexcept(__state<_Sender, _Receiver>::__nothrow_v) -> __state<_Sender, _Receiver>
      {
        return __state<_Sender, _Receiver>(static_cast<_Sender&&>(__sndr),
                                           static_cast<_Receiver&&>(__rcvr));
      }

      template <class _State, class _Children>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        return __facade::__start_nested<__enter_op>(STDEXEC::__var::__get<0>(__state.__ops_));
      }

      // All the scopes were entered: send the sender which exits them.
      template <class _State>
      static constexpr auto __complete(__enter_op, _State& __state, set_value_t) noexcept
      {
        return __facade::__send(__state.__rcvr_, set_value, __state.__make_exit_sender());
      }

      // Entering a scope failed (or was stopped): store that, and exit the scopes which were
      // entered.
      template <class _State, class _Tag, class... _Args>
        requires(!std::is_same_v<_Tag, set_value_t>)
      static constexpr auto
      __complete(__enter_op, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        using __started_t = __facade::__effects<__facade::__starts<__rollback_op>>;
        if constexpr (_State::__walking())
        {
          return __started_t();
        }
        else
        {
          __state.__storage_.arrive(__tag, static_cast<_Args&&>(__args)...);
          // (This destroys the operation that entered the scopes.)
          auto& __op = __state.__ops_.__emplace_from(STDEXEC::connect,
                                                     __state.__make_rollback_sender(),
                                                     typename _State::__rollback_rcvr_t{&__state});
          return __facade::__start_nested<__rollback_op>(__op);
        }
      }

      // The scopes which were entered were exited: send the stored completion.
      template <class _State>
      static constexpr auto __complete(__rollback_op, _State& __state, set_value_t) noexcept
      {
        return std::move(__state.__storage_).complete(__state.__rcvr_);
      }
    };
  }  // namespace _enter_scopes

  struct enter_scopes_t
  {
    template <enter_scope_sender... _Senders>
      requires(sizeof...(_Senders) > 1)
    constexpr enter_scope_sender auto operator()(_Senders&&... __sndrs) const
      noexcept((STDEXEC::__nothrow_decay_copyable<_Senders> && ...))
    {
      return STDEXEC::__facade::__sender{enter_scopes_t(),
                                         STDEXEC::__(),
                                         static_cast<_Senders&&>(__sndrs)...};
    }

    template <enter_scope_sender _Sender>
    constexpr enter_scope_sender auto
    operator()(_Sender&& __sndr) const noexcept(STDEXEC::__nothrow_decay_copyable<_Sender>)
    {
      return STDEXEC::__decay_t<_Sender>(static_cast<_Sender&&>(__sndr));
    }

    constexpr enter_scope_sender auto operator()() const noexcept
    {
      return STDEXEC::just(STDEXEC::just());
    }
  };

  inline constexpr enter_scopes_t enter_scopes{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::enter_scopes_t> : exec::_enter_scopes::__algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
