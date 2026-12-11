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
#include "sequence.hpp"

#include <cstddef>
#include <exception>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct nest_scopes_t;

  namespace _nest_scopes
  {
    using namespace STDEXEC;

    //  Obtains the composed exit sender by reversing the order and wrapping in
    //  exec::sequence
    template <class... _Senders>
    constexpr auto make_exit_scope_sender(_Senders&&... __sndrs)
      //  Assumes exec::sequence just decay-copies its arguments
      noexcept((__nothrow_decay_copyable<_Senders> && ...))
    {
      constexpr std::size_t __n = sizeof...(_Senders);
      auto __sndrs_tuple        = std::forward_as_tuple(static_cast<_Senders&&>(__sndrs)...);
      return [&]<std::size_t... _Is>(std::index_sequence<_Is...>) noexcept(
               (__nothrow_decay_copyable<_Senders>&&...))
      {
        return ::exec::sequence(std::get<__n - 1 - _Is>(std::move(__sndrs_tuple))...);
      }(std::make_index_sequence<__n>());
    }

    // The key of the operation of the _Idx'th enter scope sender (other than the first,
    // which is child 0, and is connected in the state: the others are connected once the
    // scope before them has been entered)
    template <std::size_t _Idx>
    struct __enter_op
    {};

    // The key of the operation which exits the _Idx'th scope, when entering a later one
    // failed
    template <std::size_t _Idx>
    struct __exit_op
    {};

    template <std::size_t _Idx>
    using __enter_key_t = __if_c<_Idx == 0, __facade::__child<0>, __enter_op<_Idx>>;

    struct __algo;

    // The types that nest_scopes(children...) uses, given the receiver's environment (or
    // none, which the walk asks for when it has none: then env<>)
    template <class _Sender, class... _Env>
    struct __types
    {
      using __env_t = __m_at_c<0, __decay_t<_Env>..., env<>>;

      template <std::size_t _Idx>
      using __child_t = __decay_t<__facade::__nth_child_of_t<__decay_t<_Sender>, _Idx>>;

      template <std::size_t _Idx>
      using __exit_t = exit_scope_sender_of_t<__child_t<_Idx>, __env_t>;
    };

    // The completions of entering a scope which are not values: one of these is stored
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

    template <class _Sender, class _Receiver, class = __make_indices<__nbr_children_of<_Sender> - 1>>
    struct __state;

    template <class _Sender, class _Receiver, std::size_t... _Is>
    struct __state<_Sender, _Receiver, __indices<_Is...>>
    {
      // The number of scopes
      static constexpr std::size_t __n = sizeof...(_Is) + 1;

      using __types_t = _nest_scopes::__types<_Sender, env_of_t<_Receiver>>;

      template <std::size_t _Idx>
      using __child_t = __types_t::template __child_t<_Idx>;

      template <std::size_t _Idx>
      using __exit_t = __types_t::template __exit_t<_Idx>;

      template <std::size_t _Idx>
      using __enter_rcvr_t =
        __facade::__receiver_t<__algo, __enter_key_t<_Idx>, __state, _Sender, _Receiver>;

      template <std::size_t _Idx>
      using __exit_rcvr_t =
        __facade::__receiver_t<__algo, __exit_op<_Idx>, __state, _Sender, _Receiver>;

      // Connecting an enter scope sender (other than the first, which is connected when the
      // state is made) can throw: then the exception is stored (and the scopes which were
      // entered are exited) as if entering the scope had sent it.
      static constexpr bool __nothrow_connect_children =
        (__nothrow_connectable<__child_t<_Is + 1>, __enter_rcvr_t<_Is + 1>> && ...);

      using __storage_t =
        __storage_for_completion_signatures<typename __non_values<__concat_completion_signatures_t<
          __facade::__completions_of_t<__algo, __facade::__child<0>, _Sender, _Receiver>,
          __facade::__completions_of_t<__algo, __enter_op<_Is + 1>, _Sender, _Receiver>...,
          __eptr_completion_unless_t<__mbool<__nothrow_connect_children>>>>::__t>;

      // The operations which enter the scopes, one after the other, and then those which exit
      // them, in reverse, if entering one failed. (A walk needs only the state's type, so it
      // does not name them.)
      struct __ops_lazy
      {
        using __t =
          __variant<connect_result_t<__facade::__nth_child_of_t<_Sender, 0>, __enter_rcvr_t<0>>,
                    connect_result_t<__child_t<_Is + 1>, __enter_rcvr_t<_Is + 1>>...,
                    connect_result_t<__exit_t<0>, __exit_rcvr_t<0>>,
                    connect_result_t<__exit_t<_Is + 1>, __exit_rcvr_t<_Is + 1>>...>;
      };
      using __ops_t =
        __facade::__lazy_state_ops_t<_Receiver, __ops_lazy, __variant<__facade::__walk_op>>;

      static consteval auto __walking() noexcept -> bool
      {
        return __facade::__walking_receiver<_Receiver>;
      }

      static constexpr bool __nothrow_v =
        (__nothrow_decay_copyable<__facade::__nth_child_of_t<_Sender, _Is + 1>> && ...)
        && __nothrow_connectable<__facade::__nth_child_of_t<_Sender, 0>, __enter_rcvr_t<0>>;

      constexpr explicit __state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept(__nothrow_v)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __slots_(std::nullopt,
                   std::variant<__child_t<_Is + 1>, __exit_t<_Is + 1>>(
                     std::in_place_index<0>,
                     __facade::__get_child<_Is + 1>(static_cast<_Sender&&>(__sndr)))...)
      {
        __facade::__emplace_state_op<_Receiver>(__ops_,
                                                STDEXEC::connect,
                                                __facade::__get_child<0>(
                                                  static_cast<_Sender&&>(__sndr)),
                                                __enter_rcvr_t<0>{this});
      }

      STDEXEC_IMMOVABLE(__state);

      // The exit scope sender of the _Idx'th scope, which was entered
      template <std::size_t _Idx>
      constexpr auto __exit() noexcept -> decltype(auto)
      {
        if constexpr (_Idx == 0)
          return *std::get<0>(__slots_);
        else
          return *std::get_if<1>(&std::get<_Idx>(__slots_));
      }

      template <std::size_t _Idx, class _Exit>
      constexpr void __set_exit(_Exit&& __exit) noexcept
      {
        if constexpr (_Idx == 0)
          std::get<0>(__slots_).emplace(static_cast<_Exit&&>(__exit));
        else
          std::get<_Idx>(__slots_).template emplace<1>(static_cast<_Exit&&>(__exit));
      }

      // Exits all the scopes (which were all entered) in reverse
      constexpr auto __make_exit_sender() noexcept
      {
        return _nest_scopes::make_exit_scope_sender(std::move(__exit<0>()),
                                                    std::move(__exit<_Is + 1>())...);
      }

      _Receiver __rcvr_;
      // The exit scope sender of the first scope, once it's entered, and the other enter
      // scope senders, each replaced by its exit scope sender once its scope is entered
      std::tuple<std::optional<__exit_t<0>>, std::variant<__child_t<_Is + 1>, __exit_t<_Is + 1>>...>
                  __slots_;
      __storage_t __storage_{};
      __ops_t     __ops_{__no_init};
    };

    // nest_scopes(children...): the enter scope senders are started one after the other. If
    // they all complete with a value, the operation sends an exit scope sender which exits
    // all the scopes in reverse (as if by exec::sequence). Otherwise the first of their
    // other completions is stored, the scopes which were entered are exited in reverse, and
    // then the stored completion is sent.
    struct __algo : __facade::__defaults
    {
      // The types of the exit scope senders depend on the environment.
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      // The first child is connected in the state, and the others once the scope before
      // them has been entered.
      static constexpr bool __connects_children = false;

      // The enter scope senders other than the first are connected as rvalues (they are
      // moved out of the state), and the senders which exit the scopes are created at run
      // time.
      template <std::size_t _Idx, class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__enter_op<_Idx>,
                                            _Sender const &,
                                            _Env const &...) noexcept
        -> __mtype<typename __types<_Sender, _Env...>::template __child_t<_Idx>>
      {
        return {};
      }

      template <std::size_t _Idx, class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__exit_op<_Idx>,
                                            _Sender const &,
                                            _Env const &...) noexcept
        -> __mtype<typename __types<_Sender, _Env...>::template __exit_t<_Idx>>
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
        return __facade::__start_nested<__facade::__child<0>>(
          STDEXEC::__var::__get<0>(__state.__ops_));
      }

      template <class _State, class _Tag, class... _Args>
      static constexpr auto
      __complete(__facade::__child<0>, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        return __algo::__entered<0>(__state, __tag, static_cast<_Args&&>(__args)...);
      }

      template <std::size_t _Idx, class _State, class _Tag, class... _Args>
      static constexpr auto
      __complete(__enter_op<_Idx>, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        return __algo::__entered<_Idx>(__state, __tag, static_cast<_Args&&>(__args)...);
      }

      // The _Idx'th scope was exited (because entering a later one failed): exit the one
      // before it.
      template <std::size_t _Idx, class _State>
      static constexpr auto __complete(__exit_op<_Idx>, _State& __state, set_value_t) noexcept
      {
        return __algo::__rollback<_Idx>(__state);
      }

     private:
      // The _Idx'th scope was entered: keep the sender which exits it, and enter the next
      // one, or, if it's the last, send the sender which exits them all.
      template <std::size_t _Idx, class _State, class _Exit>
      static constexpr auto __entered(_State& __state, set_value_t, _Exit&& __exit) noexcept
      {
        if constexpr (_Idx + 1 == _State::__n)
        {
          if constexpr (!_State::__walking())
            __state.template __set_exit<_Idx>(static_cast<_Exit&&>(__exit));
          return __facade::__send(__state.__rcvr_, set_value, __state.__make_exit_sender());
        }
        else
        {
          using __next_t = __enter_op<_Idx + 1>;
          constexpr bool __nothrow_v =
            __nothrow_connectable<typename _State::template __child_t<_Idx + 1>,
                                  typename _State::template __enter_rcvr_t<_Idx + 1>>;
          using __started_t = __facade::__effects<__facade::__starts<__next_t>>;
          if constexpr (_State::__walking())
          {
            if constexpr (__nothrow_v)
              return __started_t();
            else
              return __facade::__union_t<
                __started_t,
                __facade::__effects<__facade::__starts<__exit_op<_Idx>>>>();
          }
          else
          {
            // (The exit scope sender is kept before the operation which sent it is
            // destroyed.)
            __state.template __set_exit<_Idx>(static_cast<_Exit&&>(__exit));
            auto __start_next = [&]()
            {
              using __child_t = _State::template __child_t<_Idx + 1>;
              auto& __op      = __state.__ops_.template __emplace_from<_Idx + 1>(
                STDEXEC::connect,
                static_cast<__child_t&&>(*std::get_if<0>(&std::get<_Idx + 1>(__state.__slots_))),
                typename _State::template __enter_rcvr_t<_Idx + 1>{&__state});
              return __facade::__start_nested<__next_t>(__op);
            };

            if constexpr (__nothrow_v)
            {
              return __start_next();
            }
            else
            {
              using __result_t =
                __facade::__union_t<decltype(__start_next()),
                                    decltype(__algo::__rollback<_Idx + 1>(__state))>;
              STDEXEC_TRY
              {
                return __result_t(__start_next());
              }
              STDEXEC_CATCH_ALL
              {
                __state.__storage_.arrive(set_error, std::current_exception());
                return __result_t(__algo::__rollback<_Idx + 1>(__state));
              }
            }
          }
        }
      }

      // Entering the _Idx'th scope failed (or was stopped): store that, and exit the scopes
      // which were entered.
      template <std::size_t _Idx, class _State, class _Tag, class... _Args>
        requires(!std::is_same_v<_Tag, set_value_t>)
      static constexpr auto __entered(_State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        if constexpr (!_State::__walking())
          __state.__storage_.arrive(__tag, static_cast<_Args&&>(__args)...);
        return __algo::__rollback<_Idx>(__state);
      }

      // Exits the scope before the _Idx'th (the scopes before that one were entered), or,
      // if there is none, sends the stored completion.
      template <std::size_t _Idx, class _State>
      static constexpr auto __rollback(_State& __state) noexcept
      {
        if constexpr (_Idx == 0)
        {
          return std::move(__state.__storage_).complete(__state.__rcvr_);
        }
        else if constexpr (_State::__walking())
        {
          return __facade::__effects<__facade::__starts<__exit_op<_Idx - 1>>>();
        }
        else
        {
          // (This destroys the operation whose completion led here, which is done with.)
          using __exit_t = _State::template __exit_t<_Idx - 1>;
          auto& __op     = __state.__ops_.template __emplace_from<_State::__n + _Idx - 1>(
            STDEXEC::connect,
            static_cast<__exit_t&&>(__state.template __exit<_Idx - 1>()),
            typename _State::template __exit_rcvr_t<_Idx - 1>{&__state});
          return __facade::__start_nested<__exit_op<_Idx - 1>>(__op);
        }
      }
    };
  }  // namespace _nest_scopes

  struct nest_scopes_t
  {
    template <enter_scope_sender... _Senders>
      requires(sizeof...(_Senders) > 1)
    constexpr enter_scope_sender auto operator()(_Senders&&... __sndrs) const
      noexcept((STDEXEC::__nothrow_decay_copyable<_Senders> && ...))
    {
      return STDEXEC::__facade::__sender{nest_scopes_t(),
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

  inline constexpr nest_scopes_t nest_scopes{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::nest_scopes_t> : exec::_nest_scopes::__algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
