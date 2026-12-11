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

#include <exception>
#include <optional>
#include <type_traits>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct within_t;

  namespace _within
  {
    using namespace STDEXEC;

    // The key of the operation of the sender run within the scope (child 1, which is
    // connected only once the scope has been entered)
    struct __body_op
    {};

    // The key of the operation which exits the scope
    struct __exit_op
    {};

    struct __algo;

    // The types that within(scope, body) uses, given the receiver's environment (or none,
    // which the walk asks for when it has none: then env<>)
    template <class _Sender, class... _Env>
    struct __types
    {
      using __env_t   = __m_at_c<0, __decay_t<_Env>..., env<>>;
      using __scope_t = __decay_t<__facade::__nth_child_of_t<__decay_t<_Sender>, 0>>;
      using __body_t  = __decay_t<__facade::__nth_child_of_t<__decay_t<_Sender>, 1>>;
      using __exit_t  = exit_scope_sender_of_t<__scope_t, __env_t>;
    };

    template <class _Sender, class _Receiver>
    struct __state
    {
      using __types_t = _within::__types<_Sender, env_of_t<_Receiver>>;
      using __scope_t = __facade::__nth_child_of_t<_Sender, 0>;
      using __body_t  = __types_t::__body_t;
      using __exit_t  = __types_t::__exit_t;
      using __enter_rcvr_t =
        __facade::__receiver_t<__algo, __facade::__child<0>, __state, _Sender, _Receiver>;
      using __body_rcvr_t = __facade::__receiver_t<__algo, __body_op, __state, _Sender, _Receiver>;
      using __exit_rcvr_t = __facade::__receiver_t<__algo, __exit_op, __state, _Sender, _Receiver>;

      // Connecting the body can throw: then the exception is stored (and the scope exited)
      // as if the body had sent it.
      static constexpr bool __nothrow_connect_body = __nothrow_move_constructible<__body_t>
                                                  && __nothrow_connectable<__body_t, __body_rcvr_t>;

      using __storage_t = __storage_for_completion_signatures<__concat_completion_signatures_t<
        __facade::__completions_of_t<__algo, __body_op, _Sender, _Receiver>,
        __eptr_completion_unless_t<__mbool<__nothrow_connect_body>>>>;

      // The operation which enters the scope, then the body's, and then the one which exits
      // the scope. (A walk needs only the state's type, so it does not name them.)
      struct __ops_lazy
      {
        using __t = __variant<connect_result_t<__scope_t, __enter_rcvr_t>,
                              connect_result_t<__body_t, __body_rcvr_t>,
                              connect_result_t<__exit_t, __exit_rcvr_t>>;
      };
      using __ops_t =
        __facade::__lazy_state_ops_t<_Receiver, __ops_lazy, __variant<__facade::__walk_op>>;

      static consteval auto __walking() noexcept -> bool
      {
        return __facade::__walking_receiver<_Receiver>;
      }

      static constexpr bool __nothrow_v =
        __nothrow_decay_copyable<__facade::__nth_child_of_t<_Sender, 1>>
        && __nothrow_connectable<__scope_t, __enter_rcvr_t>;

      constexpr explicit __state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept(__nothrow_v)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __body_(__facade::__get_child<1>(static_cast<_Sender&&>(__sndr)))
      {
        __facade::__emplace_state_op<_Receiver>(__ops_,
                                                STDEXEC::connect,
                                                __facade::__get_child<0>(
                                                  static_cast<_Sender&&>(__sndr)),
                                                __enter_rcvr_t{this});
      }

      STDEXEC_IMMOVABLE(__state);

      _Receiver               __rcvr_;
      __body_t                __body_;
      std::optional<__exit_t> __exit_{};
      __storage_t             __storage_{};
      __ops_t                 __ops_{__no_init};
    };

    // within(scope, body): enters the scope, runs the body, stores its completion, exits the
    // scope (with the exit scope sender that entering it sent), and sends the stored
    // completion. If the scope cannot be entered, that completion is sent instead.
    struct __algo : __facade::__defaults
    {
      // The type of the exit scope sender depends on the environment.
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      // The scope is connected in the state, and the body once the scope has been entered.
      static constexpr bool __connects_children = false;

      // The body is connected as an rvalue (it is moved out of the state), and the sender
      // which exits the scope is created at run time.
      template <class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__body_op, _Sender const &, _Env const &...) noexcept
        -> __mtype<typename __types<_Sender, _Env...>::__body_t>
      {
        return {};
      }

      template <class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__exit_op, _Sender const &, _Env const &...) noexcept
        -> __mtype<typename __types<_Sender, _Env...>::__exit_t>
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

      // The scope was entered: keep the sender which exits it, and run the body.
      template <class _State, class _Exit>
      static constexpr auto
      __complete(__facade::__child<0>, _State& __state, set_value_t, _Exit&& __exit) noexcept
      {
        using __body_started_t = __facade::__effects<__facade::__starts<__body_op>>;
        using __exit_started_t = __facade::__effects<__facade::__starts<__exit_op>>;
        if constexpr (_State::__walking())
        {
          if constexpr (_State::__nothrow_connect_body)
            return __body_started_t();
          else
            return __facade::__union_t<__body_started_t, __exit_started_t>();
        }
        else
        {
          // (The exit scope sender is kept before the operation which sent it is destroyed.)
          __state.__exit_.emplace(static_cast<_Exit&&>(__exit));
          auto __start_body = [&]()
          {
            auto& __op = __state.__ops_.__emplace_from(STDEXEC::connect,
                                                       static_cast<typename _State::__body_t&&>(
                                                         __state.__body_),
                                                       typename _State::__body_rcvr_t{&__state});
            return __facade::__start_nested<__body_op>(__op);
          };

          if constexpr (_State::__nothrow_connect_body)
          {
            return __start_body();
          }
          else
          {
            using __result_t = __facade::__union_t<decltype(__start_body()),
                                                   decltype(__algo::__start_exit(__state))>;
            STDEXEC_TRY
            {
              return __result_t(__start_body());
            }
            STDEXEC_CATCH_ALL
            {
              __state.__storage_.arrive(set_error, std::current_exception());
              return __result_t(__algo::__start_exit(__state));
            }
          }
        }
      }

      // The scope could not be entered.
      template <class _State, class _Tag, class... _Args>
      static constexpr auto
      __complete(__facade::__child<0>, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        return __facade::__send(__state.__rcvr_, __tag, static_cast<_Args&&>(__args)...);
      }

      // The body completed: store its completion, and exit the scope.
      template <class _State, class _Tag, class... _Args>
      static constexpr auto
      __complete(__body_op, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        if constexpr (_State::__walking())
        {
          return __facade::__effects<__facade::__starts<__exit_op>>();
        }
        else
        {
          __state.__storage_.arrive(__tag, static_cast<_Args&&>(__args)...);
          return __algo::__start_exit(__state);
        }
      }

      // The scope was exited: send the body's completion.
      template <class _State>
      static constexpr auto __complete(__exit_op, _State& __state, set_value_t) noexcept
      {
        return std::move(__state.__storage_).complete(__state.__rcvr_);
      }

     private:
      // (This destroys the body's operation, whose completion is stored.)
      template <class _State>
      static constexpr auto __start_exit(_State& __state) noexcept
      {
        auto& __op = __state.__ops_.__emplace_from(STDEXEC::connect,
                                                   static_cast<typename _State::__exit_t&&>(
                                                     *__state.__exit_),
                                                   typename _State::__exit_rcvr_t{&__state});
        return __facade::__start_nested<__exit_op>(__op);
      }
    };
  }  // namespace _within

  struct within_t
  {
    template <enter_scope_sender _Scope, STDEXEC::sender _Sender>
    constexpr STDEXEC::sender auto operator()(_Scope&& __scope, _Sender&& __sndr) const
      noexcept(STDEXEC::__nothrow_decay_copyable<_Scope>
               && STDEXEC::__nothrow_decay_copyable<_Sender>)
    {
      return STDEXEC::__facade::__sender{within_t(),
                                         STDEXEC::__(),
                                         static_cast<_Scope&&>(__scope),
                                         static_cast<_Sender&&>(__sndr)};
    }
  };

  inline constexpr within_t within{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::within_t> : exec::_within::__algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
