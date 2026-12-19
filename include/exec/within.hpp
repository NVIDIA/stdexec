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

#include "../stdexec/__detail/__optional.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/execution.hpp"
#include "enter_scope_sender.hpp"
#include "storage_for_completion_signatures.hpp"

#include <exception>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct within_t;

  namespace detail::within
  {
    struct body_op
    {};

    struct exit_op
    {};

    struct algorithm;

    template <class Sender, class... Env>
    struct types
    {
      using body_t =
        STDEXEC::__decay_t<STDEXEC::__facade::__nth_child_of_t<STDEXEC::__decay_t<Sender>, 0>>;
      using scope_t =
        STDEXEC::__decay_t<STDEXEC::__facade::__nth_child_of_t<STDEXEC::__decay_t<Sender>, 1>>;
      using exit_t = exit_scope_sender_of_t<scope_t, STDEXEC::__decay_t<Env>...>;
    };

    template <class Sender, class Receiver>
    struct state
    {
      using types_type       = types<Sender, STDEXEC::env_of_t<Receiver>>;
      using scope_t          = STDEXEC::__facade::__nth_child_of_t<Sender, 1>;
      using body_t           = types_type::body_t;
      using exit_t           = types_type::exit_t;
      using enter_receiver_t = STDEXEC::__facade::
        __receiver_t<algorithm, STDEXEC::__facade::__child<1>, state, Sender, Receiver>;
      using body_receiver_t =
        STDEXEC::__facade::__receiver_t<algorithm, body_op, state, Sender, Receiver>;
      using exit_receiver_t =
        STDEXEC::__facade::__receiver_t<algorithm, exit_op, state, Sender, Receiver>;

      static constexpr bool nothrow_connect_body =
        STDEXEC::__nothrow_move_constructible<body_t>
        && STDEXEC::__nothrow_connectable<body_t, body_receiver_t>;

      using storage_type = experimental::execution::storage_for_completion_signatures<
        STDEXEC::__concat_completion_signatures_t<
          STDEXEC::__facade::__completions_of_t<algorithm, body_op, Sender, Receiver>,
          STDEXEC::__eptr_completion_unless_t<STDEXEC::__mbool<nothrow_connect_body>>>>;

      struct lazy_ops
      {
        using __t = STDEXEC::__variant<STDEXEC::connect_result_t<scope_t, enter_receiver_t>,
                                       STDEXEC::connect_result_t<body_t, body_receiver_t>,
                                       STDEXEC::connect_result_t<exit_t, exit_receiver_t>>;
      };
      using ops_type =
        STDEXEC::__facade::__lazy_state_ops_t<Receiver,
                                              lazy_ops,
                                              STDEXEC::__variant<STDEXEC::__facade::__walk_op>>;

      static constexpr bool walking = STDEXEC::__facade::__walking_receiver<Receiver>;

      static constexpr bool nothrow =
        STDEXEC::__nothrow_decay_copyable<STDEXEC::__facade::__nth_child_of_t<Sender, 0>>
        && STDEXEC::__nothrow_connectable<scope_t, enter_receiver_t>;

      constexpr explicit state(Sender&& sndr, Receiver&& rcvr) noexcept(nothrow)
        : __rcvr_(static_cast<Receiver&&>(rcvr))
        , body(STDEXEC::__facade::__get_child<0>(static_cast<Sender&&>(sndr)))
      {
        STDEXEC::__facade::__emplace_state_op<Receiver>(ops,
                                                        STDEXEC::connect,
                                                        STDEXEC::__facade::__get_child<1>(
                                                          static_cast<Sender&&>(sndr)),
                                                        enter_receiver_t{this});
      }

      STDEXEC_IMMOVABLE(state);

      Receiver                    __rcvr_;
      body_t                      body;
      STDEXEC::__optional<exit_t> exit{};
      storage_type                storage{};
      ops_type                    ops{STDEXEC::__no_init};
    };

    struct algorithm : STDEXEC::__facade::__defaults
    {
      template <class Sender>
      static constexpr bool __depends_on_env =
        !experimental::execution::detail::nondependent_enter_scope_sender<
          STDEXEC::__decay_t<STDEXEC::__facade::__nth_child_of_t<Sender, 1>>>;

      static constexpr bool __connects_children = false;

      template <class Sender, class... Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(body_op, Sender const &, Env const &...) noexcept
        -> STDEXEC::__mtype<typename types<Sender, Env...>::body_t>
      {
        return {};
      }

      template <class Sender, class... Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(exit_op, Sender const &, Env const &...) noexcept
        -> STDEXEC::__mtype<typename types<Sender, Env...>::exit_t>
      {
        return {};
      }

      template <class Sender, class Receiver>
      using __state_type = state<Sender, Receiver>;

      template <class State, class Children>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __start(State& state, Children&) noexcept
      {
        return STDEXEC::__facade::__start_nested<STDEXEC::__facade::__child<1>>(
          STDEXEC::__var::__get<0>(state.ops));
      }

      template <class State, class Exit>
      static constexpr auto __complete(STDEXEC::__facade::__child<1>,
                                       State& state,
                                       STDEXEC::set_value_t,
                                       Exit&& exit) noexcept
      {
        using body_started_t = STDEXEC::__facade::__effects<STDEXEC::__facade::__starts<body_op>>;
        using exit_started_t = STDEXEC::__facade::__effects<STDEXEC::__facade::__starts<exit_op>>;
        using exit_type      = State::exit_t;
        if constexpr (!exit_scope_sender_in<exit_type, STDEXEC::env_of_t<decltype(state.__rcvr_)>>)
        {
          return STDEXEC::__facade::__type_error(
            STDEXEC::__mexception<
              STDEXEC::_WHAT_(EXIT_SCOPE_SENDER_IS_NOT_AN_EXIT_SCOPE_SENDER_IN_ITS_ENVIRONMENT),
              STDEXEC::_WHERE_(STDEXEC::_IN_ALGORITHM_, within_t),
              STDEXEC::_WITH_SENDER_(exit_type)>());
        }
        else if constexpr (State::walking)
        {
          if constexpr (State::nothrow_connect_body)
            return body_started_t();
          else
            return STDEXEC::__facade::__union_t<body_started_t, exit_started_t>();
        }
        else
        {
          state.exit.emplace(static_cast<Exit&&>(exit));
          auto start_body = [&]()
          {
            auto& op = state.ops.__emplace_from(STDEXEC::connect,
                                                std::move(state.body),
                                                typename State::body_receiver_t{&state});
            return STDEXEC::__facade::__start_nested<body_op>(op);
          };

          if constexpr (State::nothrow_connect_body)
          {
            return start_body();
          }
          else
          {
            using result_type =
              STDEXEC::__facade::__union_t<decltype(start_body()),
                                           decltype(algorithm::start_exit(state))>;
            STDEXEC_TRY
            {
              return result_type(start_body());
            }
            STDEXEC_CATCH_ALL
            {
              state.storage.arrive(STDEXEC::set_error, std::current_exception());
              return result_type(algorithm::start_exit(state));
            }
          }
        }
      }

      template <class State, class Tag, class... Args>
      static constexpr auto
      __complete(STDEXEC::__facade::__child<1>, State& state, Tag tag, Args&&... args) noexcept
      {
        return STDEXEC::__facade::__send(state.__rcvr_, tag, static_cast<Args&&>(args)...);
      }

      template <class State, class Tag, class... Args>
      static constexpr auto __complete(body_op, State& state, Tag tag, Args&&... args) noexcept
      {
        if constexpr (State::walking)
        {
          return STDEXEC::__facade::__effects<STDEXEC::__facade::__starts<exit_op>>();
        }
        else
        {
          state.storage.arrive(tag, static_cast<Args&&>(args)...);
          return algorithm::start_exit(state);
        }
      }

      template <class State>
      static constexpr auto __complete(exit_op, State& state, STDEXEC::set_value_t) noexcept
      {
        return std::move(state.storage).complete(state.__rcvr_);
      }

     private:
      template <class State>
      static constexpr auto start_exit(State& state) noexcept
      {
        auto& op = state.ops.__emplace_from(STDEXEC::connect,
                                            std::move(*state.exit),
                                            typename State::exit_receiver_t{&state});
        return STDEXEC::__facade::__start_nested<exit_op>(op);
      }
    };
  }  // namespace detail::within

  struct within_t
  {
    template <STDEXEC::sender Sender, enter_scope_sender Scope>
    constexpr STDEXEC::sender auto operator()(Sender&& sndr, Scope&& scope) const
      noexcept(STDEXEC::__nothrow_decay_copyable<Sender, Scope>)
    {
      return STDEXEC::__facade::__sender{within_t(),
                                         STDEXEC::__(),
                                         static_cast<Sender&&>(sndr),
                                         static_cast<Scope&&>(scope)};
    }
  };

  inline constexpr within_t within{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::within_t> : exec::detail::within::algorithm
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
