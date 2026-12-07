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
#include "../stdexec/__detail/__transform_completion_signatures.hpp"
#include "../stdexec/__detail/__tuple.hpp"
#include "../stdexec/execution.hpp"
#include "enter_scope_sender.hpp"
#include "exit_scope_sender.hpp"
#include "storage_for_completion_signatures.hpp"
#include "variant_sender.hpp"

#include <cstddef>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct enter_scopes_t;

  namespace detail::compose_scopes
  {
    struct enter_op
    {};

    struct rollback_op
    {};

    template <class Combine>
    struct algorithm;

    template <class Optional>
    struct store_exit
    {
      template <class Exit>
      constexpr void operator()(Exit&& exit) const noexcept
      {
        storage->emplace(static_cast<Exit&&>(exit));
      }

      Optional* storage;
    };

    template <class Combine, class... Senders>
    constexpr auto combine_reverse(Senders&&... sndrs)
      noexcept(STDEXEC::__nothrow_callable<Combine, STDEXEC::__decay_t<Senders>...>
               && STDEXEC::__nothrow_decay_copyable<Senders...>)
    {
      STDEXEC::__tuple<Senders&&...> refs{static_cast<Senders&&>(sndrs)...};
      return [&]<std::size_t... Is>(STDEXEC::__indices<Is...>) noexcept(
               STDEXEC::__nothrow_callable<Combine, STDEXEC::__decay_t<Senders>...>&&
                 STDEXEC::__nothrow_decay_copyable<Senders...>)
      {
        return Combine()(STDEXEC::__get<sizeof...(Senders) - 1 - Is>(std::move(refs))...);
      }(STDEXEC::__make_indices<sizeof...(Senders)>());
    }

    using just_sender_t = STDEXEC::__call_result_t<STDEXEC::just_t>;

    template <class Exit>
    using rollback_child_t = STDEXEC::__if_c<STDEXEC::__same_as<Exit, just_sender_t>,
                                             variant_sender<Exit>,
                                             variant_sender<just_sender_t, Exit>>;

    template <bool ExitsOk, class Combine, class... Exits>
    struct rollback_sender
    {
      using type = just_sender_t;
    };

    template <class Combine, class... Exits>
    struct rollback_sender<true, Combine, Exits...>
    {
      using type = decltype(compose_scopes::combine_reverse<Combine>(
        STDEXEC::__declval<rollback_child_t<Exits>>()...));
    };

    template <class Combine,
              class Sender,
              class Env,
              class = STDEXEC::__make_indices<STDEXEC::__nbr_children_of<Sender>>>
    struct types;

    template <class Combine, class Sender, class... Env, std::size_t... Is>
    struct types<Combine, Sender, STDEXEC::__mlist<Env...>, STDEXEC::__indices<Is...>>
    {
      template <std::size_t Index>
      using child_t = STDEXEC::__decay_t<STDEXEC::__facade::__nth_child_of_t<Sender, Index>>;

      template <std::size_t Index>
      using exit_t =
        exit_scope_sender_of_t<STDEXEC::__call_result_t<Combine, just_sender_t, child_t<Index>>,
                               Env...>;

      template <std::size_t Index>
      using exit_storage_t = STDEXEC::__optional<exit_t<Index>>;

      using exits_t = STDEXEC::__tuple<exit_storage_t<Is>...>;

      using enter_sender_t = STDEXEC::__call_result_t<
        Combine,
        STDEXEC::__call_result_t<STDEXEC::then_t, child_t<Is>, store_exit<exit_storage_t<Is>>>...>;

      static constexpr bool exits_ok = (exit_scope_sender_in<exit_t<Is>, Env...> && ...);

      using rollback_sender_t = rollback_sender<exits_ok, Combine, exit_t<Is>...>::type;
    };

    template <class Combine, class Sender, class... Env>
    using types_t =
      types<Combine, STDEXEC::__decay_t<Sender>, STDEXEC::__mlist<STDEXEC::__decay_t<Env>...>>;

    template <class...>
    using no_values_t = STDEXEC::completion_signatures<>;

    template <class Signatures>
    using non_values_t =
      STDEXEC::__transform_completion_signatures_t<Signatures,
                                                   STDEXEC::completion_signatures<>,
                                                   no_values_t>;

    template <class Combine,
              class Sender,
              class Receiver,
              class = STDEXEC::__make_indices<STDEXEC::__nbr_children_of<Sender>>>
    struct state;

    template <class Combine, class Sender, class Receiver, std::size_t... Is>
    struct state<Combine, Sender, Receiver, STDEXEC::__indices<Is...>>
    {
      static constexpr std::size_t size = sizeof...(Is);

      using algorithm_type    = compose_scopes::algorithm<Combine>;
      using types_type        = types_t<Combine, Sender, STDEXEC::env_of_t<Receiver>>;
      using enter_sender_t    = types_type::enter_sender_t;
      using rollback_sender_t = types_type::rollback_sender_t;
      using enter_receiver_t =
        STDEXEC::__facade::__receiver_t<algorithm_type, enter_op, state, Sender, Receiver>;
      using rollback_receiver_t =
        STDEXEC::__facade::__receiver_t<algorithm_type, rollback_op, state, Sender, Receiver>;
      using storage_type = experimental::execution::storage_for_completion_signatures<non_values_t<
        STDEXEC::__facade::__completions_of_t<algorithm_type, enter_op, Sender, Receiver>>>;

      struct lazy_ops
      {
        using __t =
          STDEXEC::__variant<STDEXEC::connect_result_t<enter_sender_t, enter_receiver_t>,
                             STDEXEC::connect_result_t<rollback_sender_t, rollback_receiver_t>>;
      };
      using ops_type =
        STDEXEC::__facade::__lazy_state_ops_t<Receiver,
                                              lazy_ops,
                                              STDEXEC::__variant<STDEXEC::__facade::__walk_op>>;

      static constexpr bool walking = STDEXEC::__facade::__walking_receiver<Receiver>;

      static constexpr bool nothrow =
        (STDEXEC::__nothrow_decay_copyable<STDEXEC::__facade::__nth_child_of_t<Sender, Is>> && ...)
        && STDEXEC::__nothrow_connectable<enter_sender_t, enter_receiver_t>;

      static constexpr std::size_t bad_exit = []() noexcept
      {
        constexpr bool oks[] = {exit_scope_sender_in<typename types_type::template exit_t<Is>,
                                                     STDEXEC::env_of_t<Receiver>>...};
        std::size_t    i     = 0;
        while (i != size && oks[i])
          ++i;
        return i;
      }();

      constexpr explicit state(Sender&& sndr, Receiver&& rcvr) noexcept(nothrow)
        : __rcvr_(static_cast<Receiver&&>(rcvr))
      {
        STDEXEC::__facade::__emplace_state_op<Receiver>(
          ops,
          STDEXEC::connect,
          Combine()(STDEXEC::then(STDEXEC::__facade::__get_child<Is>(static_cast<Sender&&>(sndr)),
                                  store_exit<typename types_type::template exit_storage_t<Is>>{
                                    &STDEXEC::__get<Is>(exits)})...),
          enter_receiver_t{this});
      }

      STDEXEC_IMMOVABLE(state);

      constexpr auto make_rollback_sender() noexcept -> rollback_sender_t
      {
        return compose_scopes::combine_reverse<Combine>(make_rollback_child<Is>()...);
      }

      template <std::size_t Index>
      constexpr auto make_rollback_child() noexcept
      {
        using exit_type   = types_type::template exit_t<Index>;
        using result_type = rollback_child_t<exit_type>;
        if (auto& exit = STDEXEC::__get<Index>(exits); exit.has_value())
          return result_type(std::move(*exit));
        return result_type(STDEXEC::just());
      }

      constexpr auto make_exit_sender() noexcept
      {
        return compose_scopes::combine_reverse<Combine>(std::move(*STDEXEC::__get<Is>(exits))...);
      }

      Receiver                     __rcvr_;
      typename types_type::exits_t exits{};
      storage_type                 storage{};
      ops_type                     ops{STDEXEC::__no_init};
    };

    template <class Combine, class Sender, std::size_t... Is>
    consteval auto nondependent(STDEXEC::__indices<Is...>) noexcept -> bool
    {
      return (detail::nondependent_enter_scope_sender<STDEXEC::__call_result_t<
                Combine,
                just_sender_t,
                STDEXEC::__decay_t<STDEXEC::__facade::__nth_child_of_t<Sender, Is>>>>
              && ...);
    }

    template <class Combine>
    struct algorithm : STDEXEC::__facade::__defaults
    {
      template <class Sender>
      static constexpr bool __depends_on_env = !compose_scopes::nondependent<Combine, Sender>(
        STDEXEC::__make_indices<STDEXEC::__nbr_children_of<Sender>>());

      static constexpr bool __connects_children = false;

      template <class Sender, class... Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(enter_op, Sender const &, Env const &...) noexcept
        -> STDEXEC::__mtype<typename types_t<Combine, Sender, Env...>::enter_sender_t>
      {
        return {};
      }

      template <class Sender, class... Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(rollback_op, Sender const &, Env const &...) noexcept
        -> STDEXEC::__mtype<typename types_t<Combine, Sender, Env...>::rollback_sender_t>
      {
        return {};
      }

      template <class Sender, class Receiver>
      using __state_type = state<Combine, Sender, Receiver>;

      template <class State, class Children>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __start(State& state, Children&) noexcept
      {
        return STDEXEC::__facade::__start_nested<enter_op>(STDEXEC::__var::__get<0>(state.ops));
      }

      template <class State>
      static constexpr auto __complete(enter_op, State& state, STDEXEC::set_value_t) noexcept
      {
        if constexpr (State::bad_exit != State::size)
          return algorithm::exit_error<State>();
        else
          return STDEXEC::__facade::__send(state.__rcvr_,
                                           STDEXEC::set_value,
                                           state.make_exit_sender());
      }

      template <class State, class Tag, class... Args>
        requires(!STDEXEC::__same_as<Tag, STDEXEC::set_value_t>)
      static constexpr auto __complete(enter_op, State& state, Tag tag, Args&&... args) noexcept
      {
        if constexpr (State::bad_exit != State::size)
        {
          return algorithm::exit_error<State>();
        }
        else if constexpr (State::walking)
        {
          return STDEXEC::__facade::__effects<STDEXEC::__facade::__starts<rollback_op>>();
        }
        else
        {
          state.storage.arrive(tag, static_cast<Args&&>(args)...);
          auto& op = state.ops.__emplace_from(STDEXEC::connect,
                                              state.make_rollback_sender(),
                                              typename State::rollback_receiver_t{&state});
          return STDEXEC::__facade::__start_nested<rollback_op>(op);
        }
      }

      template <class State>
      static constexpr auto __complete(rollback_op, State& state, STDEXEC::set_value_t) noexcept
      {
        return std::move(state.storage).complete(state.__rcvr_);
      }

     private:
      template <class State>
      static constexpr auto exit_error() noexcept
      {
        using exit_type = State::types_type::template exit_t<State::bad_exit>;
        return STDEXEC::__facade::__type_error(
          STDEXEC::__mexception<STDEXEC::_WHAT_(
                                  EXIT_SCOPE_SENDER_IS_NOT_AN_EXIT_SCOPE_SENDER_IN_ITS_ENVIRONMENT),
                                STDEXEC::_WHERE_(STDEXEC::_IN_ALGORITHM_, algorithm),
                                STDEXEC::_WITH_SENDER_(exit_type)>());
      }
    };
  }  // namespace detail::compose_scopes

  struct enter_scopes_t
  {
    template <enter_scope_sender... Senders>
      requires(sizeof...(Senders) > 1)
    constexpr enter_scope_sender auto
    operator()(Senders&&... sndrs) const noexcept(STDEXEC::__nothrow_decay_copyable<Senders...>)
    {
      return STDEXEC::__facade::__sender{enter_scopes_t(),
                                         STDEXEC::__(),
                                         static_cast<Senders&&>(sndrs)...};
    }

    template <enter_scope_sender Sender>
    constexpr enter_scope_sender auto
    operator()(Sender&& sndr) const noexcept(STDEXEC::__nothrow_decay_copyable<Sender>)
    {
      return STDEXEC::__decay_t<Sender>(static_cast<Sender&&>(sndr));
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
  struct __facade::__algorithm<exec::enter_scopes_t>
    : exec::detail::compose_scopes::algorithm<STDEXEC::when_all_t>
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
