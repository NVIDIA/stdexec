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

#include "../stdexec/__detail/__manual_lifetime.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/__detail/__tuple.hpp"
#include "../stdexec/execution.hpp"
#include "enter_scope_sender.hpp"
#include "enter_scopes.hpp"
#include "object.hpp"
#include "within.hpp"

#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct lifetime_t;

  namespace detail::lifetime
  {
    template <class Fun, class... Objects>
    concept function = STDEXEC::sender<
      STDEXEC::__call_result_t<STDEXEC::__decay_t<Fun>, type_of_object_t<Objects>&...>>;

    template <class SenderFactory, class... Objects>
    concept sender_factory = experimental::execution::enter_scope_sender<
      STDEXEC::__call_result_t<STDEXEC::__decay_t<SenderFactory>,
                               enter_scope_sender_of_object_t<STDEXEC::__decay_t<Objects>>...>>;

    template <class... Objects>
    using storage_t = STDEXEC::__tuple<STDEXEC::__manual_lifetime<type_of_object_t<Objects>>...>;

    template <class Fun, class... Objects>
    struct body
    {
      Fun                    fun;
      storage_t<Objects...>* storage;

      constexpr auto
      operator()() && noexcept(STDEXEC::__nothrow_callable<Fun, type_of_object_t<Objects>&...>)
        -> STDEXEC::__call_result_t<Fun, type_of_object_t<Objects>&...>
      {
        return STDEXEC::__apply([&](auto&... objects) -> decltype(auto)
                                { return std::move(fun)(objects.__get()...); },
                                *storage);
      }
    };

    template <class Data>
    struct inner;

    template <class SenderFactory, class Fun, class... Objects>
    struct inner<STDEXEC::__tuple<SenderFactory, Fun, Objects...>>
    {
      using data_type    = STDEXEC::__tuple<SenderFactory, Fun, Objects...>;
      using storage_type = storage_t<Objects...>;

      static constexpr bool nothrow = noexcept(experimental::execution::within(
        STDEXEC::just() | STDEXEC::let_value(STDEXEC::__declval<body<Fun, Objects...>>()),
        STDEXEC::__declval<SenderFactory>()(
          STDEXEC::__declval<Objects>()(STDEXEC::__declval<type_of_object_t<Objects>*>())...)));

      static constexpr auto make(data_type&& data, storage_type& storage) noexcept(nothrow)
      {
        return STDEXEC::__apply(
          [&](SenderFactory&& sender_factory, Fun&& fun, Objects&&... objects) noexcept(nothrow)
          {
            return STDEXEC::__apply(
              [&](STDEXEC::__manual_lifetime<type_of_object_t<Objects>>&... slots) noexcept(nothrow)
              {
                return experimental::execution::within(
                  STDEXEC::just()
                    | STDEXEC::let_value(body<Fun, Objects...>{std::move(fun), &storage}),
                  std::move(sender_factory)(std::move(objects)(slots.operator->())...));
              },
              storage);
          },
          std::move(data));
      }

      using sender_type = decltype(make(STDEXEC::__declval<data_type>(),
                                        STDEXEC::__declval<storage_type&>()));
    };

    struct inner_op
    {};

    template <class Sender>
    using inner_t =
      inner<STDEXEC::__decay_t<STDEXEC::__facade::__data_of_t<STDEXEC::__decay_t<Sender>>>>;

    struct algorithm;

    template <class Sender, class Receiver>
    struct state
    {
      using inner_type = inner_t<Sender>;
      using data_type  = STDEXEC::__facade::__data_of_t<Sender>;
      using inner_receiver_t =
        STDEXEC::__facade::__receiver_t<algorithm, inner_op, state, Sender, Receiver>;
      using op_type = STDEXEC::__facade::__state_op_t<Receiver,
                                                      STDEXEC::connect_result_t,
                                                      typename inner_type::sender_type,
                                                      inner_receiver_t>;

      static constexpr bool nothrow =
        STDEXEC::__nothrow_decay_copyable<data_type> && inner_type::nothrow
        && STDEXEC::__nothrow_connectable<typename inner_type::sender_type, inner_receiver_t>;

      constexpr explicit state(Sender&& sndr, Receiver&& rcvr) noexcept(nothrow)
        : __rcvr_(static_cast<Receiver&&>(rcvr))
        , op(STDEXEC::__facade::__make_state_op<Receiver>(STDEXEC::connect,
                                                          make(STDEXEC::__facade::__get_data(
                                                            static_cast<Sender&&>(sndr))),
                                                          inner_receiver_t{this}))
      {}

      STDEXEC_IMMOVABLE(state);

      template <class Data>
      constexpr auto make(Data&& data) noexcept(nothrow)
      {
        using decayed_type = STDEXEC::__decay_t<Data>;
        if constexpr (STDEXEC::__same_as<Data&&, decayed_type&&>)
          return inner_type::make(static_cast<decayed_type&&>(data), storage);
        else
          return inner_type::make(decayed_type(data), storage);
      }

      Receiver                          __rcvr_;
      typename inner_type::storage_type storage;
      op_type                           op;
    };

    struct algorithm : STDEXEC::__facade::__forwarding_defaults
    {
      static constexpr bool __connects_children = false;

      using STDEXEC::__facade::__forwarding_defaults::__env_for;
      using STDEXEC::__facade::__forwarding_defaults::__get_env;

      // The sender that a lifetime makes of its data sees the receiver's
      // environment, forwarded, as a child would
      template <class Sender, class Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __env_for(inner_op, Sender const &, Env&& env) noexcept
        -> STDEXEC::__fwd_env_t<Env>
      {
        return STDEXEC::__fwd_env(static_cast<Env&&>(env));
      }

      template <class State>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __get_env(inner_op, State const & state) noexcept -> decltype(auto)
      {
        return STDEXEC::__fwd_env(STDEXEC::get_env(state.__rcvr_));
      }

      template <class Sender, class... Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(inner_op, Sender const &, Env const &...) noexcept
        -> STDEXEC::__mtype<typename inner_t<Sender>::sender_type>
      {
        return {};
      }

      template <class Sender, class Receiver>
      using __state_type = state<Sender, Receiver>;

      template <class State, class Children>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __start(State& state, Children&) noexcept
      {
        return STDEXEC::__facade::__start_nested<inner_op>(state.op);
      }

      template <class State, class Tag, class... Args>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __complete(inner_op, State& state, Tag tag, Args&&... args) noexcept
      {
        return STDEXEC::__facade::__send(state.__rcvr_, tag, static_cast<Args&&>(args)...);
      }
    };
  }  // namespace detail::lifetime

  struct lifetime_t
  {
    template <class Fun, object... Objects>
      requires detail::lifetime::function<Fun, Objects...>
    constexpr STDEXEC::sender auto operator()(Fun&& fun, Objects&&... objects) const
      noexcept(STDEXEC::__nothrow_decay_copyable<Fun, Objects...>)
    {
      return (*this)(enter_scopes, static_cast<Fun&&>(fun), static_cast<Objects&&>(objects)...);
    }

    template <class SenderFactory, class Fun, object... Objects>
      requires detail::lifetime::sender_factory<SenderFactory, Objects...>
            && detail::lifetime::function<Fun, Objects...>
    constexpr STDEXEC::sender auto
    operator()(SenderFactory&& sender_factory, Fun&& fun, Objects&&... objects) const
      noexcept(STDEXEC::__nothrow_decay_copyable<SenderFactory, Fun, Objects...>)
    {
      return STDEXEC::__facade::__sender{
        lifetime_t(),
        STDEXEC::__tuple<STDEXEC::__decay_t<SenderFactory>,
                         STDEXEC::__decay_t<Fun>,
                         STDEXEC::__decay_t<Objects>...>{static_cast<SenderFactory&&>(
                                                           sender_factory),
                                                         static_cast<Fun&&>(fun),
                                                         static_cast<Objects&&>(objects)...}
      };
    }
  };

  inline constexpr lifetime_t lifetime{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::lifetime_t> : exec::detail::lifetime::algorithm
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
