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
#include "../stdexec/execution.hpp"
#include "enter_scope_sender.hpp"
#include "enter_scopes.hpp"
#include "object.hpp"
#include "within.hpp"

#include <cstddef>
#include <functional>
#include <memory>
#include <new>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct lifetime_t;

  namespace _lifetime
  {
    using namespace STDEXEC;

    template <typename F, typename... Objects>
    concept function = sender<std::invoke_result_t<F, type_of_object_t<Objects>&...>>;

    template <typename SenderFactory, typename... Objects>
    concept sender_factory = enter_scope_sender<
      std::invoke_result_t<SenderFactory, enter_scope_sender_of_object_t<Objects>...>>;

    template <typename T>
    class storage_for_object
    {
      union type_
      {
        char c;
        T    t;

        constexpr type_() noexcept
          : c()
        {}

        constexpr ~type_() noexcept {}
      };

      type_ storage_;

     public:
      constexpr auto get_storage() noexcept -> T*
      {
        return std::addressof(storage_.t);
      }

      constexpr auto get_object() noexcept -> T&
      {
        return *std::launder(get_storage());
      }
    };

    template <typename Object>
    using storage_for_object_t = storage_for_object<type_of_object_t<Object>>;

    // The sender run within the scopes: invokes the function with the objects
    template <typename F, typename... Objects>
    struct body
    {
      F                                             f;
      std::tuple<storage_for_object_t<Objects>&...> storage;

      constexpr auto
      operator()() && noexcept(std::is_nothrow_invocable_v<F, type_of_object_t<Objects>&...>)
        -> std::invoke_result_t<F, type_of_object_t<Objects>&...>
      {
        return std::apply([&](auto&... storage) -> decltype(auto)
                          { return std::invoke(std::move(f), storage.get_object()...); },
                          storage);
      }
    };

    // The sender of the operation which the state holds: within(sender_factory(objects(
    // storage)...), just() | let_value(body)), made from the data (an rvalue: see __state)
    template <typename Data>
    class inner;

    template <typename SenderFactory, typename F, typename... Objects>
    class inner<std::tuple<SenderFactory, F, Objects...>>
    {
      using data_type = std::tuple<SenderFactory, F, Objects...>;

     public:
      using storage_type = std::tuple<storage_for_object_t<Objects>...>;

      static constexpr bool nothrow = noexcept(
        ::exec::within(std::invoke(std::declval<SenderFactory>(),
                                   std::invoke(std::declval<Objects>(),
                                               std::declval<type_of_object_t<Objects>*>())...),
                       STDEXEC::just() | STDEXEC::let_value(std::declval<body<F, Objects...>>())));

      static constexpr auto make(data_type&& data, storage_type& storage) noexcept(nothrow)
      {
        return std::apply(
          [&](SenderFactory&& sender_factory, F&& f, Objects&&... objects) noexcept(nothrow)
          {
            return std::apply(
              [&](storage_for_object_t<Objects>&... storage) noexcept(nothrow)
              {
                return ::exec::within(
                  std::invoke(std::move(sender_factory),
                              std::invoke(std::move(objects), storage.get_storage())...),
                  STDEXEC::just()
                    | STDEXEC::let_value(body<F, Objects...>{std::move(f), {storage...}}));
              },
              storage);
          },
          std::move(data));
      }

      using sender_type = decltype(make(std::declval<data_type>(), std::declval<storage_type&>()));
    };

    // The key of the operation which the state holds
    struct __inner_op
    {};

    template <class _Sender>
    using __inner_t = inner<__decay_t<__facade::__data_of_t<__decay_t<_Sender>>>>;

    struct __algo;

    template <class _Sender, class _Receiver>
    struct __state
    {
      using __inner_t = _lifetime::__inner_t<_Sender>;
      using __data_t  = __facade::__data_of_t<_Sender>;
      using __inner_rcvr_t =
        __facade::__receiver_t<__algo, __inner_op, __state, _Sender, _Receiver>;
      using __op_t = __facade::__state_op_t<_Receiver,
                                            connect_result_t,
                                            typename __inner_t::sender_type,
                                            __inner_rcvr_t>;

      static constexpr bool __nothrow_v =
        __nothrow_decay_copyable<__data_t> && __inner_t::nothrow
        && __nothrow_connectable<typename __inner_t::sender_type, __inner_rcvr_t>;

      constexpr explicit __state(_Sender&& __sndr, _Receiver&& __rcvr) noexcept(__nothrow_v)
        : __rcvr_(static_cast<_Receiver&&>(__rcvr))
        , __op_(__facade::__make_state_op<_Receiver>(STDEXEC::connect,
                                                     __make(__facade::__get_data(
                                                       static_cast<_Sender&&>(__sndr))),
                                                     __inner_rcvr_t{this}))
      {}

      STDEXEC_IMMOVABLE(__state);

      // The inner sender is always made from an rvalue of the data (copying it, if the
      // sender is not an rvalue), so that its type is the one __algo::__nested_sender
      // names.
      template <class _Data>
      constexpr auto __make(_Data&& __data) noexcept(__nothrow_v)
      {
        using __decayed_t = __decay_t<_Data>;
        if constexpr (__same_as<_Data&&, __decayed_t&&>)
          return __inner_t::make(static_cast<__decayed_t&&>(__data), __storage_);
        else
          return __inner_t::make(__decayed_t(__data), __storage_);
      }

      _Receiver                        __rcvr_;
      typename __inner_t::storage_type __storage_;
      __op_t                           __op_;
    };

    // lifetime(sender_factory, f, objects...): provides storage for the objects, enters the
    // scopes in which they live with the enter scope sender which sender_factory makes from
    // theirs, invokes f with the objects, runs the sender it returns, and exits the scopes:
    // all as within(sender_factory(objects(storage)...), just() | let_value(f(objects...)))
    // with the storage in the operation state.
    struct __algo : __facade::__defaults
    {
      // The state connects the inner sender.
      static constexpr bool __connects_children = false;

      // The inner sender is created at run time, so it is known only by its type.
      template <class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__inner_op, _Sender const &, _Env const &...) noexcept
        -> __mtype<typename __inner_t<_Sender>::sender_type>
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
        return __facade::__start_nested<__inner_op>(__state.__op_);
      }

      template <class _State, class _Tag, class... _Args>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __complete(__inner_op,
                                       _State& __state,
                                       _Tag    __tag,
                                       _Args&&... __args) noexcept
      {
        return __facade::__send(__state.__rcvr_, __tag, static_cast<_Args&&>(__args)...);
      }
    };
  }  // namespace _lifetime

  struct lifetime_t
  {
    template <typename F, object... Objects>
      requires _lifetime::function<F, Objects...>
    constexpr STDEXEC::sender auto operator()(F&& f, Objects&&... objects) const
      noexcept(STDEXEC::__nothrow_decay_copyable<F>
               && (STDEXEC::__nothrow_decay_copyable<Objects> && ...))
    {
      return (*this)(enter_scopes, static_cast<F&&>(f), static_cast<Objects&&>(objects)...);
    }

    template <typename SenderFactory, typename F, object... Objects>
      requires _lifetime::sender_factory<SenderFactory, Objects...>
            && _lifetime::function<F, Objects...>
    constexpr STDEXEC::sender auto
    operator()(SenderFactory&& sender_factory, F&& f, Objects&&... objects) const
      noexcept(STDEXEC::__nothrow_decay_copyable<SenderFactory>
               && STDEXEC::__nothrow_decay_copyable<F>
               && (STDEXEC::__nothrow_decay_copyable<Objects> && ...))
    {
      return STDEXEC::__facade::__sender{
        lifetime_t(),
        std::tuple<STDEXEC::__decay_t<SenderFactory>,
                   STDEXEC::__decay_t<F>,
                   STDEXEC::__decay_t<Objects>...>(static_cast<SenderFactory&&>(sender_factory),
                                                   static_cast<F&&>(f),
                                                   static_cast<Objects&&>(objects)...)};
    }
  };

  inline constexpr lifetime_t lifetime{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::lifetime_t> : exec::_lifetime::__algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
