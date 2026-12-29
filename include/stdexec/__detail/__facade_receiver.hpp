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
#  include "__concepts.hpp"
#  include "__env.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__meta.hpp"
#  include "__receivers.hpp"
#  include "__subscribe.hpp"
#  include "__type_traits.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    ////////////////////////////////////////////////////////////////////////////////////////
    // Sequence senders. An algorithm can name one of its children as the source of its
    // items (see __defaults::__item_source). When that child is a sequence sender, so is the
    // algorithm's sender: subscribing it subscribes the child, whose receiver forwards the
    // child's items to the algorithm's receiver. Connecting it connects the child, as any
    // other.

    // The key of the child whose items are the sender's, or void (see __defaults::__item_source)
    template <class _Algo, class _Sender>
    using __item_source_t = typename _Algo::template __item_source<__decay_t<_Sender>>;

    // Is the sender with these children, whose algorithm names the item source pointed to, a
    // sequence sender? (A function, not a variable template, whose specializations would be
    // symbols with the children in their names.)
    template <class... _Child>
    consteval auto __is_sequence_sender(void const *) noexcept -> bool
    {
      return false;
    }

    template <class... _Child, std::size_t _Idx>
    consteval auto __is_sequence_sender(__child<_Idx> const *) noexcept -> bool
    {
      return __sequence_sender_tagged<__m_at_c<_Idx, _Child...>>;
    }

    // The items of a sequence sender are the items of its item source, in the environment
    // that the item source sees: __mlist<_ItemSender, _ItemEnv...>, as exec::get_item_types
    // expects. (Without an environment, the item source sees the one the algorithm gives it
    // in an empty environment.)
    template <class _Algo, class _Sender, class _ItemSource, class... _Env>
    struct __item_types_from
    {};

    template <class _Algo, class _Sender, std::size_t _Idx, class... _Env>
    struct __item_types_from<_Algo, _Sender, __child<_Idx>, _Env...>
    {
      using __t =
        __mlist<__nth_child_of_t<_Sender, _Idx>, __env_t<_Algo, __child<_Idx>, _Sender, _Env>...>;
    };

    template <class _Algo, class _Sender, std::size_t _Idx>
    struct __item_types_from<_Algo, _Sender, __child<_Idx>>
    {
      using __t =
        __mlist<__nth_child_of_t<_Sender, _Idx>, __env_t<_Algo, __child<_Idx>, _Sender, env<>>>;
    };

    // The type of a state's receiver, computed only when _Item is known. (A receiver's state
    // can be incomplete when its type is: the state can hold an operation connected to it.
    // An algorithm whose state is then incomplete specializes this.)
    template <class _State, class _Item>
    struct __state_receiver
    {
      using __t = decltype(_State::__rcvr_);
    };

    ////////////////////////////////////////////////////////////////////////////////////////
    // The facade's runtime machinery: receivers and operation state. The tokens
    // that the handlers return are for the walk; at run time, the receivers and
    // the operation state discard them.

    // The type error in the token that a handler returns (see __type_error), or __msuccess if
    // there is none. (Outside the walk, a handler can return something other than a token.)
    template <class _Token>
    struct __token_error
    {
      using __t = __msuccess;
    };

    template <class... _Items>
    struct __token_error<__effects<_Items...>>
    {
      using __t = __mfind_error<_Items...>;
    };

    // The type error that the algorithm's handler reports for the completion _Tag(_As...)
    template <class _Algo, class _Key, class _State, class _Tag, class... _As>
    using __completion_error_t = __token_error<
      decltype(_Algo::__complete(_Key(), __declval<_State &>(), _Tag(), __declval<_As>()...))>::__t;

    // Reports _Error if it is a type error. (It is a template argument so that every compiler prints
    // it: nvc++ does not print the types in the condition of a static_assert.)
    template <class _Error>
    consteval bool __check_completion() noexcept
    {
      static_assert(__ok<_Error>, "a sender must declare every completion that it sends");
      return true;
    }

    // The receiver of a child operation that the facade connects. (Child
    // operations are stored outside the algorithm's state.) _Env is the type of
    // its environment, __env_t<_Algo, _Key, _Sender, env_of_t<_Receiver>> for
    // the algorithm's sender and receiver.
    //
    // (The receiver's type does not name the algorithm's sender. Each child
    // operation names its receiver, and the algorithm's operation names every
    // child operation, so its type, and the debug info that names it, would
    // grow with the square of the sender's size.)
    //
    // (The walk checks the completions that the operation's sender declares. A
    // handler can still reject one that the sender does not declare, and then it
    // does nothing, so the algorithm would never complete. The receiver reports
    // that error instead of discarding it.)
    template <class _Algo, class _Key, class _State, class _Env>
    struct __receiver : _Algo::__receiver_base
    {
      using receiver_concept   = receiver_tag;
      using __child_receiver_t = void;  // see STDEXEC::__child_receiver

      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr explicit __receiver(_State *__state) noexcept
        : __state_(__state)
      {}

      template <class... _As>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr void set_value(_As &&...__as) noexcept
      {
        static_assert(
          __check_completion<__completion_error_t<_Algo, _Key, _State, set_value_t, _As...>>());
        (void) _Algo::__complete(_Key(), *__state_, set_value_t(), static_cast<_As &&>(__as)...);
      }

      template <class _Error>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr void set_error(_Error &&__err) noexcept
      {
        static_assert(
          __check_completion<__completion_error_t<_Algo, _Key, _State, set_error_t, _Error>>());
        (void) _Algo::__complete(_Key(), *__state_, set_error_t(), static_cast<_Error &&>(__err));
      }

      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr void set_stopped() noexcept
      {
        static_assert(
          __check_completion<__completion_error_t<_Algo, _Key, _State, set_stopped_t>>());
        (void) _Algo::__complete(_Key(), *__state_, set_stopped_t());
      }

      // Passes the items of the item source of a subscribed sender to the algorithm's __next
      template <class _Item, class _Rcvr = __state_receiver<_State, _Item>::__t>
      STDEXEC_ATTRIBUTE(always_inline)
      constexpr auto set_next(_Item &&__item) & noexcept(noexcept(
        _Algo::__next(_Key(), __declval<_State &>(), __declval<_Rcvr &>(), __declval<_Item>())))
        -> decltype(_Algo::__next(_Key(),
                                  __declval<_State &>(),
                                  __declval<_Rcvr &>(),
                                  __declval<_Item>()))
      {
        return _Algo::__next(_Key(), *__state_, __state_->__rcvr_, static_cast<_Item &&>(__item));
      }

      STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
      constexpr auto get_env() const noexcept -> _Env
      {
        static_assert(__same_as<decltype(_Algo::__get_env(_Key(), *__state_)), _Env>,
                      "__get_env and __env_for must produce environments of the same type");
        return _Algo::__get_env(_Key(), *__state_);
      }

      _State *__state_;
    };

    // The receiver of an operation that an algorithm stores in its state, when the state's
    // receiver is an archetype (as in the walk). Its completions do nothing, so analyzing an
    // algorithm does not instantiate the code that completes it. (That would instantiate
    // the code that completes the nested operation's receiver, which can be device code:
    // a CUDA stream operation completes a receiver that is not a stream receiver from a
    // kernel. And the algorithm's handlers need not be callable there.)
    template <class _Env>
    struct __receiver_archetype : STDEXEC::__receiver_archetype<_Env>
    {
      __receiver_archetype() = default;

      STDEXEC_ATTRIBUTE(host, device)
      constexpr explicit __receiver_archetype(void *) noexcept {}
    };

    // (A class keyed only by whether the state's receiver is an archetype, so that the debug
    // information, which names the class when it names the receiver's type by this alias, does
    // not repeat the types of the state, the sender and the receiver. The alias cannot name
    // the receiver's type directly: GCC would then look into _Algo where the alias is used,
    // and the algorithm can be incomplete there.)
    template <bool _IsArchetype>
    struct __receiver_of
    {
      template <class _Algo, class _Key, class _State, class _Sender, class _Receiver>
      using __f = __receiver<_Algo,
                             _Key,
                             _State,
                             __facade::__env_t<_Algo, _Key, _Sender, env_of_t<_Receiver>>>;
    };

    template <>
    struct __receiver_of<true>
    {
      template <class _Algo, class _Key, class _State, class _Sender, class _Receiver>
      using __f =
        __receiver_archetype<__facade::__env_t<_Algo, _Key, _Sender, env_of_t<_Receiver>>>;
    };

    // The receiver to which an algorithm connects an operation it stores in its state
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Key, class _State, class _Sender, class _Receiver>
    using __receiver_t = __receiver_of<__std::derived_from<_Receiver, __receiver_archetype_base>>::
      template __f<_Algo, _Key, _State, _Sender, _Receiver>;
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
