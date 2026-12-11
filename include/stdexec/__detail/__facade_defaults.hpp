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
#  include "__connect.hpp"
#  include "__domain.hpp"
#  include "__env.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__facade_helpers.hpp"
#  include "__facade_opstate.hpp"
#  include "__facade_receiver.hpp"
#  include "__facade_walk.hpp"
#  include "__get_completion_signatures.hpp"
#  include "__memory.hpp"
#  include "__meta.hpp"
#  include "__partition_completion_signatures.hpp"
#  include "__receivers.hpp"
#  include "__subscribe.hpp"
#  include "__tuple.hpp"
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
    // The default operation state of an algorithm: its receiver and its data
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Receiver, class _Data>
    struct __basic_state
    {
      template <class _Sender>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr explicit __basic_state(_Sender &&__sndr, _Receiver __rcvr)
        noexcept(__nothrow_decay_copyable<__data_of_t<_Sender>>)
        : __rcvr_(static_cast<_Receiver &&>(__rcvr))
        , __data_(STDEXEC::__allocator_aware_forward(__facade::__get_data(
                                                       static_cast<_Sender &&>(__sndr)),
                                                     __rcvr_))
      {}

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Receiver __rcvr_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Data     __data_;
    };

    ////////////////////////////////////////////////////////////////////////////////////////
    // Default implementations of the algorithm hooks
    STDEXEC_MODULE_EXPORT_AUTHORING
    struct __defaults
    {
      // The base class of the receivers that the facade connects the algorithm's children
      // and nested operations to. (A domain's algorithm can use this to make them the kind
      // of receiver that its senders complete differently, as a CUDA stream sender
      // completes a stream receiver on the host.)
      struct __receiver_base
      {};

      // Opt-in: do the algorithm's own completions depend on the receiver's environment?
      // (Dependence on the environment through a child needs no opt-in.) If so, the sender
      // is dependent when there is no environment. _Sender is the __sender type.
      template <class _Sender>
      static constexpr bool __depends_on_env = false;

      // Does the facade connect the children, so that __start can start them? An algorithm
      // that connects (some of) its children itself sets this to false.
      static constexpr bool __connects_children = true;

      // The domain in which customizations of the algorithm are found, given as the
      // provenance whose completion domain it is, or void for the domain of the value
      // completions.
      using __dispatch_source = void;

      // The provenance whose attributes a channel has when nothing completes on it, or void
      // for none. Such attributes are vacuous, but they let an algorithm report, for example,
      // the scheduler on which its value completions would happen, as the standard's
      // SCHED-ATTRS does for continues_on.
      template <class _Tag>
      using __empty_channel_source = void;

      // Connects the child or nested operation keyed by _Key. The facade connects the
      // children with this, and an algorithm that connects operations in its state can too.
      // (A domain's algorithm can use it to adapt a child that would complete the receiver
      // in a way the algorithm cannot handle, as when a CUDA stream operation completes a
      // receiver from a kernel.)
      template <class _Key, class _State, class _Sender, class _Receiver>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __connect(_Key, _State &, _Sender &&__sndr, _Receiver __rcvr)
        noexcept(__nothrow_connectable<_Sender, _Receiver>) -> connect_result_t<_Sender, _Receiver>
      {
        return STDEXEC::connect(static_cast<_Sender &&>(__sndr), static_cast<_Receiver &&>(__rcvr));
      }

      // The child whose items are the algorithm's, if it has items: __child<_Idx>, or void.
      // _Sender is the __sender type. If that child is a sequence sender, so is the
      // algorithm's sender. Subscribing it subscribes the child (with __subscribe), whose
      // receiver forwards the child's items to the algorithm's receiver. (Connecting it
      // connects the child, as any other.) That child's attributes also answer
      // the forwarding queries that are not completion queries. (Without an
      // item source, the child's do, if there is exactly one.)
      template <class _Sender>
      using __item_source = void;

      // Opt-in: is the algorithm's sender a sequence sender even if its item
      // source is not? (Its item source is then subscribed, which a sender that
      // is not a sequence sender supports by sending its completion as its only
      // item.) The algorithm describes the items itself, with __get_item_types,
      // or else they are the item source's. The sender can only be subscribed:
      // connecting it would not apply its operation to its items.
      static constexpr bool __always_sequence = false;

      // Sends an item of the item source (when the algorithm's sender is subscribed) to the
      // algorithm's receiver, _Rcvr (the state's). The default forwards the item unchanged. An algorithm that
      // changes the items overrides it, and describes the new items with __get_item_types
      // (a consteval function template <class _Sender, class... _Env>, which returns what
      // exec::get_item_types does).
      template <class _Key, class _State, class _Rcvr, class _Item>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __next(_Key, _State &, _Rcvr &__rcvr, _Item &&__item)
        noexcept(noexcept(__rcvr.set_next(static_cast<_Item &&>(__item))))
          -> decltype(__rcvr.set_next(static_cast<_Item &&>(__item)))
      {
        return __rcvr.set_next(static_cast<_Item &&>(__item));
      }

      // Subscribes the item source, keyed by _Key, when the algorithm's sender is subscribed.
      // Like exec::subscribe, it transforms the sender first.
      template <class _Key, class _State, class _Sender, class _Receiver>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __subscribe(_Key, _State &, _Sender &&__sndr, _Receiver __rcvr)
        noexcept(__nothrow_callable<transform_sender_t, _Sender, env_of_t<_Receiver> const &>
                 && __nothrow_callable<__subscribe_::__subscribe_t,
                                       transform_sender_result_t<_Sender, env_of_t<_Receiver>>,
                                       _Receiver>)
          -> __subscribe_result_t<transform_sender_result_t<_Sender, env_of_t<_Receiver>>,
                                  _Receiver>
      {
        auto &&__env      = STDEXEC::get_env(__rcvr);
        auto &&__tfx_sndr = STDEXEC::transform_sender(static_cast<_Sender &&>(__sndr), __env);
        return STDEXEC::__subscribe(static_cast<decltype(__tfx_sndr) &&>(__tfx_sndr),
                                    static_cast<_Receiver &&>(__rcvr));
      }

      // The environment of the child or nested operation keyed by _Key, given the sender
      // and the environment of the receiver connected to it. The environment is forwarded,
      // so that the result's type is the one __get_env returns at run time (where the
      // receiver's environment is whatever get_env returns).
      template <class _Key, class _Sender, class _Env>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __env_for(_Key, _Sender const &, _Env &&__env) noexcept -> _Env
      {
        return static_cast<_Env &&>(__env);
      }

      // The same environment, at run time
      template <class _Key, class _State>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __get_env(_Key, _State const &__state) noexcept -> decltype(auto)
      {
        return STDEXEC::get_env(__state.__rcvr_);
      }

      // The type of the state, which the facade makes from the sender and the
      // receiver (see __state_type_t). The pack is __subscribing_t if the
      // sender is subscribed, and otherwise empty.
      template <class _Sender, class _Receiver, class... _Subscribing>
      using __state_type = __basic_state<_Receiver, __decay_t<__data_of_t<_Sender>>>;

      template <class _State, class _Children>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __start(_State &, _Children &__children) noexcept
      {
        return __children.__start_all();
      }

      template <class _Key, class _State, class _Tag, class... _Args>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __complete(_Key,
                                       _State &__state,
                                       _Tag    __tag,
                                       _Args &&...__args) noexcept
      {
        return __facade::__send(__state.__rcvr_, __tag, static_cast<_Args &&>(__args)...);
      }
    };

    // The defaults, except that the children see the receiver's environment
    // forwarded (FWD-ENV), as the standard's default get-env gives it to them.
    // An algorithm that gives other keys environments of their own declares
    // these hooks with using-declarations, so that its own do not hide them.
    STDEXEC_MODULE_EXPORT_AUTHORING
    struct __forwarding_defaults : __defaults
    {
      using __defaults::__env_for;
      using __defaults::__get_env;

      template <std::size_t _Idx, class _Sender, class _Env>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __env_for(__child<_Idx>, _Sender const &, _Env &&__env) noexcept
        -> __fwd_env_t<_Env>
      {
        return __fwd_env(static_cast<_Env &&>(__env));
      }

      // (The receiver's environment may be a reference to a forwarding
      // environment, which __fwd_env returns as it is.)
      template <std::size_t _Idx, class _State>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __get_env(__child<_Idx>, _State const &__state) noexcept
        -> decltype(auto)
      {
        return __fwd_env(STDEXEC::get_env(__state.__rcvr_));
      }
    };
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
