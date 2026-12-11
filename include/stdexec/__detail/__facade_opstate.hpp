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
#  include "__domain.hpp"
#  include "__facade_effects.hpp"
#  include "__facade_fwd.hpp"
#  include "__facade_receiver.hpp"
#  include "__meta.hpp"
#  include "__receivers.hpp"
#  include "__tuple.hpp"
#  include "__utility.hpp"
#  include "__variant.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    template <std::size_t... _Is>
    auto __starts_all_impl(__indices<_Is...>) -> __effects<__starts<__child<_Is>>...>;

    template <std::size_t _Np>
    using __starts_all_t = decltype(__facade::__starts_all_impl(__make_indices<_Np>()));

    // The handle through which __start starts the children
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <std::size_t _Np, class _Ops>
    struct __children_ref
    {
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto __start_all() noexcept -> __starts_all_t<_Np>
      {
        if constexpr (!__same_as<_Ops, void>)  // _Ops is void during type-level analysis
        {
          STDEXEC::__apply([](auto &...__ops) noexcept { (STDEXEC::start(__ops), ...); }, *__ops_);
        }
        return {};
      }

      _Ops *__ops_;
    };

    // When an algorithm's sender is subscribed, the facade names the
    // algorithm's state as __state_type<Sender, Receiver, __subscribing_t>. An
    // algorithm that connects its item source itself (see __connects_children)
    // gives that state another type, which subscribes the item source instead
    // (as __sequence does).
    //
    // An operation takes the subscription as a pack, _Subscribing..., which is empty unless
    // the sender is subscribed, so that a connected operation's types are the same as if
    // there were no subscribing. (Flags with the operation's types as arguments would be
    // variables, with symbols whose names repeat those types.)
    STDEXEC_MODULE_EXPORT_AUTHORING
    struct __subscribing_t
    {};

    // The type of the algorithm's state, which the algorithm names with an
    // alias, __state_type<Sender, Receiver, Subscribing...> (by default, a
    // __basic_state). The facade makes the state from the sender and the
    // receiver, as __state_type(sndr, rcvr).
    //
    // The walk needs only the type, and gets it from the alias, so it never
    // asks whether making the state can throw: that would name the operations
    // that the state holds. (So an alias must not ask either.) An algorithm
    // reports a type error by naming an __mexception as its state type.
#  if STDEXEC_NVCC()
    // (nvcc's front end crashes on an alias template that names the algorithm's
    // alias directly, so there it is named through a class.)
    template <class _Algo, class _Sender, class _Receiver, class... _Subscribing>
    struct __state_type_of
    {
      using __t = _Algo::template __state_type<_Sender, _Receiver, _Subscribing...>;
    };

    template <class _Algo, class _Sender, class _Receiver, class... _Subscribing>
    using __state_type_t = __state_type_of<_Algo, _Sender, _Receiver, _Subscribing...>::__t;
#  else
    template <class _Algo, class _Sender, class _Receiver, class... _Subscribing>
    using __state_type_t = _Algo::template __state_type<_Sender, _Receiver, _Subscribing...>;
#  endif

    // Is the child keyed by __child<_Idx> subscribed? It is if it is the item source of the
    // sender, of type _Sender, and the sender is subscribed.
    template <class _Algo, class _Sender, std::size_t _Idx, class... _Subscribing>
    concept __subscribes_child = (sizeof...(_Subscribing) != 0)
                              && __same_as<__child<_Idx>, __item_source_t<_Algo, _Sender>>;

    struct __walk_op
    {
      using operation_state_concept = operation_state_tag;

      STDEXEC_ATTRIBUTE(host, device)
      constexpr void start() & noexcept {}
    };

    template <bool _Walking>
    struct __op_or_walk_op
    {
      template <template <class...> class _Fn, class... _Args>
      using __f = _Fn<_Args...>;
    };

    template <>
    struct __op_or_walk_op<true>
    {
      template <template <class...> class _Fn, class... _Args>
      using __f = __walk_op;
    };

    // Is the state's receiver an archetype, as it is in a walk? Then the state's operations
    // are never made or started (the state is for a walk, or for asking whether connecting
    // can throw), so it holds placeholders for them. (Whether making the state can throw is
    // still asked of the real operations.)
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Rcvr>
    concept __walking_receiver = __std::derived_from<_Rcvr, __receiver_archetype_base>;

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Rcvr, template <class...> class _Fn, class... _Args>
    using __state_op_t = __op_or_walk_op<__walking_receiver<_Rcvr>>::template __f<_Fn, _Args...>;

    template <bool _Walking>
    struct __state_op_maker
    {
      template <class _Fn, class... _Args>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __make(_Fn &&__fn, _Args &&...__args)
        noexcept(__nothrow_callable<_Fn, _Args...>) -> __call_result_t<_Fn, _Args...>
      {
        return static_cast<_Fn &&>(__fn)(static_cast<_Args &&>(__args)...);
      }

      template <std::size_t... _Idx, class _Storage, class _Fn, class... _Args>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __emplace(_Storage &__storage, _Fn &&__fn, _Args &&...__args)
        noexcept(__nothrow_callable<_Fn, _Args...>) -> decltype(auto)
      {
        return __storage.template __emplace_from<_Idx...>(static_cast<_Fn &&>(__fn),
                                                          static_cast<_Args &&>(__args)...);
      }
    };

    template <>
    struct __state_op_maker<true>
    {
      template <class _Fn, class... _Args>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __make(_Fn &&, _Args &&...) noexcept -> __walk_op
      {
        return {};
      }

      template <std::size_t... _Idx, class _Storage, class _Fn, class... _Args>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __emplace(_Storage &__storage, _Fn &&, _Args &&...) noexcept
        -> decltype(auto)
      {
        return __storage.template __emplace_from<_Idx...>([]() noexcept { return __walk_op(); });
      }
    };

    // Makes an operation for a member of an algorithm's state whose type is
    // __state_op_t<_Rcvr, ...>, as __fn(__args...) does (__fn is usually STDEXEC::connect),
    // unless the state is for a walk: then it returns the placeholder without calling __fn,
    // so the operation's type is never computed. (The arguments are still written, but a
    // walk's state is never constructed, so they are never evaluated.)
    //
    //   , __op_(__facade::__make_state_op<_Receiver>(STDEXEC::connect,
    //                                                STDEXEC::schedule(__sch),
    //                                                __sched_rcvr_t{this}))
    //
    // __emplace_state_op does the same for a member that holds the operation in an
    // __optional or a __variant (with __emplace_from), and returns a reference to it. To
    // emplace a __variant's alternative by its index, give the index after _Rcvr.
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Rcvr, class _Fn, class... _Args>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __make_state_op(_Fn &&__fn, _Args &&...__args) noexcept(noexcept(
      __state_op_maker<__walking_receiver<_Rcvr>>::__make(static_cast<_Fn &&>(__fn),
                                                          static_cast<_Args &&>(__args)...)))
      -> decltype(auto)
    {
      return __state_op_maker<__walking_receiver<_Rcvr>>::__make(static_cast<_Fn &&>(__fn),
                                                                 static_cast<_Args &&>(__args)...);
    }

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Rcvr, std::size_t... _Idx, class _Storage, class _Fn, class... _Args>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __emplace_state_op(_Storage &__storage, _Fn &&__fn, _Args &&...__args)
      noexcept(noexcept(__state_op_maker<__walking_receiver<_Rcvr>>::template __emplace<_Idx...>(
        __storage,
        static_cast<_Fn &&>(__fn),
        static_cast<_Args &&>(__args)...))) -> decltype(auto)
    {
      return __state_op_maker<__walking_receiver<_Rcvr>>::template __emplace<_Idx...>(
        __storage,
        static_cast<_Fn &&>(__fn),
        static_cast<_Args &&>(__args)...);
    }

    // The type of the operations that a state holds, as _Lazy::__t (a class that names it, so
    // that it is not instantiated unless used), or _Walk if the state is for a walk.
    template <bool _Walking>
    struct __lazy_state_ops
    {
      template <class _Lazy, class _Walk>
      using __f = _Lazy::__t;
    };

    template <>
    struct __lazy_state_ops<true>
    {
      template <class _Lazy, class _Walk>
      using __f = _Walk;
    };

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Rcvr, class _Lazy, class _Walk>
    using __lazy_state_ops_t =
      __lazy_state_ops<__walking_receiver<_Rcvr>>::template __f<_Lazy, _Walk>;

    // Connects the child keyed by __child<_Idx>, or, if _Subscribes, subscribes it. (A
    // specialization chooses, not constrained overloads: Clang 16 substitutes into a function
    // template's return type before it checks the constraints (see CWG 2369), so it would
    // compute the connecting overload's for an item source that can only be subscribed.)
    //
    // An algorithm that connects its children itself (see __connects_children)
    // subscribes its item source with this when its sender is subscribed and
    // the item source is a sequence sender, as __sequence does.
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, std::size_t _Idx, bool _Subscribes>
    struct __attach_child_fn
    {
      template <class _State, class _Child, class _Rcvr>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr auto operator()(_State &__state, _Child &&__child_sndr, _Rcvr &&__rcvr) const
        STDEXEC_AUTO_RETURN(_Algo::__connect(__child<_Idx>(),
                                             __state,
                                             static_cast<_Child &&>(__child_sndr),
                                             static_cast<_Rcvr &&>(__rcvr)))
    };

    template <class _Algo, std::size_t _Idx>
    struct __attach_child_fn<_Algo, _Idx, true>
    {
      template <class _State, class _Child, class _Rcvr>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr auto operator()(_State &__state, _Child &&__child_sndr, _Rcvr &&__rcvr) const
        STDEXEC_AUTO_RETURN(_Algo::__subscribe(__child<_Idx>(),
                                               __state,
                                               static_cast<_Child &&>(__child_sndr),
                                               static_cast<_Rcvr &&>(__rcvr)))
    };

    template <class _Algo, class _Sender, class _Receiver, class _Indices, class... _Subscribing>
    struct __children_ops;

    // The children's operations. When the algorithm's sender is subscribed, its item source
    // is subscribed, and the other children are connected.
    template <class _Algo, class _Sender, class _Receiver, std::size_t... _Is, class... _Subscribing>
    struct __children_ops<_Algo, _Sender, _Receiver, __indices<_Is...>, _Subscribing...>
    {
      using __state_t = __state_type_t<_Algo, _Sender, _Receiver, _Subscribing...>;

      template <std::size_t _Idx>
      using __receiver_t =
        __facade::__receiver<_Algo,
                             __child<_Idx>,
                             __state_t,
                             __facade::__env_t<_Algo, __child<_Idx>, _Sender, env_of_t<_Receiver>>>;

      template <std::size_t _Idx>
      using __attach_t =
        __attach_child_fn<_Algo, _Idx, __subscribes_child<_Algo, _Sender, _Idx, _Subscribing...>>;

      template <std::size_t _Idx>
      using __op_t = decltype(__attach_t<_Idx>()(__declval<__state_t &>(),
                                                 __declval<__nth_child_of_t<_Sender, _Idx>>(),
                                                 __declval<__receiver_t<_Idx>>()));

      using __t = __tuple<__op_t<_Is>...>;

      // (Not __nothrow, which the Windows SDK defines as a macro.)
      static constexpr bool __nothrow_v =
        (noexcept(__attach_t<_Is>()(__declval<__state_t &>(),
                                    __declval<__nth_child_of_t<_Sender, _Is>>(),
                                    __declval<__receiver_t<_Is>>()))
         && ...);

      // (Unless the sender is subscribed, the children are connected with __connect directly:
      // a function object's call operator would repeat the types of the state and the
      // receiver in the debug information.)
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto
      __connect(_Sender &&__sndr, __state_t &__state) noexcept(__nothrow_v) -> __t
      {
        if constexpr (sizeof...(_Subscribing) != 0)
        {
          return __t{__attach_t<_Is>()(__state,
                                       __facade::__get_child<_Is>(static_cast<_Sender &&>(__sndr)),
                                       __receiver_t<_Is>{&__state})...};
        }
        else
        {
          return __t{_Algo::__connect(__child<_Is>(),
                                      __state,
                                      __facade::__get_child<_Is>(static_cast<_Sender &&>(__sndr)),
                                      __receiver_t<_Is>{&__state})...};
        }
      }
    };

    template <class _Algo, class _Sender>
    inline constexpr std::size_t __connected_children_v = _Algo::__connects_children
                                                          ? __nbr_children_v<_Sender>
                                                          : 0;

    template <class _Algo, class _Sender, class _Receiver, class... _Subscribing>
    using __children_ops_t = __children_ops<_Algo,
                                            _Sender,
                                            _Receiver,
                                            __make_indices<__connected_children_v<_Algo, _Sender>>,
                                            _Subscribing...>;

    // The operation state of a facade sender, which is connected or, if it is a sequence
    // sender, subscribed (see __subscribing_t). The algorithm's state is its
    // base, so that a handler, which is given the state, can reach the
    // children's operations (see __children_of).
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Algo, class _Sender, class _Receiver, class... _Subscribing>
    struct __opstate : __state_type_t<_Algo, _Sender, _Receiver, _Subscribing...>
    {
      using operation_state_concept = operation_state_tag;
      using __state_t               = __state_type_t<_Algo, _Sender, _Receiver, _Subscribing...>;
      using __children_t            = __children_ops_t<_Algo, _Sender, _Receiver, _Subscribing...>;
      using __ops_t                 = __children_t::__t;

      static constexpr bool __nothrow_v =
        __nothrow_constructible_from<__state_t, _Sender, _Receiver> && __children_t::__nothrow_v;

      // The state is made from the sender and the receiver.
      STDEXEC_ATTRIBUTE(host, device)
      constexpr explicit __opstate(_Sender &&__sndr, _Receiver __rcvr) noexcept(__nothrow_v)
        : __state_t(static_cast<_Sender &&>(__sndr), static_cast<_Receiver &&>(__rcvr))
        , __ops_(__children_t::__connect(static_cast<_Sender &&>(__sndr),
                                         static_cast<__state_t &>(*this)))
      {}

      STDEXEC_IMMOVABLE(__opstate);

      STDEXEC_ATTRIBUTE(host, device)
      constexpr void start() & noexcept
      {
        __children_ref<__connected_children_v<_Algo, _Sender>, __ops_t> __children{&__ops_};
        (void) _Algo::__start(static_cast<__state_t &>(*this), __children);
      }

      __ops_t __ops_;
    };

    // The handle of the children that the facade connected, for a handler other
    // than __start that starts them: a nested operation's __complete, which is
    // given only the state. The handler names the algorithm's tag, and the
    // state's sender, receiver and subscription, as the facade named the state:
    //
    //   template <class _Sender, class _Receiver, class... _Subscribing>
    //   static constexpr auto
    //   __complete(__sched_op, __state<_Sender, _Receiver, _Subscribing...>& __state,
    //              set_value_t) noexcept
    //   {
    //     return __facade::__children_of<starts_on_t, _Sender, _Receiver, _Subscribing...>(
    //       __state).__start_all();
    //   }
    //
    // (The tag, not the algorithm: the operation's algorithm is __algorithm<_Tag>,
    // which a class it derives from is not. The sender does not say what the tag
    // is, since a domain's algorithm is walked with the sender it customizes. In a
    // walk there are no operations, and the handle is the walk's: see
    // __walking_receiver.)
    //
    // (_State is deduced, and must be the state that the facade named: the
    // cast checks that. Naming it in the signature would pass the pack to the
    // algorithm's alias before the pack is complete.)
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Tag, class _Sender, class _Receiver, class... _Subscribing, class _State>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto __children_of(_State &__state) noexcept
    {
      using __algo_t                = __algorithm<_Tag>;
      constexpr std::size_t __count = __connected_children_v<__algo_t, _Sender>;
      if constexpr (__walking_receiver<_Receiver>)
      {
        return __children_ref<__count, void>{nullptr};
      }
      else
      {
        using __opstate_t = __opstate<__algo_t, _Sender, _Receiver, _Subscribing...>;
        return __children_ref<__count, typename __opstate_t::__ops_t>{
          &static_cast<__opstate_t &>(__state).__ops_};
      }
    }
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
