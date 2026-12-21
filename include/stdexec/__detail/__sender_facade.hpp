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
#  include "__completion_signatures_of.hpp"
#  include "__diagnostics.hpp"
#  include "__facade_attrs.hpp"     // IWYU pragma: export
#  include "__facade_ctx.hpp"       // IWYU pragma: export
#  include "__facade_defaults.hpp"  // IWYU pragma: export
#  include "__facade_effects.hpp"   // IWYU pragma: export
#  include "__facade_fwd.hpp"       // IWYU pragma: export
#  include "__facade_helpers.hpp"   // IWYU pragma: export
#  include "__facade_join.hpp"      // IWYU pragma: export
#  include "__facade_opstate.hpp"   // IWYU pragma: export
#  include "__facade_receiver.hpp"  // IWYU pragma: export
#  include "__facade_resolve.hpp"   // IWYU pragma: export
#  include "__facade_walk.hpp"      // IWYU pragma: export
#  include "__meta.hpp"
#  include "__receivers.hpp"
#  include "__sender_concepts.hpp"
#  include "__subscribe.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"
#  include "__utility.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#  endif

// The sender facade: a way to write a sender algorithm so that its completion
// signatures and its completion attributes (domain, behavior, scheduler) are
// derived from the code that performs its completions, rather than computed
// separately by hand. See MAINTAINERS.md for a guide to writing an algorithm.
//
// The design:
//
//   1. Effects. Algorithms complete with `__send`, which returns an *effect
//      token* -- a type that records what was done. A handler
//      returns the tokens of everything it did synchronously: `_Tag(_Args...)`
//      for a completion, `__starts<_Key>` for starting a child or nested
//      operation. Branches that complete differently are joined with
//      combinators (`__choose`, `__when`, `__visit`, `__set_value_from`) whose
//      result is the union of their branches' tokens.
//
//   2. Provenance. The facade owns every *trigger* -- `start()` and the
//      receivers of all child and nested operations -- so it knows where each
//      effect happened: `__from_start`, or `__via<_Key, _Tag, _Src>`, meaning
//      "inside nested op _Key's _Tag completion, where _Key was started from
//      _Src". The algorithm never mentions domains, schedulers, or behaviors.
//
//   3. Derivation. A consteval walk from `start()` through the tokens yields
//      the set of (signature, provenance) events. The completion signatures
//      are the event signatures. The attributes of a channel are a join over
//      the provenance of that channel's events, computed lazily when the
//      attributes are queried, so completion *schedulers* (runtime values)
//      work too:
//        - behavior:  join over the provenances; `__via` composes sequentially
//        - domain:    the one domain, or indeterminate_domain<all of them>
//        - scheduler: reported only if every event on the channel gets its
//                     scheduler from the same place (as events from a nested
//                     facade sender's completions of different kinds do, if
//                     it gets their schedulers from the same place)
//      The walk and the joins are consteval functions that compute with
//      values: a type is passed as an __mtype<T>, a list of types as a
//      __list<Ts...>, and the walk's context as a class of static consteval
//      functions (see __facade_join.hpp and __facade_ctx.hpp).
//
//   4. Type errors. The walk *evaluates* each nested sender's
//      get_completion_signatures, so an ill-typed child fails the walk the
//      way it fails any other algorithm: by throwing when constexpr exceptions
//      are available, or by returning an __mexception otherwise. Children are
//      checked before any state type is computed, because state types may
//      depend on the children's completions. A handler (or `__state_type`)
//      that finds its own inputs ill-typed returns a token (or state type)
//      holding an __mexception, which the walk raises the same way. The
//      attributes are gated on the walk being a constant expression, so an
//      ill-typed sender has no completion attributes rather than causing hard
//      errors.
//
//   5. Environment dependence. A sender whose completions depend on its
//      environment is *dependent*: asked how it completes without one, it
//      reports dependent_sender_error. The walk asks the children without an
//      environment when it has none, so a dependent child makes its parent
//      dependent. An algorithm whose own completions depend on the
//      environment opts in by defining
//        template <class _Sender> static constexpr bool __depends_on_env = true;
//
// A facade algorithm is a class that derives from `__facade::__defaults` (or
// `__facade::__forwarding_defaults`) and overrides the hooks it needs. Its
// senders are `__facade::__sender`s, products of a tag, the algorithm's data,
// and its children, and `__facade::__algorithm` maps the tag to the algorithm:
//
//   template <>
//   struct __facade::__algorithm<then_t> : __upon::__algo<then_t, set_value_t>
//   {};
//
//   auto sndr = __facade::__sender{then_t(), fn, child};

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {
    ////////////////////////////////////////////////////////////////////////////////////////
    // The senders of facade algorithms

    // The attributes of a sender: the ones that the facade derives, unless the algorithm
    // gives them itself with a hook `__get_attrs(sndr)`
    template <class _Algo, class _Sender>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __attrs_of(_Sender const &__sndr) noexcept -> decltype(auto)
    {
      if constexpr (requires { _Algo::__get_attrs(__sndr); })
        return _Algo::__get_attrs(__sndr);
      else
        return __attrs<_Algo, _Sender>{__sndr};
    }

    // The completion signatures of a sender: the ones that the facade derives, unless the
    // algorithm gives them itself with a hook `__get_completion_signatures<Sender, Env...>()`.
    // If the sender does not type-check, this throws (or returns) the walk's error.
    //
    // Like a sender's get_completion_signatures (see STDEXEC::get_completion_signatures), the
    // hook may instead return a std::meta::info reflecting a completion_signatures
    // specialization (P4357). It is returned unchanged, so that get_completion_signatures
    // splices it, and propagates what its evaluation throws.
    template <class _Algo, class _Sender, class... _Env>
    consteval auto __completion_signatures_of()
    {
      if constexpr (requires { _Algo::template __get_completion_signatures<_Sender, _Env...>(); })
      {
        return _Algo::template __get_completion_signatures<_Sender, _Env...>();
      }
      else
      {
        auto __events = __facade::__walk<__ctx<_Algo, _Sender, _Env...>>();
        STDEXEC_IF_OK(__events)
        {
          return __facade::__signatures_of(__events);
        }
      }
    }

    // Like the senders of the standard algorithms, a facade sender is a product type of its
    // tag, its data, and its children:
    //
    //   auto& [tag, data, ...children] = sndr;
    //
    // An algorithm can give its senders a name of their own with a type derived from this.
    // Such a sender is seen, by the algorithm's hooks, as a __sender.
    template <class _Tag, class _Data, class... _Child>
    struct __sender : __tuple<_Tag, _Data, _Child...>
    {
      // It is a sequence sender if its item source is (see __defaults::__item_source), or
      // the algorithm says it always is (see __defaults::__always_sequence).
      using sender_concept =
        __if_c<__algorithm<_Tag>::__always_sequence
                 || __facade::__is_sequence_sender<_Child...>(
                   static_cast<__item_source_t<__algorithm<_Tag>, __sender> const *>(nullptr)),
               __sequence_sender_tag,
               sender_tag>;
      using __tag_t      = _Tag;
      using __data_t     = _Data;
      using __children_t = __mlist<_Child...>;

      template <std::size_t _Idx>
      using __child_t = __m_at_c<_Idx, _Child...>;

      template <class _Self, class _Receiver>
      using __opstate_t = __opstate<__algorithm<_Tag>, __copy_cvref_t<_Self, __sender>, _Receiver>;

      template <class _Self, class _Receiver>
      using __subscribe_opstate_t =
        __opstate<__algorithm<_Tag>, __copy_cvref_t<_Self, __sender>, _Receiver, __subscribing_t>;

      // The items of a sequence sender, for exec::get_item_types
      template <class _Self, class... _Env>
      using __item_types_from_t =
        __facade::__item_types_from<__algorithm<_Tag>,
                                    __copy_cvref_t<_Self, __sender>,
                                    __item_source_t<__algorithm<_Tag>, __sender>,
                                    _Env...>::__t;

      // The items of a sequence sender whose algorithm describes them itself (see
      // __defaults::__next). They are found before the item source's.
      template <class _Self, class... _Env>
        requires requires {
          __algorithm<_Tag>::template __get_item_types<__copy_cvref_t<_Self, __sender>, _Env...>();
        }
      static consteval auto get_item_types()
      {
        return __algorithm<_Tag>::template __get_item_types<__copy_cvref_t<_Self, __sender>,
                                                            _Env...>();
      }

      STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
      constexpr auto get_env() const & noexcept -> decltype(auto)
      {
        return __facade::__attrs_of<__algorithm<_Tag>>(*this);
      }

      // the attributes refer back to the sender
      constexpr auto get_env() const && = delete;

      template <class _Self, class... _Env>
      static consteval auto get_completion_signatures()
      {
        static_assert(STDEXEC_IS_BASE_OF(__sender, __decay_t<_Self>));
        return __facade::__completion_signatures_of<__algorithm<_Tag>,
                                                    __copy_cvref_t<_Self, __sender>,
                                                    _Env...>();
      }

      // (A sender that is always a sequence sender can only be subscribed: see
      // __defaults::__always_sequence.)
      template <class _Self, receiver _Receiver>
        requires(!__algorithm<_Tag>::__always_sequence)
             && sender_in<__copy_cvref_t<_Self, __sender>, env_of_t<_Receiver>>
      STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
      constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(connect)(this _Self &&__self, _Receiver __rcvr)
        noexcept(__opstate_t<_Self, _Receiver>::__nothrow_v) -> __opstate_t<_Self, _Receiver>
      {
        return __opstate_t<_Self, _Receiver>(STDEXEC::__c_upcast<__sender>(
                                               static_cast<_Self &&>(__self)),
                                             static_cast<_Receiver &&>(__rcvr));
      }
      STDEXEC_EXPLICIT_THIS_END(connect)

      // NOT TO SPEC: A sequence sender is subscribed like this, by
      // exec::subscribe (via STDEXEC::__subscribe)
      template <class _Self, receiver _Receiver>
        requires __sequence_sender_tagged<_Self>
              && sender_in<__copy_cvref_t<_Self, __sender>, env_of_t<_Receiver>>
      STDEXEC_ATTRIBUTE(nodiscard, always_inline)
      constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(subscribe)(this _Self &&__self, _Receiver __rcvr)
        noexcept(__subscribe_opstate_t<_Self, _Receiver>::__nothrow_v)
          -> __subscribe_opstate_t<_Self, _Receiver>
      {
        return __subscribe_opstate_t<_Self, _Receiver>(STDEXEC::__c_upcast<__sender>(
                                                         static_cast<_Self &&>(__self)),
                                                       static_cast<_Receiver &&>(__rcvr));
      }
      STDEXEC_EXPLICIT_THIS_END(subscribe)
    };

    template <class _Tag, class _Data = __, class... _Child>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    __sender(_Tag, _Data, _Child...) -> __sender<_Tag, _Data, _Child...>;
  }  // namespace __facade
}  // namespace STDEXEC

#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
