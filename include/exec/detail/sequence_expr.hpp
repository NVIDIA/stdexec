/*
 * Copyright (c) 2023 Maikel Nadolski
 * Copyright (c) 2023 NVIDIA Corporation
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

#include "../../stdexec/__detail/__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)
import stdexec;
#else
#  include "../../stdexec/__detail/__env.hpp"
#  include "../../stdexec/__detail/__meta.hpp"
#  include "../../stdexec/__detail/__receivers.hpp"
#  include "../../stdexec/__detail/__subscribe.hpp"
#  include "../../stdexec/__detail/__tuple.hpp"
#  include "../../stdexec/__detail/__type_traits.hpp"
#  include "../../stdexec/__detail/__utility.hpp"

#  include "../../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  //////////////////////////////////////////////////////////////////////////////
  // __sequence_expr
  //
  // A sequence sender whose operation is its tag's own: a product type of its
  // tag, its data and its children,
  //
  //   auto& [tag, data, ...children] = sndr;
  //
  // which a domain can customize by its tag. The tag, a class like any
  // sender's, provides the rest with static member functions:
  //
  //   get_completion_signatures<Sender, Env...>()
  //   get_item_types<Sender, Env...>()
  //   subscribe(sender, receiver)
  //   get_env(sender)                  (optional)
  //
  // They are given the sender as a __sequence_expr. The sender is always a
  // sequence sender, and cannot be connected. A sender can have a name of its
  // own with a type derived from this.
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Tag, class _Data = STDEXEC::__, class... _Child>
  struct __sequence_expr : STDEXEC::__tuple<_Tag, _Data, _Child...>
  {
    using sender_concept = STDEXEC::__sequence_sender_tag;
    using __tag_t        = _Tag;
    using __data_t       = _Data;
    using __children_t   = STDEXEC::__mlist<_Child...>;

    template <class _Self, class... _Env>
    static consteval auto get_completion_signatures()
    {
      return _Tag::template get_completion_signatures<
        STDEXEC::__copy_cvref_t<_Self, __sequence_expr>,
        _Env...>();
    }

    template <class _Self, class... _Env>
    static consteval auto get_item_types()
    {
      return _Tag::template get_item_types<STDEXEC::__copy_cvref_t<_Self, __sequence_expr>,
                                           _Env...>();
    }

    [[nodiscard]]
    constexpr auto get_env() const noexcept
    {
      if constexpr (requires { _Tag::get_env(*this); })
        return _Tag::get_env(*this);
      else
        return STDEXEC::env<>();
    }

    // NOT TO SPEC: A sequence sender is subscribed like this, by
    // exec::subscribe (via STDEXEC::__subscribe)
    template <class _Self, STDEXEC::receiver _Receiver>
    [[nodiscard]]
    constexpr auto
    STDEXEC_EXPLICIT_THIS_BEGIN(subscribe)(this _Self&& __self, _Receiver __rcvr) noexcept(
      noexcept(_Tag::subscribe(STDEXEC::__c_upcast<__sequence_expr>(static_cast<_Self&&>(__self)),
                               static_cast<_Receiver&&>(__rcvr))))
      -> decltype(_Tag::subscribe(
        STDEXEC::__c_upcast<__sequence_expr>(static_cast<_Self&&>(__self)),
        static_cast<_Receiver&&>(__rcvr)))
    {
      return _Tag::subscribe(STDEXEC::__c_upcast<__sequence_expr>(static_cast<_Self&&>(__self)),
                             static_cast<_Receiver&&>(__rcvr));
    }
    STDEXEC_EXPLICIT_THIS_END(subscribe)
  };

  template <class _Tag, class _Data = STDEXEC::__, class... _Child>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
  __sequence_expr(_Tag, _Data, _Child...) -> __sequence_expr<_Tag, _Data, _Child...>;
}  // namespace experimental::execution

namespace exec = experimental::execution;

#  include "../../stdexec/__detail/__epilogue.hpp"
#endif
