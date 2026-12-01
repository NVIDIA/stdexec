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
#  include "../sequence_senders.hpp"

#  include "../../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  //////////////////////////////////////////////////////////////////////////////
  // __sequence_algorithm
  //
  // The facade algorithm of a sequence sender whose operation does not fit the facade's
  // handlers, and so is the algorithm's own. The facade provides the sender: a product type
  // of its tag, its data and its children, which can be customized by domain. The tag, a
  // class like any sender's, provides the rest with static member functions:
  //
  //   get_completion_signatures<Sender, Env...>()
  //   get_item_types<Sender, Env...>()
  //   subscribe(sender, receiver)
  //   get_env(sender)                  (optional)
  //
  // The sender is always a sequence sender, and cannot be connected.
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Tag>
  struct __sequence_algorithm : STDEXEC::__facade::__defaults
  {
    static constexpr bool __always_sequence  = true;
    static constexpr bool __own_subscribe    = true;
    static constexpr bool __supports_connect = false;

    template <class _Sender, class... _Env>
    static consteval auto __get_completion_signatures()
    {
      return _Tag::template get_completion_signatures<_Sender, _Env...>();
    }

    template <class _Sender, class... _Env>
    static consteval auto __get_item_types()
    {
      return _Tag::template get_item_types<_Sender, _Env...>();
    }

    template <class _Sender>
    static constexpr auto __get_attrs(_Sender const & __sndr) noexcept
    {
      if constexpr (requires { _Tag::get_env(__sndr); })
        return _Tag::get_env(__sndr);
      else
        return STDEXEC::env<>();
    }

    template <class _Sender, class _Receiver>
    static constexpr auto __subscribe_self(_Sender&& __sndr, _Receiver __rcvr) noexcept(
      noexcept(_Tag::subscribe(static_cast<_Sender&&>(__sndr), static_cast<_Receiver&&>(__rcvr))))
      -> decltype(_Tag::subscribe(static_cast<_Sender&&>(__sndr), static_cast<_Receiver&&>(__rcvr)))
    {
      return _Tag::subscribe(static_cast<_Sender&&>(__sndr), static_cast<_Receiver&&>(__rcvr));
    }
  };
}  // namespace experimental::execution

namespace exec = experimental::execution;

#  include "../../stdexec/__detail/__epilogue.hpp"
#endif
