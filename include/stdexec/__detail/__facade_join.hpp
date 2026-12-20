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
#  include "__completion_behavior.hpp"
#  include "__concepts.hpp"
#  include "__domain.hpp"
#  include "__meta.hpp"
#  include "__typeinfo.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstdint>
#    include <type_traits>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __facade
  {

    ////////////////////////////////////////////////////////////////////////////////////////
    // Attribute derivation: resolve each provenance to a (behavior, domain, scheduler
    // expression) triple, then join over the events of a channel.
    using __behavior_t = __completion_behavior::__behavior;

    // NOT consteval: Clang 16 rejects the calls to __seq and __join in the static data
    // member initializers below ("cannot take address of consteval function").

    // Run one thing, then (from its completion) another: may complete inline only if
    // both may; may be asynchronous or non-affine if either may.
    constexpr auto __seq(__behavior_t __first, __behavior_t __second) noexcept -> __behavior_t
    {
      constexpr auto __inline_bit = std::uint8_t(__completion_behavior::__inline_);
      auto const     __a          = static_cast<std::uint8_t>(__first);
      auto const     __b          = static_cast<std::uint8_t>(__second);
      return static_cast<__behavior_t>(((__a | __b) & ~__inline_bit) | (__a & __b & __inline_bit));
    }

    // One of several things: the union of the possibilities.
    template <class... _Bs>
    constexpr auto __join(_Bs... __bs) noexcept -> __behavior_t
    {
      return static_cast<__behavior_t>((std::uint8_t(0) | ... | static_cast<std::uint8_t>(__bs)));
    }

    // Domains are compile-time information, so a channel whose completions can happen in
    // several domains reports all of them.
    template <class _Domain>
    struct __leaf_domains
    {
      using __t = __mlist<_Domain>;
    };

    template <class... _Domains>
    struct __leaf_domains<indeterminate_domain<_Domains...>>
    {
      using __t = __mcall<__mconcat<>, typename __leaf_domains<_Domains>::__t...>;
    };

    template <class _Domains>
    struct __domain_of_list
    {
      using __t = void;  // no domains: unknown
    };

    template <class _Domain>
    struct __domain_of_list<__mlist<_Domain>>
    {
      using __t = _Domain;
    };

    // Several domains: their common type, if they have one (when one is a base of the
    // others), and otherwise all of them.
    template <class... _Domains>
    consteval auto __domain_of_several() noexcept
    {
      if constexpr (__mcallable_q<std::common_type_t, _Domains...>)
        return __mtype<std::common_type_t<_Domains...>>();
      else
        return __mtype<__detail::__make_domain_t<_Domains...>>();
    }

    template <class _D0, class _D1, class... _Ds>
    struct __domain_of_list<__mlist<_D0, _D1, _Ds...>>
    {
      using __t = decltype(__facade::__domain_of_several<_D0, _D1, _Ds...>())::__t;
    };

    template <class... _Domains>
    using __domain_join_t = __domain_of_list<
      __mcall<__mconcat<__munique<>>, typename __leaf_domains<_Domains>::__t...>>::__t;
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
