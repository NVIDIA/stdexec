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
#    include <cstddef>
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
    // Attribute derivation. The facade derives a sender's completion attributes
    // with consteval functions that compute with values:
    //
    //   * A behavior is a value of an enumeration.
    //   * A domain, and the expression that names a completion scheduler, are
    //     types. Such a type is passed as a value of type __mtype<T>, and
    //     __mtype<void> stands for none.
    //   * A list of types is a value of type __list<Ts...>.
    //   * The events of a walk are a value of type __events<...>, and a
    //     provenance is a value of its type (__from_start, __via<...>).
    //   * The context of a walk (see __ctx) is a class whose static consteval
    //     functions say what is known about the algorithm, its sender and the
    //     environment. It is passed as an explicit template argument.
    //
    // The functions are written to these rules:
    //
    //   * A behavior, a domain and a scheduler expression are each computed by
    //     functions of their own, so that asking for one does not compute the
    //     others.
    //   * A function that decides between cases is a chain of `if constexpr`
    //     statements, not an expression with `&&`, `||` or `?:`. A case that is
    //     not taken is not instantiated, and a condition is evaluated once.
    //     (Clang evaluates the consteval calls of an ordinary expression again
    //     when it analyzes the function for warnings.)
    //   * A return type that is not simple is deduced. (GCC mangles the
    //     signatures of the function templates that it instantiates, and it
    //     cannot mangle a dependent use of a built-in type trait.)
    //   * Where code that is not consteval needs a type (a return type, or the
    //     type of an operation state's member), it names the type of a
    //     function's result: decltype(fn())::__t.
    //
    // This file has the joins: what is known about a completion that happens in
    // one of several ways.
    using __behavior_t = __completion_behavior::__behavior;

    // A list of types
    template <class... _Ts>
    struct __list
    {
      static consteval auto __size() noexcept -> std::size_t
      {
        return sizeof...(_Ts);
      }
    };

    // The elements of several lists, in one list
    template <class... _Lists>
    consteval auto __concat(_Lists...) noexcept -> __mcall<__mconcat<__q<__list>>, _Lists...>
    {
      return {};
    }

    // The elements of a list, each of them once
    template <class... _Ts>
    consteval auto __unique(__list<_Ts...>) noexcept -> __mcall<__munique<__q<__list>>, _Ts...>
    {
      return {};
    }

    // Is the type known? (__mtype<void> stands for none.)
    template <class _Ty>
    consteval auto __known(__mtype<_Ty>) noexcept -> bool
    {
      return !__same_as<_Ty, void>;
    }

    template <class _Ty, class _Uy>
    consteval auto __same(__mtype<_Ty>, __mtype<_Uy>) noexcept -> bool
    {
      return __same_as<_Ty, _Uy>;
    }

    // Does something that completes this way complete where it started?
    consteval auto __is_affine(__behavior_t __behavior) noexcept -> bool
    {
      return !(static_cast<std::uint8_t>(__behavior) & __completion_behavior::__not_affine_);
    }

    // Run one thing, then (from its completion) another: may complete inline
    // only if both may; may be asynchronous or non-affine if either may.
    consteval auto __seq(__behavior_t __first, __behavior_t __second) noexcept -> __behavior_t
    {
      constexpr auto __inline_bit = std::uint8_t(__completion_behavior::__inline_);
      auto const     __a          = static_cast<std::uint8_t>(__first);
      auto const     __b          = static_cast<std::uint8_t>(__second);
      return static_cast<__behavior_t>(((__a | __b) & ~__inline_bit) | (__a & __b & __inline_bit));
    }

    // One of several things: the union of the possibilities. (The join of no
    // behaviors is __behavior_t(), which is not a behavior: nothing completes
    // that way.)
    template <class... _Bs>
    consteval auto __join(_Bs... __bs) noexcept -> __behavior_t
    {
      return static_cast<__behavior_t>((std::uint8_t(0) | ... | static_cast<std::uint8_t>(__bs)));
    }

    // Domains are compile-time information, so a channel whose completions can
    // happen in several domains reports all of them.

    // The domains that a domain stands for: itself, unless it is an
    // indeterminate_domain
    template <class _Domain>
    consteval auto __leaf_domains(__mtype<_Domain>) noexcept -> __list<_Domain>
    {
      return {};
    }

    template <class... _Domains>
    consteval auto __leaf_domains(__mtype<indeterminate_domain<_Domains...>>) noexcept
    {
      return __facade::__concat(__facade::__leaf_domains(__mtype<_Domains>())...);
    }

    // The domain that stands for the domains of a list: none, if there are none
    consteval auto __domain_of(__list<>) noexcept -> __mtype<void>
    {
      return {};
    }

    template <class _Domain>
    consteval auto __domain_of(__list<_Domain>) noexcept -> __mtype<_Domain>
    {
      return {};
    }

    // Several domains: their common type, if they have one (when one is a base
    // of the others), and otherwise all of them.
    template <class _D0, class _D1, class... _Ds>
    consteval auto __domain_of(__list<_D0, _D1, _Ds...>) noexcept
    {
      if constexpr (__mcallable_q<std::common_type_t, _D0, _D1, _Ds...>)
        return __mtype<std::common_type_t<_D0, _D1, _Ds...>>();
      else
        return __mtype<__detail::__make_domain_t<_D0, _D1, _Ds...>>();
    }

    // The domain of a completion that happens in one of several domains. If one
    // of them is not known, neither is the join.
    template <class... _Domains>
    consteval auto __join_domains(__mtype<_Domains>...) noexcept
    {
      if constexpr ((__same_as<_Domains, void> || ...))
        return __mtype<void>();
      else
        return __facade::__domain_of(
          __facade::__unique(__facade::__concat(__facade::__leaf_domains(__mtype<_Domains>())...)));
    }

    // (For attributes that are written by hand.)
    template <class... _Domains>
    using __domain_join_t = decltype(__facade::__join_domains(__mtype<_Domains>()...))::__t;

    // A completion scheduler is a runtime value, so a channel reports one only
    // if all of its completions get their scheduler from the same place: the
    // one scheduler expression that all of them have, or none.
    consteval auto __join_schedulers() noexcept -> __mtype<void>
    {
      return {};
    }

    template <class _Sched, class... _Scheds>
    consteval auto __join_schedulers(__mtype<_Sched> __sched, __mtype<_Scheds>...) noexcept
    {
      if constexpr ((__same_as<_Sched, _Scheds> && ...))
        return __sched;
      else
        return __mtype<void>();
    }
  }  // namespace __facade
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
