/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2026 Robert Leahy. All rights reserved.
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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "__completion_signatures.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <type_traits>
#  endif

#  include "__prologue.hpp"

// The completion signature, of a set of completion signatures, that a completion matches:
// the one that is the same as the completion's once both have their arguments made into
// rvalue references (the arguments of a completion, deduced from a call such as
//
//   template <class... _Args>
//   void set_value(_Args&&...);
//
// are). There is none if no signature, or more than one, matches. See P4288.
//
// (Not standardized: exec:: exposes these under their P4288 names.)

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __mcs
  {
    template <class>
    struct __canonicalize;

    template <class _Tag, class... _Args>
    struct __canonicalize<_Tag(_Args...)>
    {
      using __t = _Tag(_Args &&...);
    };

    template <class _Signature>
    using __canonicalize_t = __canonicalize<_Signature>::__t;

    template <class _Needle, class _Signature>
    inline constexpr bool __is_canonical_match =
      std::is_same_v<__canonicalize_t<_Needle>, __canonicalize_t<_Signature>>;

    template <class _Needle, class _Signatures>
    struct __canonical_match_count;

    template <class _Needle, class... _Signatures>
    struct __canonical_match_count<_Needle, completion_signatures<_Signatures...>>
      : std::integral_constant<std::size_t, (__is_canonical_match<_Needle, _Signatures> + ... + 0)>
    {};

    template <class _Needle, class... _Signatures>
    struct __find_canonical_match;

    template <class _Needle>
    struct __find_canonical_match<_Needle>
    {};

    template <class _Needle, class _Signature, class... _Rest>
    struct __find_canonical_match<_Needle, _Signature, _Rest...>
      : std::conditional_t<__is_canonical_match<_Needle, _Signature>,
                           std::type_identity<_Signature>,
                           __find_canonical_match<_Needle, _Rest...>>
    {};

    template <class _Signatures,
              class _Signature,
              std::size_t _Matches = __canonical_match_count<_Signature, _Signatures>::value>
    struct __matching
    {};

    template <class _Signature, class... _Signatures>
    struct __matching<completion_signatures<_Signatures...>, _Signature, 1>
      : __find_canonical_match<_Signature, _Signatures...>
    {};
  }  // namespace __mcs

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Signatures, class _Tag, class... _Args>
  using __matching_completion_signature_t = __mcs::__matching<_Signatures, _Tag(_Args...)>::type;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Signatures, class _Tag, class... _Args>
  inline constexpr bool __has_matching_completion_signature_v = requires {
    typename __matching_completion_signature_t<_Signatures, _Tag, _Args...>;
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Signatures, class _Tag, class... _Args>
  struct __matching_completion_signature
  {
    using type = __matching_completion_signature_t<_Signatures, _Tag, _Args...>;
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Signatures, class _Tag, class... _Args>
  struct __has_matching_completion_signature
    : std::bool_constant<__has_matching_completion_signature_v<_Signatures, _Tag, _Args...>>
  {};
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
