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

#include "../stdexec/__detail/__execution_fwd.hpp"

#include "../stdexec/__detail/__completion_signatures.hpp"
#include "../stdexec/__detail/__meta.hpp"

#include <type_traits>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace detail::matching_completion_signature
  {
    template <class Signature>
    struct normalize;

    template <class Tag, class... Args>
    struct normalize<Tag(Args...)>
    {
      using type = Tag(Args&&...);
    };

    template <class... Signatures>
    struct normalize<STDEXEC::completion_signatures<Signatures...>>
    {
      using type = STDEXEC::completion_signatures<typename normalize<Signatures>::type...>;
    };

    template <class Signature>
    using normalize_t = normalize<Signature>::type;

    template <class Signature>
    struct same_normalization
    {
      template <class Other>
      using __f = STDEXEC::__mbool<STDEXEC::__same_as<normalize_t<Other>, normalize_t<Signature>>>;
    };

    template <class Signatures, class Signature>
    struct matching
    {};

    template <class Signature, class... Signatures>
      requires(
        STDEXEC::__mcall<STDEXEC::__mcount_if<same_normalization<Signature>>, Signatures...>::value
        == 1)
    struct matching<STDEXEC::completion_signatures<Signatures...>, Signature>
    {
      using type = STDEXEC::__mcall<
        STDEXEC::__mfind_if<same_normalization<Signature>, STDEXEC::__q<STDEXEC::__mfront>>,
        Signatures...>;
    };
  }  // namespace detail::matching_completion_signature

  template <class Signatures, class Tag, class... Args>
  using matching_completion_signature_t =
    detail::matching_completion_signature::matching<Signatures, Tag(Args&&...)>::type;

  template <class Signatures, class Tag, class... Args>
  inline constexpr bool has_matching_completion_signature_v = requires {
    typename matching_completion_signature_t<Signatures, Tag, Args...>;
  };

  template <class Signatures, class Tag, class... Args>
  struct matching_completion_signature
  {
    using type = matching_completion_signature_t<Signatures, Tag, Args...>;
  };

  template <class Signatures, class Tag, class... Args>
  struct has_matching_completion_signature
    : std::bool_constant<has_matching_completion_signature_v<Signatures, Tag, Args...>>
  {};
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
