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

#include "../stdexec/__detail/__matching_completion_signature.hpp"

#include "../stdexec/__detail/__prologue.hpp"

// The completion signature that a completion matches (see P4288)
namespace experimental::execution
{
  template <class _Signatures, class _Tag, class... _Args>
  using matching_completion_signature_t =
    STDEXEC::__matching_completion_signature_t<_Signatures, _Tag, _Args...>;

  template <class _Signatures, class _Tag, class... _Args>
  inline constexpr bool has_matching_completion_signature_v =
    STDEXEC::__has_matching_completion_signature_v<_Signatures, _Tag, _Args...>;

  template <class _Signatures, class _Tag, class... _Args>
  using matching_completion_signature =
    STDEXEC::__matching_completion_signature<_Signatures, _Tag, _Args...>;

  template <class _Signatures, class _Tag, class... _Args>
  using has_matching_completion_signature =
    STDEXEC::__has_matching_completion_signature<_Signatures, _Tag, _Args...>;
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
