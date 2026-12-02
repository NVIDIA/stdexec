/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2025 Robert Leahy. All rights reserved.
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

#include "../stdexec/__detail/__storage_for_completion_signatures.hpp"
#include "matching_completion_signature.hpp"

#include "../stdexec/__detail/__prologue.hpp"

// Reference-aware storage for the completions of an operation (see P4288)
namespace experimental::execution
{
  template <class _Signature>
  using storage_for_completion_signature = STDEXEC::__storage_for_completion_signature<_Signature>;

  using storage_for_completion_signatures_error_policy =
    STDEXEC::__storage_for_completion_signatures_error_policy;

  template <class _Signatures,
            storage_for_completion_signatures_error_policy _Policy =
              storage_for_completion_signatures_error_policy::internalize>
  using storage_for_completion_signatures =
    STDEXEC::__storage_for_completion_signatures<_Signatures, _Policy>;

  template <class _Result, class _Visitor, class _Storage, class... _Storages>
  STDEXEC_ATTRIBUTE(always_inline, host, device)
  constexpr auto visit_stored_completion(_Visitor &&__visitor,
                                         _Storage &&__storage,
                                         _Storages &&...__storages)
    noexcept(noexcept(STDEXEC::__visit_stored_completion<_Result>(
      static_cast<_Visitor &&>(__visitor),
      static_cast<_Storage &&>(__storage),
      static_cast<_Storages &&>(__storages)...))) -> _Result
  {
    return STDEXEC::__visit_stored_completion<_Result>(static_cast<_Visitor &&>(__visitor),
                                                       static_cast<_Storage &&>(__storage),
                                                       static_cast<_Storages &&>(__storages)...);
  }

  template <class _Visitor, class _Storage, class... _Storages>
  STDEXEC_ATTRIBUTE(always_inline, host, device)
  constexpr auto visit_stored_completion(_Visitor &&__visitor,
                                         _Storage &&__storage,
                                         _Storages &&...__storages)
    noexcept(noexcept(STDEXEC::__visit_stored_completion(static_cast<_Visitor &&>(__visitor),
                                                         static_cast<_Storage &&>(__storage),
                                                         static_cast<_Storages &&>(__storages)...)))
      -> decltype(STDEXEC::__visit_stored_completion(static_cast<_Visitor &&>(__visitor),
                                                     static_cast<_Storage &&>(__storage),
                                                     static_cast<_Storages &&>(__storages)...))
  {
    return STDEXEC::__visit_stored_completion(static_cast<_Visitor &&>(__visitor),
                                              static_cast<_Storage &&>(__storage),
                                              static_cast<_Storages &&>(__storages)...);
  }

}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
