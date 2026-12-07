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

#include <exec/matching_completion_signature.hpp>

#include <stdexec/execution.hpp>

#include <concepts>
#include <exception>

namespace ex = STDEXEC;

namespace
{

  struct base
  {};

  struct derived : base
  {};

  using signatures = ex::completion_signatures<ex::set_value_t(int),
                                               ex::set_value_t(base),
                                               ex::set_value_t(derived &),
                                               ex::set_error_t(std::exception_ptr),
                                               ex::set_stopped_t()>;

  static_assert(
    std::same_as<exec::matching_completion_signature_t<signatures, ex::set_value_t, int>,
                 ex::set_value_t(int)>);
  static_assert(
    std::same_as<exec::matching_completion_signature_t<signatures, ex::set_value_t, int &&>,
                 ex::set_value_t(int)>);
  static_assert(
    std::same_as<
      exec::matching_completion_signature_t<signatures, ex::set_error_t, std::exception_ptr>,
      ex::set_error_t(std::exception_ptr)>);
  static_assert(std::same_as<exec::matching_completion_signature_t<signatures, ex::set_stopped_t>,
                             ex::set_stopped_t()>);
  static_assert(
    std::same_as<exec::matching_completion_signature_t<signatures, ex::set_value_t, derived &>,
                 ex::set_value_t(derived &)>);
  static_assert(
    std::same_as<exec::matching_completion_signature<signatures, ex::set_value_t, int>::type,
                 ex::set_value_t(int)>);

  static_assert(exec::has_matching_completion_signature_v<signatures, ex::set_value_t, int>);
  static_assert(exec::has_matching_completion_signature<signatures, ex::set_value_t, int>::value);
  static_assert(!exec::has_matching_completion_signature_v<signatures, ex::set_value_t, int, int>);
  static_assert(
    !exec::has_matching_completion_signature<signatures, ex::set_value_t, int, int>::value);
  static_assert(!exec::has_matching_completion_signature_v<signatures, ex::set_error_t, int>);
  static_assert(!exec::has_matching_completion_signature_v<signatures, ex::set_value_t, derived>);
  static_assert(!exec::has_matching_completion_signature_v<
                ex::completion_signatures<ex::set_value_t(int), ex::set_value_t(int &&)>,
                ex::set_value_t,
                int>);

  using const_rvalue_signatures =
    ex::completion_signatures<ex::set_value_t(int), ex::set_value_t(int const &&)>;

  static_assert(
    std::same_as<
      exec::matching_completion_signature_t<const_rvalue_signatures, ex::set_value_t, int>,
      ex::set_value_t(int)>);
  static_assert(
    std::same_as<
      exec::matching_completion_signature_t<const_rvalue_signatures, ex::set_value_t, int &&>,
      ex::set_value_t(int)>);
  static_assert(
    std::same_as<
      exec::matching_completion_signature_t<const_rvalue_signatures, ex::set_value_t, int const &&>,
      ex::set_value_t(int const &&)>);
  static_assert(
    std::same_as<
      exec::matching_completion_signature_t<const_rvalue_signatures, ex::set_value_t, int const>,
      ex::set_value_t(int const &&)>);
  static_assert(!exec::has_matching_completion_signature_v<const_rvalue_signatures,
                                                           ex::set_value_t,
                                                           int const &>);

}  // namespace
