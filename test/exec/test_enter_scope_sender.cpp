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

#include <exec/enter_scope_sender.hpp>

#include <catch2/catch_all.hpp>
#include <exec/variant_sender.hpp>
#include <stdexec/execution.hpp>

namespace
{

  static_assert(!::exec::enter_scope_sender_in<decltype(::STDEXEC::just()), ::STDEXEC::env<>>);
  static_assert(
    ::exec::enter_scope_sender_in<decltype(::STDEXEC::just(::STDEXEC::just())), ::STDEXEC::env<>>);

  static_assert(
    std::is_same_v<decltype(::STDEXEC::just()),
                   ::exec::exit_scope_sender_of_t<decltype(::STDEXEC::just(::STDEXEC::just())),
                                                  ::STDEXEC::env<>>>);
  static_assert(
    std::is_same_v<decltype(::STDEXEC::just()),
                   ::exec::exit_scope_sender_of_t<
                     ::exec::variant_sender<decltype(::STDEXEC::just(::STDEXEC::just())),
                                            decltype(::STDEXEC::just_stopped())>,
                     ::STDEXEC::env<>>>);

}  // unnamed namespace

namespace
{

  // Errors and stopped completions don't stand in the way
  static_assert(::exec::enter_scope_sender_in<
                ::exec::variant_sender<decltype(::STDEXEC::just(::STDEXEC::just())),
                                       decltype(::STDEXEC::just_error(5))>,
                ::STDEXEC::env<>>);

  // An enter scope sender must have exactly one value completion...
  static_assert(!::exec::enter_scope_sender_in<
                ::exec::variant_sender<decltype(::STDEXEC::just(::STDEXEC::just())),
                                       decltype(::STDEXEC::just(::STDEXEC::just(), 5))>,
                ::STDEXEC::env<>>);

  // ... which sends an exit scope sender
  static_assert(!::exec::enter_scope_sender_in<decltype(::STDEXEC::just(5)), ::STDEXEC::env<>>);

  // Whether it is an exit scope sender in the environment isn't checked, since it may be run in
  // another (it is checked where it's run)
  static_assert(
    ::exec::enter_scope_sender_in<decltype(::STDEXEC::just(::STDEXEC::just(5))), ::STDEXEC::env<>>);
  static_assert(!::exec::exit_scope_sender_in<
                ::exec::exit_scope_sender_of_t<decltype(::STDEXEC::just(::STDEXEC::just(5))),
                                               ::STDEXEC::env<>>,
                ::STDEXEC::env<>>);

}  // unnamed namespace

namespace
{

  // Without an environment (the senders are non-dependent)
  static_assert(::exec::enter_scope_sender_in<decltype(::STDEXEC::just(::STDEXEC::just()))>);
  static_assert(!::exec::enter_scope_sender_in<decltype(::STDEXEC::just())>);
  static_assert(
    std::is_same_v<decltype(::STDEXEC::just()),
                   ::exec::exit_scope_sender_of_t<decltype(::STDEXEC::just(::STDEXEC::just()))>>);

  // A dependent sender is not an enter scope sender without an environment
  static_assert(
    !::exec::enter_scope_sender_in<decltype(::STDEXEC::read_env(::STDEXEC::get_stop_token))>);

}  // unnamed namespace
