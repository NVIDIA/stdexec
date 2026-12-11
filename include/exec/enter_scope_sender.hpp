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

#include <concepts>
#include <type_traits>
#include <utility>

#include "../stdexec/execution.hpp"
#include "exit_scope_sender.hpp"

namespace experimental::execution
{

  template <typename Sender>
  concept enter_scope_sender = ::STDEXEC::sender<Sender>;

  namespace detail::exit_scope_sender_of
  {

    template <typename Signature>
    struct value_signatures
    {
      using type = ::STDEXEC::__mlist<>;
    };
    template <typename... Args>
    struct value_signatures<::STDEXEC::set_value_t(Args...)>
    {
      using type = ::STDEXEC::__mlist<::STDEXEC::set_value_t(Args...)>;
    };

    template <typename Env, typename ValueSignatures>
    struct impl
    {};
    //  The sole value completion of an enter scope sender sends the exit scope
    //  sender (its other completions are errors and stopped, which are not
    //  constrained)
    template <typename Env, typename Sender>
      requires ::exec::exit_scope_sender_in<Sender, Env>
    struct impl<Env, ::STDEXEC::__mlist<::STDEXEC::set_value_t(Sender)>>
    {
      using type = Sender;
    };

    template <typename Env, typename Signatures>
    struct for_signatures;
    template <typename Env, typename... Signatures>
    struct for_signatures<Env, ::STDEXEC::completion_signatures<Signatures...>>
      : impl<Env,
             ::STDEXEC::__mcall<::STDEXEC::__mconcat<>,
                                typename value_signatures<Signatures>::type...>>
    {};

  }  // namespace detail::exit_scope_sender_of

  template <enter_scope_sender Constructor, typename Env>
  using exit_scope_sender_of_t = detail::exit_scope_sender_of::for_signatures<
    Env,
    ::STDEXEC::completion_signatures_of_t<Constructor, Env>>::type;

  template <typename Sender, typename Env>
  concept enter_scope_sender_in = enter_scope_sender<Sender> && ::STDEXEC::sender_in<Sender, Env>
                               && requires { typename exit_scope_sender_of_t<Sender, Env>; };

}  // namespace experimental::execution

namespace exec = experimental::execution;
