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

#include "../stdexec/execution.hpp"
#include "exit_scope_sender.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  template <class Sender>
  concept enter_scope_sender = STDEXEC::sender<Sender>;

  namespace detail::enter_scope_sender
  {
    template <class... Values>
    struct exit_scope_sender_of
    {};

    template <class Sender>
      requires experimental::execution::exit_scope_sender<Sender>
    struct exit_scope_sender_of<STDEXEC::__mlist<Sender>>
    {
      using type = Sender;
    };
  }  // namespace detail::enter_scope_sender

  template <enter_scope_sender Sender, class... Env>
  using exit_scope_sender_of_t =
    STDEXEC::__value_types_t<STDEXEC::completion_signatures_of_t<Sender, Env...>,
                             STDEXEC::__q<STDEXEC::__mlist>,
                             STDEXEC::__q<detail::enter_scope_sender::exit_scope_sender_of>>::type;

  template <class Sender, class... Env>
  concept enter_scope_sender_in = enter_scope_sender<Sender> && STDEXEC::sender_in<Sender, Env...>
                               && requires { typename exit_scope_sender_of_t<Sender, Env...>; };

  struct EXIT_SCOPE_SENDER_IS_NOT_AN_EXIT_SCOPE_SENDER_IN_ITS_ENVIRONMENT;

  namespace detail
  {
    template <class Sender>
    concept nondependent_enter_scope_sender = enter_scope_sender_in<Sender>
                                           && STDEXEC::sender_in<exit_scope_sender_of_t<Sender>>;
  }  // namespace detail
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
