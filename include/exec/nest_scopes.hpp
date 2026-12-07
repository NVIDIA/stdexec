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
#include "enter_scope_sender.hpp"
#include "enter_scopes.hpp"
#include "sequence.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct nest_scopes_t;

  namespace detail::nest_scopes
  {
    template <class... Senders>
    constexpr auto make_exit_scope_sender(Senders&&... sndrs) noexcept(
      noexcept(compose_scopes::combine_reverse<sequence_t>(static_cast<Senders&&>(sndrs)...)))
    {
      return compose_scopes::combine_reverse<sequence_t>(static_cast<Senders&&>(sndrs)...);
    }
  }  // namespace detail::nest_scopes

  struct nest_scopes_t
  {
    template <enter_scope_sender... Senders>
      requires(sizeof...(Senders) > 1)
    constexpr enter_scope_sender auto
    operator()(Senders&&... sndrs) const noexcept(STDEXEC::__nothrow_decay_copyable<Senders...>)
    {
      return STDEXEC::__facade::__sender{nest_scopes_t(),
                                         STDEXEC::__(),
                                         static_cast<Senders&&>(sndrs)...};
    }

    template <enter_scope_sender Sender>
    constexpr enter_scope_sender auto
    operator()(Sender&& sndr) const noexcept(STDEXEC::__nothrow_decay_copyable<Sender>)
    {
      return STDEXEC::__decay_t<Sender>(static_cast<Sender&&>(sndr));
    }

    constexpr enter_scope_sender auto operator()() const noexcept
    {
      return STDEXEC::just(STDEXEC::just());
    }
  };

  inline constexpr nest_scopes_t nest_scopes{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::nest_scopes_t>
    : exec::detail::compose_scopes::algorithm<exec::sequence_t>
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
