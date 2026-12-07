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

#include "../stdexec/__detail/__tuple.hpp"
#include "../stdexec/execution.hpp"
#include "enter_scope_sender.hpp"

#include <memory>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  template <class Object, class... Args>
    requires STDEXEC::__std::constructible_from<Object, Args...>
  struct sync_object
  {
    using type = Object;

    template <class... Ts>
      requires(STDEXEC::__std::constructible_from<Args, Ts> && ...)
    constexpr explicit sync_object(Ts&&... ts)
      noexcept((STDEXEC::__nothrow_constructible_from<Args, Ts> && ...))
      : args_{static_cast<Ts&&>(ts)...}
    {}

    constexpr enter_scope_sender auto
    operator()(type* storage) & noexcept(noexcept(make_sender(*this, storage)))
    {
      return make_sender(*this, storage);
    }

    constexpr enter_scope_sender auto
    operator()(type* storage) const & noexcept(noexcept(make_sender(*this, storage)))
    {
      return make_sender(*this, storage);
    }

    constexpr enter_scope_sender auto
    operator()(type* storage) && noexcept(noexcept(make_sender(std::move(*this), storage)))
    {
      return make_sender(std::move(*this), storage);
    }

    constexpr enter_scope_sender auto
    operator()(type* storage) const && noexcept(noexcept(make_sender(std::move(*this), storage)))
    {
      return make_sender(std::move(*this), storage);
    }

   private:
    using args_type = STDEXEC::__tuple<Args...>;

    template <class Self>
    static constexpr enter_scope_sender auto make_sender(Self&& self, type* storage)
      noexcept(STDEXEC::__nothrow_decay_copyable<STDEXEC::__copy_cvref_t<Self, args_type>>)
    {
      constexpr bool nothrow = STDEXEC::__nothrow_constructible_from<Object, Args...>;
      return STDEXEC::just()
           | STDEXEC::then(
               [storage, args = static_cast<Self&&>(self).args_]() mutable noexcept(nothrow)
               {
                 Object* const object = STDEXEC::__apply(
                   [&](Args&&... values) noexcept(nothrow)
                   { return std::construct_at(storage, static_cast<Args&&>(values)...); },
                   std::move(args));
                 return STDEXEC::just()
                      | STDEXEC::then([object]() noexcept { std::destroy_at(object); });
               });
    }

    args_type args_;
  };

  template <class Object, class... Args>
  constexpr auto
  make_sync_object(Args&&... args) noexcept(STDEXEC::__nothrow_decay_copyable<Args...>)
    -> sync_object<Object, STDEXEC::__decay_t<Args>...>
  {
    return sync_object<Object, STDEXEC::__decay_t<Args>...>(static_cast<Args&&>(args)...);
  }
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
