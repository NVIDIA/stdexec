/*
 * Copyright (c) 2026 Archit Singh
 * Copyright (c) 2026 NVIDIA Corporation
 *
 * Licensed under the Apache License Version 2.0 with LLVM Exceptions
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *   https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include "variant_sender.hpp"

#include <concepts>
#include <functional>
#include <type_traits>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace __branch
  {
    template <class _Closure, class... _Args>
    using __result_t = std::decay_t<
      std::invoke_result_t<_Closure, decltype(STDEXEC::just(std::declval<_Args>()...))>>;
    template <class _Pred, class _Then, class _Else>
    struct _branch
    {
      _Pred __pred_;
      _Then __then_;
      _Else __else_;

      template <class... _Args>
        requires std::same_as<std::invoke_result_t<_Pred&, std::decay_t<_Args> const &...>, bool>
      auto
      operator()(_Args&&... __args) && -> variant_sender<__result_t<_Then, std::decay_t<_Args>...>,
                                                         __result_t<_Else, std::decay_t<_Args>...>>
      {
        if (std::invoke(__pred_, std::as_const(__args)...))
        {
          return std::move(__then_)(STDEXEC::just(static_cast<_Args&&>(__args)...));
        }
        else
        {
          return std::move(__else_)(STDEXEC::just(static_cast<_Args&&>(__args)...));
        }
      }
    };
  }  // namespace __branch

  //! Inspect the predecessor's values once, then forward them into the selected
  //! adaptor. Domains can customize the operation by matching if_then_else_t.
  struct if_then_else_t
  {
    using __t              = STDEXEC::set_value_t;
    using __sender_adaptor = void;

    template <STDEXEC::sender _Sender,
              class _Pred,
              STDEXEC::__sender_adaptor_closure _Then,
              STDEXEC::__sender_adaptor_closure _Else>
    constexpr auto operator()(_Sender&& __sndr, _Pred __pred, _Then __then, _Else __else) const
    {
      return STDEXEC::__let::__let_sender{
        *this,
        __branch::_branch{std::move(__pred), std::move(__then), std::move(__else)},
        static_cast<_Sender&&>(__sndr)
      };
    }

    template <class _Pred,
              STDEXEC::__sender_adaptor_closure _Then,
              STDEXEC::__sender_adaptor_closure _Else>
    constexpr auto operator()(_Pred __pred, _Then __then, _Else __else) const
    {
      return STDEXEC::__closure(*this, std::move(__pred), std::move(__then), std::move(__else));
    }
  };

  inline constexpr if_then_else_t if_then_else{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  // The selected just sender owns its values before the predecessor is destroyed.
  template <>
  inline constexpr bool __let::__stores_args<exec::if_then_else_t> = false;

  template <>
  struct __facade::__algorithm<exec::if_then_else_t>
    : __let::__algo<exec::if_then_else_t, set_value_t>
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
