// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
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
  }  // namespace __branch

  //! Test the predecessor's values once, then pass them to the selected
  //! sender adaptor. The other adaptor is never invoked.
  template <class _Pred,
            STDEXEC::__sender_adaptor_closure _Then,
            STDEXEC::__sender_adaptor_closure _Else>
  constexpr auto if_then_else(_Pred __pred, _Then __then, _Else __else)
  {
    return STDEXEC::let_value(
      [__pred = std::move(__pred),
       __then = std::move(__then),
       __else = std::move(__else)]<class... _Args>(
        _Args&... __args) mutable -> variant_sender<__branch::__result_t<_Then, _Args...>,
                                                    __branch::__result_t<_Else, _Args...>>
        requires std::same_as<std::invoke_result_t<_Pred&, _Args&...>, bool>
      {
        // let_value owns the arguments. Inspect them before moving them into just.
        if (std::invoke(__pred, __args...))
          return std::move(__then)(STDEXEC::just(std::move(__args)...));
        return std::move(__else)(STDEXEC::just(std::move(__args)...));
      });
  }
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
