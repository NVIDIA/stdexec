/*
 * Copyright (c) 2021-2024 NVIDIA Corporation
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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__concepts.hpp"
#  include "__config.hpp"
#  include "__meta.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <type_traits>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
#  if !STDEXEC_NO_STDCPP_COROUTINES()
  // Define some concepts and utilities for working with awaitables
  template <class _Tp>
  concept __await_suspend_result = __one_of<_Tp, void, bool>
                                || __is_instance_of<_Tp, __std::coroutine_handle>;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Awaiter, class... _Promise>
  concept __awaiter = requires(_Awaiter &__awaiter, __std::coroutine_handle<_Promise...> __h) {
    __awaiter.await_ready() ? 1 : 0;
    { __awaiter.await_suspend(__h) } -> __await_suspend_result;
    __awaiter.await_resume();
  };

  struct __await_transform_base
  {
    void await_transform() const noexcept {}
  };

  template <class _Promise>
  struct __await_transform_probe
    : _Promise
    , __await_transform_base
  {};

  // Detect whether _Promise declares (or inherits) any member named
  // await_transform. C++20 cannot derive from final classes or unions, so those
  // fall back to checking whether promise.await_transform(awaitable) is
  // well-formed.
  template <class _Promise>
  concept __has_await_transform = requires { sizeof(_Promise); }
                               && __class<_Promise> && !std::is_final_v<_Promise> && !requires {
                                    &__await_transform_probe<_Promise>::await_transform;
                                  };

  // True if _Promise has a well-formed await_transform for _Awaitable.
  template <class _Promise, class _Awaitable>
  concept __well_formed_await_transform = requires(_Awaitable &&__awaitable, _Promise &__promise) {
    __promise.await_transform(static_cast<_Awaitable &&>(__awaitable));
  };

  // True if _Promise does not have an await_transform, well-formed or
  // otherwise.
  template <class _Promise, class _Awaitable>
  concept __no_await_trainsform = !__well_formed_await_transform<_Promise, _Awaitable>
                               && !__has_await_transform<_Promise>;

  struct __get_awaitable_t
  {
    template <class _Awaitable, __no_await_trainsform<_Awaitable>... _Promise>
    constexpr auto operator()(_Awaitable &&__awaitable, _Promise &...) const noexcept  //
      -> _Awaitable &&
    {
      return static_cast<_Awaitable &&>(__awaitable);
    }

    template <class _Awaitable, __well_formed_await_transform<_Awaitable> _Promise>
    constexpr auto operator()(_Awaitable &&__awaitable, _Promise &__promise) const
      STDEXEC_AUTO_RETURN(__promise.await_transform(static_cast<_Awaitable &&>(__awaitable)))
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  STDEXEC_GLOBAL_CONSTANT __get_awaitable_t __get_awaitable{};

  template <class _Awaitable, class _Promise>
  using __awaitable_of_t = decltype(STDEXEC::__get_awaitable(__declval<_Awaitable>(),
                                                             __declval<_Promise &>()));

  inline constexpr auto __get_awaiter =
    []<class _Awaitable>(_Awaitable &&__awaitable) -> decltype(auto)
  {
    if constexpr (requires { __declval<_Awaitable>().operator co_await(); })
    {
      return static_cast<_Awaitable &&>(__awaitable).operator co_await();
    }
    else if constexpr (requires { operator co_await(__declval<_Awaitable>()); })
    {
      return operator co_await(static_cast<_Awaitable &&>(__awaitable));
    }
    else
    {
      return static_cast<_Awaitable &&>(__awaitable);
    }
  };

  template <class _Awaitable>
  using __awaiter_of_t = decltype(STDEXEC::__get_awaiter(__declval<_Awaitable>()));

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Awaitable, class... _Promise>
  concept __awaitable = requires(_Awaitable &&__awaitable, _Promise &...__promise) {
    {
      STDEXEC::__get_awaiter(
        STDEXEC::__get_awaitable(static_cast<_Awaitable &&>(__awaitable), __promise...))
    } -> __awaiter<_Promise...>;
  };

  template <class _Tp>
  constexpr auto __as_lvalue(_Tp &&) -> _Tp &;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Awaitable, class... _Promise>
  struct __await_result
  {
    using __t = decltype(STDEXEC::__as_lvalue(
                           STDEXEC::__get_awaiter(
                             STDEXEC::__get_awaitable(__declval<_Awaitable>(),
                                                      __declval<_Promise &>()...)))
                           .await_resume());
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Awaitable, class... _Promise>
    requires __awaitable<_Awaitable, _Promise...>
  using __await_result_t = __t<__await_result<_Awaitable, _Promise...>>;

#  else

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Awaitable, class... _Promise>
  concept __awaitable = false;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Awaitable, class... _Promise>
    requires __awaitable<_Awaitable, _Promise...>
  using __await_result_t = void;

#  endif
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
