/*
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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "__concepts.hpp"
#  include "__scope.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <memory>  // IWYU pragma: export
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __detail
  {
    template <class _Alloc>
    struct __alloc_deleter
    {
      using __pointer = std::allocator_traits<_Alloc>::pointer;

      void operator()(__pointer __ptr) const
      {
        _Alloc __alloc(__alloc_);
        std::allocator_traits<_Alloc>::destroy(__alloc, std::addressof(*__ptr));
        std::allocator_traits<_Alloc>::deallocate(__alloc, __ptr, 1);
      }

      _Alloc __alloc_;
    };
  }  // namespace __detail

  template <class _Ty, class _Alloc, class... _Args>
  [[nodiscard]]
  constexpr auto __allocate_unique(_Alloc const &__alloc, _Args &&...__args)
    -> std::unique_ptr<_Ty, __detail::__alloc_deleter<_Alloc>>
  {
    using __value_t   = std::allocator_traits<_Alloc>::value_type;
    using __deleter_t = __detail::__alloc_deleter<_Alloc>;
    static_assert(__same_as<__value_t const, _Ty const>, "Allocator has the wrong value_type");

    _Alloc        __alloc2(__alloc);
    auto          __ptr = std::allocator_traits<_Alloc>::allocate(__alloc2, 1);
    __scope_guard __guard{[&]() noexcept
                          { std::allocator_traits<_Alloc>::deallocate(__alloc2, __ptr, 1); }};
    std::allocator_traits<_Alloc>::construct(__alloc2,
                                             std::addressof(*__ptr),
                                             static_cast<_Args &&>(__args)...);
    __guard.__dismiss();
    return std::unique_ptr<_Ty, __deleter_t>(__ptr, __deleter_t{__alloc2});
  }

  //////////////////////////////////////////////////////////////////////////////
  // __rebind_allocator: Rebinds an allocator to a different type, unless the
  // allocator is already bound to the correct type, in which case it is
  // returned as-is.
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Ty, class _Alloc>
  [[nodiscard]]
  constexpr auto __rebind_allocator(_Alloc const &__alloc) noexcept
  {
    using __rebound_alloc_t = std::allocator_traits<_Alloc>::template rebind_alloc<_Ty>;
    static_assert(noexcept(__rebound_alloc_t(__alloc)));
    return __rebound_alloc_t(__alloc);
  }

  template <class _Ty, class _Alloc>
    requires __same_as<_Ty, typename _Alloc::value_type>
  [[nodiscard]]
  constexpr auto __rebind_allocator(_Alloc const &__alloc) noexcept -> _Alloc const &
  {
    return __alloc;  // NOLINT(bugprone-return-const-ref-from-parameter)
  }

  template <class _Ty, class _Alloc>
    requires __same_as<_Ty, typename _Alloc::value_type>
  [[nodiscard]]
  constexpr auto __rebind_allocator(_Alloc const &&) noexcept = delete;

  //////////////////////////////////////////////////////////////////////////////
  // __allocator_aware_forward: https://eel.is/c++draft/exec#snd.expos-49
  template <class _Alloc>
  struct __obj_using_alloc_fn
  {
    _Alloc const &__alloc_;

    template <class... _Args>
    constexpr auto operator()([[maybe_unused]] _Args &&...__args) const
    {
      return __tuple{
        std::make_obj_using_allocator<__decay_t<_Args>>(__alloc_,
                                                        static_cast<_Args &&>(__args))...};
    }
  };

  template <class _Alloc>
  [[nodiscard]]
  constexpr auto __mk_obj_using_alloc_fn(_Alloc const &__alloc) noexcept
  {
    return __obj_using_alloc_fn<_Alloc>{__alloc};
  }

  template <class _Ty, class _Context>
  [[nodiscard]]
  constexpr auto __allocator_aware_forward(_Ty &&__obj, _Context const &__ctx) -> decltype(auto)
  {
    using __value_t = __decay_t<_Ty>;
    if constexpr (!__callable<get_allocator_t, env_of_t<_Context>>)
    {
      return static_cast<_Ty &&>(__obj);
    }
    else if constexpr (__is_instance_of<__value_t, __tuple>)
    {
      auto const __alloc = get_allocator(get_env(__ctx));
      return __apply(STDEXEC::__mk_obj_using_alloc_fn(__alloc), static_cast<_Ty &&>(__obj));
    }
    else
    {
      auto const __alloc = get_allocator(get_env(__ctx));
      return std::make_obj_using_allocator<__decay_t<_Ty>>(__alloc, static_cast<_Ty &&>(__obj));
    }
  }

}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
