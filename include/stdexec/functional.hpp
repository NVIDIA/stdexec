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

#include "__detail/__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__detail/__meta.hpp"
#  include "__detail/__tuple.hpp"
#  include "__detail/__type_traits.hpp"
#  include "__detail/__utility.hpp"

#  include "concepts.hpp"  // IWYU pragma: keep

#  if !STDEXEC_USE_MODULES()
#    include <type_traits>
#  endif

#  if STDEXEC_CLANG() && STDEXEC_CLANG_VERSION < 1900
#    define STDEXEC_COMPOSED_NO_UNIQUE_ADDRESS
#  else
#    define STDEXEC_COMPOSED_NO_UNIQUE_ADDRESS STDEXEC_ATTRIBUTE(no_unique_address)
#  endif

#  include "__detail/__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <class _Fun0, class _Fun1>
  struct __composed
  {
    // clang-format off
    template <class _Self, class... _Ts>
      requires __callable<__copy_cvref_t<_Self, _Fun1>, _Ts...>
            && __callable<__copy_cvref_t<_Self, _Fun0>,
                          __call_result_t<__copy_cvref_t<_Self, _Fun1>, _Ts...>>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(operator())(this _Self &&__self, _Ts &&...__ts)
      STDEXEC_AUTO_RETURN(
        static_cast<_Self &&>(__self).__fun0_(
          static_cast<_Self &&>(__self).__fun1_(static_cast<_Ts &&>(__ts)...)))
    STDEXEC_EXPLICIT_THIS_END(operator())

    STDEXEC_COMPOSED_NO_UNIQUE_ADDRESS _Fun0 __fun0_;
    STDEXEC_COMPOSED_NO_UNIQUE_ADDRESS _Fun1 __fun1_;
    // clang-format on
  };

  template <class _Fun0, class _Fun1>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __composed(_Fun0, _Fun1) -> __composed<_Fun0, _Fun1>;

  STDEXEC_GLOBAL_CONSTANT struct __compose_t
  {
    template <class _Fun0, class _Fun1>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto operator()(_Fun0 &&__fun0, _Fun1 &&__fun1) const
      noexcept(__nothrow_decay_copyable<_Fun0, _Fun1>)
    {
      return __composed{static_cast<_Fun0 &&>(__fun0), static_cast<_Fun1 &&>(__fun1)};
    }
  } __compose{};

  namespace __invoke_
  {
    // Whether _Ty is a (cv-qualified) specialization of std::reference_wrapper.
    // (Asked of std::unwrap_reference, which <type_traits> declares, so that
    // this header need not include <functional>.)
    template <class _Ty>
    inline constexpr bool __is_refwrap =
      !__same_as<std::unwrap_reference_t<std::remove_cv_t<_Ty>>, std::remove_cv_t<_Ty>>;

    template <bool, bool, bool>
    struct __invoke_fn;

    template <>
    struct __invoke_fn<false, true, false>
    {
      template <class _MbrPtr, class _Ty>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_MbrPtr __mem_ptr, _Ty &&__ty) const noexcept
        -> decltype(((static_cast<_Ty &&>(__ty)).*__mem_ptr))
      {
        return ((static_cast<_Ty &&>(__ty)).*__mem_ptr);
      }
    };

    template <>
    struct __invoke_fn<false, false, true>
    {
      template <class _MbrPtr, class _Ty>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto
      operator()(_MbrPtr __mem_ptr, _Ty __ty) const noexcept -> decltype((__ty.get().*__mem_ptr))
      {
        return (__ty.get().*__mem_ptr);
      }
    };

    template <>
    struct __invoke_fn<false, false, false>
    {
      template <class _MbrPtr, class _Ty>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_MbrPtr __mem_ptr, _Ty &&__ty) const noexcept
        -> decltype(((*static_cast<_Ty &&>(__ty)).*__mem_ptr))
      {
        return ((*static_cast<_Ty &&>(__ty)).*__mem_ptr);
      }
    };

    // A call through a pointer to member function has a branch for virtual functions
    // that reads a vtable pointer from the object. When GCC cannot see which function
    // the pointer holds, it can report that read with -Warray-bounds (if the object is
    // smaller than a vtable pointer) or -Wmaybe-uninitialized, even for a class without
    // virtual functions, where the branch is never taken.
    STDEXEC_PRAGMA_PUSH()
    STDEXEC_PRAGMA_IGNORE_GNU("-Warray-bounds")
    STDEXEC_PRAGMA_IGNORE_GNU("-Wmaybe-uninitialized")

    template <>
    struct __invoke_fn<true, true, false>
    {
      template <class _Memptr, class _Ty, class... _Args>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_Memptr __mem_ptr, _Ty &&__ty, _Args &&...__args) const
        noexcept(noexcept(((static_cast<_Ty &&>(__ty))
                           .*__mem_ptr)(static_cast<_Args &&>(__args)...)))
          -> decltype(((static_cast<_Ty &&>(__ty)).*__mem_ptr)(static_cast<_Args &&>(__args)...))
      {
        return ((static_cast<_Ty &&>(__ty)).*__mem_ptr)(static_cast<_Args &&>(__args)...);
      }
    };

    template <>
    struct __invoke_fn<true, false, true>
    {
      template <class _Memptr, class _Ty, class... _Args>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_Memptr __mem_ptr, _Ty __ty, _Args &&...__args) const
        noexcept(noexcept((__ty.get().*__mem_ptr)(static_cast<_Args &&>(__args)...)))
          -> decltype((__ty.get().*__mem_ptr)(static_cast<_Args &&>(__args)...))
      {
        return (__ty.get().*__mem_ptr)(static_cast<_Args &&>(__args)...);
      }
    };

    template <>
    struct __invoke_fn<true, false, false>
    {
      template <class _Memptr, class _Ty, class... _Args>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_Memptr __mem_ptr, _Ty &&__ty, _Args &&...__args) const
        noexcept(noexcept(((*static_cast<_Ty &&>(__ty))
                           .*__mem_ptr)(static_cast<_Args &&>(__args)...)))
          -> decltype(((*static_cast<_Ty &&>(__ty)).*__mem_ptr)(static_cast<_Args &&>(__args)...))
      {
        return ((*static_cast<_Ty &&>(__ty)).*__mem_ptr)(static_cast<_Args &&>(__args)...);
      }
    };

    STDEXEC_PRAGMA_POP()

    template <class _Mbr, class _Class, class _Ty>
    using __invoke_fn_t = __invoke_fn<STDEXEC_IS_FUNCTION(_Mbr),
                                      STDEXEC_IS_BASE_OF(_Class, STDEXEC_REMOVE_REFERENCE(_Ty)),
                                      __is_refwrap<STDEXEC_REMOVE_REFERENCE(_Ty)>>;

    struct __invoke_t
    {
      template <class _Fun, class... _Args>
        requires __callable<_Fun, _Args...>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_Fun &&__fun, _Args &&...__args) const
        noexcept(__nothrow_callable<_Fun, _Args...>) -> __call_result_t<_Fun, _Args...>
      {
        return static_cast<_Fun &&>(__fun)(static_cast<_Args &&>(__args)...);
      }

      template <class _Mbr, class _Class, class _Ty, class... _Args>
        requires __callable<__mmangle_t<__invoke_fn_t, _Mbr, _Class, _Ty>,
                            _Mbr _Class::*,
                            _Ty,
                            _Args...>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr auto operator()(_Mbr _Class::*__fun, _Ty &&__ty, _Args &&...__args) const
        noexcept(__nothrow_callable<__mmangle_t<__invoke_fn_t, _Mbr, _Class, _Ty>,
                                    _Mbr _Class::*,
                                    _Ty,
                                    _Args...>)
          -> __call_result_t<
            __mmangle_t<__invoke_fn_t, _Mbr, _Class, _Ty>,  // to avoid GCC builtin mangling issues
            _Mbr _Class::*,
            _Ty,
            _Args...>
      {
        return __invoke_fn_t<_Mbr, _Class, _Ty>()(__fun,
                                                  static_cast<_Ty &&>(__ty),
                                                  static_cast<_Args &&>(__args)...);
      }
    };
  }  // namespace __invoke_

  STDEXEC_MODULE_EXPORT_AUTHORING
  STDEXEC_GLOBAL_CONSTANT __invoke_::__invoke_t __invoke{};

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Fun, class... _As>
  concept __invocable = requires(_Fun &&__f, _As &&...__as) {
    __invoke(static_cast<_Fun &&>(__f), static_cast<_As &&>(__as)...);
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Fun, class... _As>
  concept __nothrow_invocable = __invocable<_Fun, _As...> && requires(_Fun &&__f, _As &&...__as) {
    { __invoke(static_cast<_Fun &&>(__f), static_cast<_As &&>(__as)...) } noexcept;
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Ty, class _Fun, class... _As>
  concept __nothrow_invocable_r = __nothrow_invocable<_Fun, _As...>
                               && requires(_Fun &&__f, _As &&...__as) {
                                    {
                                      __invoke(static_cast<_Fun &&>(__f),
                                               static_cast<_As &&>(__as)...)
                                    } -> __std::convertible_to<_Ty>;
                                  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Fun, class... _As>
  using __invoke_result_t = decltype(__invoke(__declval<_Fun>(), __declval<_As>()...));

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Fn, class _Default>
  struct __with_default : _Fn
  {
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr __with_default(_Fn __fn, _Default __default)
      noexcept(__nothrow_move_constructible<_Fn>)
      : _Fn(static_cast<_Fn &&>(__fn))
      , __default_(static_cast<_Default &&>(__default))
    {}

    using _Fn::operator();

    template <class... _As>
      requires(!__callable<_Fn const &, _As...>)
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto
    operator()(_As &&...) const noexcept(__nothrow_copy_constructible<_Default>) -> _Default
    {
      return __default_;
    }

    _Default __default_{};
  };

  template <class _Fn, class _Default>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    __with_default(_Fn, _Default) -> __with_default<_Fn, _Default>;

  template <class _Fn>
  struct __for_each
  {
    template <class... _Ts>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr void operator()(_Ts &&...__ts) noexcept((__nothrow_callable<_Fn &, _Ts> && ...))
    {
      (static_cast<void>(__fn_(static_cast<_Ts &&>(__ts))), ...);
    }

    template <class... _Ts>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr void operator()(_Ts &&...__ts) const  //
      noexcept((__nothrow_callable<_Fn const &, _Ts> && ...))
    {
      (static_cast<void>(__fn_(static_cast<_Ts &&>(__ts))), ...);
    }

    _Fn __fn_;
  };

  template <class _Fn>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __for_each(_Fn) -> __for_each<_Fn>;

  //! Constant function object always returning `__value_`.
  template <class _Ty>
  struct __always
  {
    template <class _Self, class... _Ts>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(operator())(this _Self &&__self, _Ts &&...) noexcept
      -> auto &&
    {
      return (static_cast<_Self &&>(__self).__value_);
    }
    STDEXEC_EXPLICIT_THIS_END(operator())

    _Ty __value_;
  };

  template <class _Ty>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __always(_Ty) -> __always<std::unwrap_reference_t<_Ty>>;

  template <class _Ty>
  struct __construct_from
  {
    template <class... _As>
      requires __initializable_from<_Ty, _As...>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto
    operator()(_As &&...__as) const noexcept(__nothrow_initializable_from<_Ty, _As...>) -> _Ty
    {
      return _Ty{static_cast<_As &&>(__as)...};
    }
  };

  //! @brief Helper to combine multiple function objects into one overload set
  template <class... _Fns>
  struct __overload : _Fns...
  {
    using _Fns::operator()...;
  };

  template <class... _Fns>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __overload(_Fns...) -> __overload<_Fns...>;

  namespace __detail
  {
    template <class... _Args>
    struct __get_1st_fn
    {
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr void operator()() const noexcept {}

      template <class _Fn0, class... _Fns>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_Fn0 &&__fn0, _Fns &&...__fns) const noexcept -> decltype(auto)
      {
        if constexpr (__callable<_Fn0, _Args...>)
        {
          return static_cast<_Fn0 &&>(__fn0);
        }
        else
        {
          return (*this)(static_cast<_Fns &&>(__fns)...);
        }
      }
    };
  }  // namespace __detail

  //! @brief A callable that wraps a set of functions and calls the first one
  //! that is callable with a given set of arguments.
  template <class... _Fns>
  struct __first_callable
  {
    //! @brief Alias for the type of the first function that is callable with a
    //! given set of arguments.
    template <class _Self, class... _Args>
    using __1st_fn_t =
      __call_result_t<__detail::__get_1st_fn<_Args...>, __copy_cvref_t<_Self, _Fns>...>;

    //! @brief Calls the first function that is callable with a given set of
    //! arguments.
    template <class _Self, class... _Args>
      requires __callable<__1st_fn_t<_Self, _Args...>, _Args...>
    constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(operator())(this _Self &&__self, _Args &&...__args)
      noexcept(__nothrow_callable<__1st_fn_t<_Self, _Args...>, _Args...>)
        -> __call_result_t<__1st_fn_t<_Self, _Args...>, _Args...>
    {
      return __apply(__detail::__get_1st_fn<_Args...>(),
                     static_cast<_Self &&>(__self).__fns_)(static_cast<_Args &&>(__args)...);
    }
    STDEXEC_EXPLICIT_THIS_END(operator())

    __tuple<_Fns...> __fns_;
  };

  template <class... _Fns>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __first_callable(_Fns...) -> __first_callable<_Fns...>;

  template <class _Fn, class... _BoundArgs>
  struct __back_binder
  {
    template <class _Self, class... _Args>
      requires __callable<__copy_cvref_t<_Self, _Fn>, _Args..., __copy_cvref_t<_Self, _BoundArgs>...>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(operator())(this _Self &&__self,
                                                           _Args &&...__args)  //
      noexcept(__nothrow_callable<__copy_cvref_t<_Self, _Fn>,
                                  _Args...,
                                  __copy_cvref_t<_Self, _BoundArgs>...>)
        -> __call_result_t<__copy_cvref_t<_Self, _Fn>,
                           _Args...,
                           __copy_cvref_t<_Self, _BoundArgs>...>
    {
      return STDEXEC::__apply(static_cast<_Self &&>(__self).__fn_,
                              static_cast<_Self &&>(__self).__bound_args_,
                              static_cast<_Args &&>(__args)...);
    }
    STDEXEC_EXPLICIT_THIS_END(operator())

    _Fn                    __fn_;
    __tuple<_BoundArgs...> __bound_args_;
  };

  template <class... _BoundArgs, class _Fn>
  STDEXEC_ATTRIBUTE(host, device)
  constexpr auto __bind_back(_Fn &&__fn, _BoundArgs... __bound_args)
    noexcept(__nothrow_move_constructible<_BoundArgs...> && __nothrow_decay_copyable<_Fn>)
  {
    using __binder_t = __back_binder<__decay_t<_Fn>, _BoundArgs...>;
    return __binder_t{static_cast<_Fn &&>(__fn), static_cast<_BoundArgs &&>(__bound_args)...};
  };

  //! @brief Returns the first argument of a parameter pack.
  //!
  //! @tparam _Head The type of the first argument.
  //! @tparam _Tail The types of the remaining arguments.
  //!
  //! @param __head The first argument.
  //!
  //! @returns The first argument.
  struct __front
  {
    template <class _Head, class... _Tail>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto operator()(_Head &&__head, _Tail &&...)  //
      noexcept(__nothrow_move_constructible<_Head>) -> _Head
    {
      return static_cast<_Head &&>(__head);
    }
  };

  //! @brief A binary callable that wraps another binary callable and calls it
  //! with its two arguments in reverse order.
  //!
  //! @tparam _Fn The wrapped binary callable.
  //!
  //! @see __flip
  template <class _Fn>
  struct __flipped
  {
    //! @brief Calls the wrapped callable with the arguments transposed.
    //!
    //! The cv- and reference-qualifiers of `*this` are propagated to the
    //! wrapped callable, so an rvalue `__flipped` invokes `_Fn` as an rvalue.
    //!
    //! @tparam _Self The deduced type of `*this`, including cvref-qualifiers.
    //! @tparam _T0 The type of the first argument, forwarded as the second.
    //! @tparam _T1 The type of the second argument, forwarded as the first.
    //!
    //! @param __self The `__flipped` object itself.
    //! @param __t0   The first argument; forwarded to `_Fn` as its second
    //!               argument.
    //! @param __t1   The second argument; forwarded to `_Fn` as its first
    //!               argument.
    //!
    //! @returns The result of `__fn_(__t1, __t0)`.
    template <class _Self, class _T0, class _T1>
      requires __callable<__copy_cvref_t<_Self, _Fn>, _T1, _T0>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto STDEXEC_EXPLICIT_THIS_BEGIN(operator())(this _Self &&__self,
                                                           _T0        &&__t0,
                                                           _T1        &&__t1)
      noexcept(__nothrow_callable<__copy_cvref_t<_Self, _Fn>, _T1, _T0>)
        -> __call_result_t<__copy_cvref_t<_Self, _Fn>, _T1, _T0>
    {
      return static_cast<_Self &&>(__self).__fn_(static_cast<_T1 &&>(__t1),
                                                 static_cast<_T0 &&>(__t0));
    }
    STDEXEC_EXPLICIT_THIS_END(operator())

    //! @brief The wrapped binary callable.
    _Fn __fn_;
  };

  template <class _Fn>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __flipped(_Fn) -> __flipped<_Fn>;

  //! @brief Wraps a binary callable in a `__flipped` object that reverses the
  //! order of its two arguments.
  //!
  //! @tparam _Fn The type of the callable to wrap.
  //!
  //! @param __fn The binary callable to wrap. It is decay-copied into the
  //!             result.
  //!
  //! @returns A `__flipped<__decay_t<_Fn>>` object such that calling it with
  //!          `(a, b)` calls `__fn(b, a)`.
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Fn>
  STDEXEC_ATTRIBUTE(host, device)
  constexpr auto __flip(_Fn &&__fn) noexcept(__nothrow_decay_copyable<_Fn>)
  {
    return __flipped{static_cast<_Fn &&>(__fn)};
  }
}  // namespace STDEXEC

#  include "__detail/__epilogue.hpp"

#  undef STDEXEC_COMPOSED_NO_UNIQUE_ADDRESS

#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
