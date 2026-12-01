/*
 * Copyright (c) 2025 NVIDIA Corporation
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
#  include "__meta.hpp"
#  include "__type_traits.hpp"
#  include "__utility.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#  endif

#  if STDEXEC_GCC() || STDEXEC_NVHPC()
// GCC (as of v14) does not implement the resolution of CWG1835
// https://cplusplus.github.io/CWG/issues/1835.html
// See: https://godbolt.org/z/TzxrhK6ea
#    define STDEXEC_NO_CWG1835
#  endif

#  ifdef STDEXEC_NO_CWG1835
#    define STDEXEC_CWG1835_TEMPLATE
#  else
#    define STDEXEC_CWG1835_TEMPLATE template
#  endif

#  include "__prologue.hpp"

STDEXEC_PRAGMA_IGNORE_GNU("-Wmissing-braces")

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace __tup
  {
    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class... _Ts>
    struct STDEXEC_ATTRIBUTE(empty_bases) __tuple;

    //! The type with which an element declared as _Ty is passed on from a
    //! tuple of the possibly cvref-qualified type _Tuple: _Ty with _Tuple's
    //! cvref-qualifiers, as std::get gives it. Naming the element through the
    //! forwarded tuple gives the same, except for an element of rvalue
    //! reference type, which names an lvalue.
    template <class _Tuple, class _Ty>
    using __fwd_element_t = __copy_cvref_t<_Tuple&&, _Ty>;

    template <class _Ty, std::size_t _Idx>
    struct __box
    {
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Ty __value;
    };

    template <class _Index, class... _Ts>
    struct __tupl_base;

    template <std::size_t... _Index, class... _Ts>
    struct STDEXEC_ATTRIBUTE(empty_bases)
      __tupl_base<__indices<_Index...>, _Ts...> : __box<_Ts, _Index>...
    {
      static constexpr size_t __size = sizeof...(_Ts);

      STDEXEC_EXEC_CHECK_DISABLE
      template <class _Fn, class _Self, class... _Us>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto __apply(_Fn&& __fn, _Self&& __self, _Us&&... __us)
        noexcept(__nothrow_callable<_Fn, _Us..., __copy_cvref_t<_Self, _Ts>...>) -> decltype(auto)
      {
        return static_cast<_Fn&&>(
          __fn)(static_cast<_Us&&>(__us)...,
                static_cast<__fwd_element_t<_Self, _Ts>>(
                  __self.STDEXEC_CWG1835_TEMPLATE __box<_Ts, _Index>::__value)...);
      }
    };

    template <class... _Ts>
    struct __tuple : __tup::__tupl_base<__make_indices<sizeof...(_Ts)>, _Ts...>
    {};

    template <>
    struct __tuple<>
    {
      static constexpr size_t __size = 0;
    };

    template <class _Tp0>
    struct __tuple<_Tp0>
    {
      static constexpr size_t __size = 1;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
    };

    template <class _Tp0, class _Tp1>
    struct __tuple<_Tp0, _Tp1>
    {
      static constexpr size_t __size = 2;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp1                    __val1;
    };

    template <class _Tp0, class _Tp1, class _Tp2>
    struct __tuple<_Tp0, _Tp1, _Tp2>
    {
      static constexpr size_t __size = 3;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp1                    __val1;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp2                    __val2;
    };

    template <class _Tp0, class _Tp1, class _Tp2, class _Tp3>
    struct __tuple<_Tp0, _Tp1, _Tp2, _Tp3>
    {
      static constexpr size_t __size = 4;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp1                    __val1;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp2                    __val2;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp3                    __val3;
    };

    template <class _Tp0, class _Tp1, class _Tp2, class _Tp3, class _Tp4>
    struct __tuple<_Tp0, _Tp1, _Tp2, _Tp3, _Tp4>
    {
      static constexpr size_t __size = 5;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp1                    __val1;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp2                    __val2;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp3                    __val3;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp4                    __val4;
    };

    template <class _Tp0, class _Tp1, class _Tp2, class _Tp3, class _Tp4, class _Tp5>
    struct __tuple<_Tp0, _Tp1, _Tp2, _Tp3, _Tp4, _Tp5>
    {
      static constexpr size_t __size = 6;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp1                    __val1;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp2                    __val2;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp3                    __val3;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp4                    __val4;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp5                    __val5;
    };

    template <class _Tp0, class _Tp1, class _Tp2, class _Tp3, class _Tp4, class _Tp5, class _Tp6>
    struct __tuple<_Tp0, _Tp1, _Tp2, _Tp3, _Tp4, _Tp5, _Tp6>
    {
      static constexpr size_t __size = 7;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp1                    __val1;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp2                    __val2;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp3                    __val3;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp4                    __val4;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp5                    __val5;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp6                    __val6;
    };

    template <class _Tp0,
              class _Tp1,
              class _Tp2,
              class _Tp3,
              class _Tp4,
              class _Tp5,
              class _Tp6,
              class _Tp7>
    struct __tuple<_Tp0, _Tp1, _Tp2, _Tp3, _Tp4, _Tp5, _Tp6, _Tp7>
    {
      static constexpr size_t __size = 8;

      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp0                    __val0;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp1                    __val1;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp2                    __val2;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp3                    __val3;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp4                    __val4;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp5                    __val5;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp6                    __val6;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      _Tp7                    __val7;
    };

    template <class... _Ts>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __tuple(_Ts...) -> __tuple<_Ts...>;

#  define STDEXEC_TUPLE_GET(_Idx)                                                                \
    , static_cast<__fwd_element_t<_Tuple, decltype(__tupl.__val##_Idx)>>(__tupl.__val##_Idx)

    //
    // __apply(fn, tuple, extra...)
    //
    struct __apply_t
    {
      template <class _CvRef>
      struct __impl
      {
        template <class... _Ts>
        using __tuple_t = __mcall1<_CvRef, __tuple<_Ts...>>;

        template <class... _Ts, class... _Us, __callable<_Us..., __mcall1<_CvRef, _Ts>...> _Fn>
        auto operator()(_Fn&& __fn, __tuple_t<_Ts...>&& __tupl, _Us&&... __us) const
          noexcept(__nothrow_callable<_Fn, _Us..., __mcall1<_CvRef, _Ts>...>)
            -> __call_result_t<_Fn, _Us..., __mcall1<_CvRef, _Ts>...>;
      };

      template <class _Tuple>
      using __impl_t = __impl<__copy_cvref_fn<_Tuple>>;

      STDEXEC_EXEC_CHECK_DISABLE
      template <class _Fn, class _Tuple, class... _Us>
        requires __callable<__impl_t<_Tuple>, _Fn, _Tuple, _Us...>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr auto operator()(_Fn&& __fn, _Tuple&& __tupl, _Us&&... __us) const
        noexcept(__nothrow_callable<__impl_t<_Tuple>, _Fn, _Tuple, _Us...>)
          -> __call_result_t<__impl_t<_Tuple>, _Fn, _Tuple, _Us...>
      {
        STDEXEC_CONSTEXPR_LOCAL size_t __size = STDEXEC_REMOVE_REFERENCE(_Tuple)::__size;

        if constexpr (__size == 0)
        {
          return static_cast<_Fn&&>(__fn)(static_cast<_Us&&>(__us)...);
        }
        else if constexpr (__size == 1)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(1, STDEXEC_TUPLE_GET));
        }
        else if constexpr (__size == 2)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(2, STDEXEC_TUPLE_GET));
        }
        else if constexpr (__size == 3)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(3, STDEXEC_TUPLE_GET));
        }
        else if constexpr (__size == 4)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(4, STDEXEC_TUPLE_GET));
        }
        else if constexpr (__size == 5)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(5, STDEXEC_TUPLE_GET));
        }
        else if constexpr (__size == 6)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(6, STDEXEC_TUPLE_GET));
        }
        else if constexpr (__size == 7)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(7, STDEXEC_TUPLE_GET));
        }
        else if constexpr (__size == 8)
        {
          return static_cast<_Fn&&>(__fn)(
            static_cast<_Us&&>(__us)... STDEXEC_PP_REPEAT(8, STDEXEC_TUPLE_GET));
        }
        else
        {
          return __tupl.__apply(static_cast<_Fn&&>(__fn),
                                static_cast<_Tuple&&>(__tupl),
                                static_cast<_Us&&>(__us)...);
        }
      }
    };

    struct __fold_right_t
    {
      template <__std::move_constructible _Init>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr auto operator()(__ignore, _Init&& __init) const
        noexcept(__nothrow_move_constructible<_Init>) -> _Init
      {
        return static_cast<_Init&&>(__init);
      }

      template <class _Fn, class _Init, class _Head, class... _Tail>
        requires __callable<_Fn&, _Init, _Head>
              && __callable<__fold_right_t, _Fn&, __call_result_t<_Fn&, _Init, _Head>, _Tail...>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      constexpr auto
      operator()(_Fn&& __fn, _Init&& __init, _Head&& __head, _Tail&&... __tail) const  //
        noexcept(
          __nothrow_callable<_Fn&, _Init, _Head>
          && __nothrow_callable<__fold_right_t, _Fn&, __call_result_t<_Fn&, _Init, _Head>, _Tail...>)
      {
        return (*this)(__fn,
                       __fn(static_cast<_Init&&>(__init), static_cast<_Head&&>(__head)),
                       static_cast<_Tail&&>(__tail)...);
      }
    };

#  undef STDEXEC_TUPLE_GET
  }  // namespace __tup

  STDEXEC_MODULE_EXPORT_AUTHORING
  using __tup::__tuple;

  STDEXEC_MODULE_EXPORT_AUTHORING
  STDEXEC_GLOBAL_CONSTANT __tup::__apply_t __apply{};

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Fn, class _Tuple, class... _Us>
  using __apply_result_t = __call_result_t<__tup::__apply_t, _Fn, _Tuple, _Us...>;

  template <class _Fn, class _Tuple, class... _Us>
  concept __applicable = __callable<__tup::__apply_t::__impl_t<_Tuple>, _Fn, _Tuple, _Us...>;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Fn, class _Tuple, class... _Us>
  concept __nothrow_applicable =
    __nothrow_callable<__tup::__apply_t::__impl_t<_Tuple>, _Fn, _Tuple, _Us...>;

  //
  // __get<I>(tupl)
  //
  namespace __tup
  {
    template <size_t _Index, class _Value>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto __get(__box<_Value, _Index>&& __self) noexcept -> _Value&&
    {
      return static_cast<_Value&&>(__self.__value);
    }

    template <size_t _Index, class _Value>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto __get(__box<_Value, _Index>& __self) noexcept -> _Value&
    {
      return __self.__value;
    }

    template <size_t _Index, class _Value>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto __get(__box<_Value, _Index> const & __self) noexcept -> _Value const &
    {
      return __self.__value;
    }
  }  // namespace __tup

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <size_t _Index, class _Tuple>
  STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
  constexpr auto __get(_Tuple&& __tupl) noexcept -> auto&&
  {
    constexpr auto __size = STDEXEC_REMOVE_REFERENCE(_Tuple)::__size;
    static_assert(_Index < __size, "Index out of bounds in __get");

    // Only use __valN accessors for tuples with <= 8 elements (which have
    // specialized storage) Larger tuples use __box base class and need
    // __tup::__get
    if constexpr (__size > 8)
    {
      return __tup::__get<_Index>(static_cast<_Tuple&&>(__tupl));
    }
    else if constexpr (_Index == 0)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val0)>>(__tupl.__val0);
    }
    else if constexpr (_Index == 1)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val1)>>(__tupl.__val1);
    }
    else if constexpr (_Index == 2)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val2)>>(__tupl.__val2);
    }
    else if constexpr (_Index == 3)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val3)>>(__tupl.__val3);
    }
    else if constexpr (_Index == 4)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val4)>>(__tupl.__val4);
    }
    else if constexpr (_Index == 5)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val5)>>(__tupl.__val5);
    }
    else if constexpr (_Index == 6)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val6)>>(__tupl.__val6);
    }
    else if constexpr (_Index == 7)
    {
      return static_cast<__tup::__fwd_element_t<_Tuple, decltype(__tupl.__val7)>>(__tupl.__val7);
    }
    else
    {
      STDEXEC_UNREACHABLE();
    }
  }

  //
  // __decayed_tuple<Ts...>
  //
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _Ts>
  using __decayed_tuple = __tuple<__decay_t<_Ts>...>;

  //
  // __tuple_size_v
  //
  namespace __detail
  {
    template <class... _Ts>
    auto __tuple_sizer(__tuple<_Ts...> const &) -> __msize_t<sizeof...(_Ts)>;
  }  // namespace __detail

  template <class _Tuple>
  inline constexpr size_t __tuple_size_v = decltype(__detail::__tuple_sizer(
    __declval<_Tuple>()))::value;

  template <class... _Ts>
  inline constexpr size_t __tuple_size_v<__tuple<_Ts...>> = sizeof...(_Ts);

  //
  // __is_tuple
  //
  template <class _Ty>
  concept __is_tuple = requires(_Ty&& __arg) { __detail::__tuple_sizer(__arg); };

  //
  // __tuple_element_t
  //
  namespace __detail
  {
    template <class _Index, class _Tuple>
    using __tuple_element_t = decltype(__tt::__remove_rvalue_reference_fn(
      STDEXEC::__get<_Index::value>(__declval<_Tuple>())));

    template <size_t _Index, class _Tuple>
      requires __minvocable_q<__tuple_element_t, __msize_t<_Index>, _Tuple>
    extern __declfn_t<__tuple_element_t<__msize_t<_Index>, _Tuple>> __tuple_element_v;
  }  // namespace __detail

  template <size_t _Index, class _Tuple>
  using __tuple_element_t = decltype(__detail::__tuple_element_v<_Index, _Tuple>());

  //
  // __cat_apply(fn, tups...)
  //
  namespace __tup
  {
    template <class _Fn, class _Tuple>
    struct __apply_partial_t
    {
      _Tuple&& __tup;
      _Fn      __fn;

      template <class... _Us>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto operator()(_Us&&... __us) noexcept(__nothrow_applicable<_Fn, _Tuple, _Us...>)
        -> __apply_result_t<_Fn, _Tuple, _Us...>
      {
        return STDEXEC::__apply(__fn, static_cast<_Tuple&&>(__tup), static_cast<_Us&&>(__us)...);
      }
    };

    template <__is_tuple _Tuple, class _Fn>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto operator%(_Tuple&& __tup, _Fn __fn) noexcept(__nothrow_move_constructible<_Fn>)
      -> __apply_partial_t<_Fn, _Tuple>
    {
      return __apply_partial_t<_Fn, _Tuple>{static_cast<_Tuple&&>(__tup), static_cast<_Fn&&>(__fn)};
    }

    struct __cat_apply_t
    {
      template <class _Fn, class... _Tuples>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto operator()(_Fn __fn, _Tuples&&... __tups) const
        STDEXEC_AUTO_RETURN((static_cast<_Tuples&&>(__tups) % ... % __fn)())
    };
  }  // namespace __tup

  STDEXEC_GLOBAL_CONSTANT __tup::__cat_apply_t __cat_apply{};

  //
  // __mktuple(ts...)
  //
  struct __mktuple_t
  {
    template <class... _Ts>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto
    operator()(_Ts&&... __ts) const STDEXEC_AUTO_RETURN(__tuple{static_cast<_Ts&&>(__ts)...})
  };

  STDEXEC_GLOBAL_CONSTANT __mktuple_t __mktuple{};

  //
  // __fold_left(tuple, init, fn)
  //
  namespace __tup
  {
    struct __fold_left_fn
    {
      template <class _State>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto operator()(_State&& __state, __ignore) const
        noexcept(__nothrow_move_constructible<_State>) -> _State
      {
        return static_cast<_State&&>(__state);
      }

      template <class _State, class _Fn, class _First, class... _Rest>
        requires __callable<__fold_left_fn, _State, _Fn, _Rest...>
              && __callable<_Fn&, __call_result_t<__fold_left_fn, _State, _Fn, _Rest...>, _First>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto
      operator()(_State&& __state, _Fn& __fn, _First&& __first, _Rest&&... __rest) const noexcept(
        __nothrow_callable<__fold_left_fn, _State, _Fn, _Rest...>
        && __nothrow_callable<_Fn&, __call_result_t<__fold_left_fn, _State, _Fn, _Rest...>, _First>)
        -> decltype(auto)
      {
        return __fn((*this)(static_cast<_State&&>(__state), __fn, static_cast<_Rest&&>(__rest)...),
                    static_cast<_First&&>(__first));
      }
    };

    template <class _Tuple, class _Init, class _Fn>
      requires __applicable<__fold_left_fn, _Tuple, _Init, _Fn&>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __fold_left(_Tuple&& __tupl, _Init&& __init, _Fn&& __fn)
      noexcept(__nothrow_applicable<__fold_left_fn, _Tuple, _Init, _Fn&>)
        -> __apply_result_t<__fold_left_fn, _Tuple, _Init, _Fn&>
    {
      return __apply(__fold_left_fn{},
                     static_cast<_Tuple&&>(__tupl),
                     static_cast<_Init&&>(__init),
                     __fn);
    }
  }  // namespace __tup

}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
