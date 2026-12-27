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

#  include "__concepts.hpp"
#  include "__type_traits.hpp"
#  include "__typeinfo.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <array>
#    include <cassert>
#    include <cstddef>
#    include <type_traits>
#    if STDEXEC_NVCC() && STDEXEC_MSVC()
#      include <tuple>
#    endif
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  //! Convenience metafunction getting the dependent type `__t` out of `_Tp`.
  //! That is, `typename _Tp::__t`.
  STDEXEC_MODULE_EXPORT_META
  template <class _Tp>
  using __t = _Tp::__t;

  STDEXEC_MODULE_EXPORT_META
  template <class _Ret, class... _Args>
  using __fn_t = _Ret(_Args...);

  STDEXEC_MODULE_EXPORT_META
  template <class _Ret, class... _Args>
  using __fn_ptr_t = _Ret (*)(_Args...);

  STDEXEC_MODULE_EXPORT_META
  template <class...>
  concept __mnever = false;

#  if STDEXEC_GCC() && STDEXEC_GCC_VERSION < 1300
  template <auto _Value>
  using __mtypeof = std::remove_const_t<decltype(_Value)>;
#  else
  template <auto _Value>
  using __mtypeof = decltype(_Value);
#  endif

  STDEXEC_MODULE_EXPORT_META
  template <class...>
  struct __mlist;

  template <class... _Ts>
  using __mlist_ptr = __mlist<_Ts...> *;

  STDEXEC_MODULE_EXPORT_META
  template <class _Tp>
  using __midentity = _Tp;

  STDEXEC_MODULE_EXPORT_META
  template <std::size_t _Np>
  using __msize_t = std::integral_constant<std::size_t, _Np>;

  //! Metafunction selects the first of two type arguments.
  template <class _Tp, class _Up>
  using __mfirst = _Tp;

  //! Metafunction selects the second of two type arguments.
  template <class _Tp, class _Up>
  using __msecond = _Up;

  STDEXEC_MODULE_EXPORT_META
  template <class...>
  struct __undefined;

  template <std::size_t... _Is>
  struct __iota;

  template <std::size_t... _Is>
  using __indices = __iota<_Is...> *;

#  if STDEXEC_MSVC()
  namespace __pack
  {
    template <class _Ty, _Ty... _Is>
    struct __idx;

    template <class>
    extern int __mkidx;

    template <std::size_t... _Is>
    extern __indices<_Is...> __mkidx<__idx<std::size_t, _Is...>>;
  }  // namespace __pack

  template <std::size_t _Np>
  using __make_indices =
    decltype(__pack::__mkidx<__make_integer_seq<__pack::__idx, std::size_t, _Np>>);
#  elif STDEXEC_HAS_BUILTIN(__make_integer_seq)
  namespace __pack
  {
    template <class _Ty, _Ty... _Is>
    using __idx = __indices<_Is...>;
  }  // namespace __pack

  template <std::size_t _Np>
  using __make_indices = __make_integer_seq<__pack::__idx, std::size_t, _Np>;
#  elif STDEXEC_HAS_BUILTIN(__integer_pack)
  namespace __pack
  {
    template <std::size_t _Np>
    extern __indices<__integer_pack(_Np)...> __make_indices;
  }  // namespace __pack

  template <std::size_t _Np>
  using __make_indices = decltype(__pack::__make_indices<_Np>);
#  else
  namespace __pack
  {
    template <std::size_t _Np, class _Idx = __indices<>>
    extern int __mk_indices;

    template <std::size_t... _Is>
    extern __indices<_Is...> __mk_indices<0, __indices<_Is...>>;

    template <std::size_t _Np, std::size_t... _Is>
    extern decltype(__mk_indices<_Np - 1, __indices<0, (_Is + 1)...>>)
      __mk_indices<_Np, __indices<_Is...>>;

    template <std::size_t _Np, std::size_t... _Is>
      requires(_Np >= 4)
    extern decltype(__mk_indices<_Np - 4, __indices<0, 1, 2, 3, (_Is + 4)...>>)
      __mk_indices<_Np, __indices<_Is...>>;
  }  // namespace __pack

  template <std::size_t _Np>
  using __make_indices = decltype(__pack::__mk_indices<_Np>);
#  endif

  template <class... _Ts>
  using __indices_for = __make_indices<sizeof...(_Ts)>;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct __ignore
  {
    constexpr __ignore() = default;

    template <class... _Ts>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr __ignore(_Ts &&...) noexcept
    {}
  };

  STDEXEC_MODULE_EXPORT_META
  using __msuccess = int;

  template <class _What, class... _With>
  struct _WARNING_
  {};

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _What>
  struct _ERROR_
  {
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto operator+() const -> _ERROR_;

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto operator,(__ignore) const -> _ERROR_
    {
      return *this;
    }
  };

  STDEXEC_MODULE_EXPORT_META
  template <class... _What>
  using __mexception = _ERROR_<_What...>;

  STDEXEC_MODULE_EXPORT_META
  template <class>
  extern __msuccess __ok_v;

  template <class... _What>
  extern _ERROR_<_What...> __ok_v<__mexception<_What...>>;

  template <class... _What>
  extern _ERROR_<_What...> __ok_v<__mexception<_What...> const>;

  template <class _Ty>
  using __ok_t = decltype(__ok_v<_Ty>);

  STDEXEC_MODULE_EXPORT_META
  template <class... _Ts>
  using __mfind_error = decltype((__ok_t<_Ts>(), ..., __msuccess()));

  STDEXEC_MODULE_EXPORT_META
  template <class _Arg>
  concept __ok = STDEXEC_IS_SAME(__ok_t<_Arg>, __msuccess);

  STDEXEC_MODULE_EXPORT_META
  template <class _Arg>
  concept __merror = !STDEXEC_IS_SAME(__ok_t<_Arg>, __msuccess);

  //! @brief Calls a metafunction with the given arguments.
  //!
  //! Given a metafunction, `_Fn`, and args. We expect `_Fn::__f` to be a type
  //! alias template "implementing" the metafunction `_Fn`.
  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class... _Args>
  using __mcall = _Fn::template __f<_Args...>;

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class _Arg>
  using __mcall1 = _Fn::template __f<_Arg>;

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class _First, class _Second>
  using __mcall2 = _Fn::template __f<_First, _Second>;

  template <template <class...> class _Fn, class... _Args>
  using __mcall_q = _Fn<_Args...>;

  template <template <class> class _Fn, class _Arg>
  using __mcall1_q = _Fn<_Arg>;

  template <template <class, class> class _Fn, class _First, class _Second>
  using __mcall2_q = _Fn<_First, _Second>;

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class... _Args>
  concept __mcallable = requires { typename __mcall<_Fn, _Args...>; };

  template <class _Fn, class _Arg>
  concept __mcallable1 = requires { typename __mcall1<_Fn, _Arg>; };

  template <class _Fn, class _First, class _Second>
  concept __mcallable2 = requires { typename __mcall2<_Fn, _First, _Second>; };

  STDEXEC_MODULE_EXPORT_META
  template <template <class...> class _Fn, class... _Args>
  concept __mcallable_q = requires { typename __mcall_q<_Fn, _Args...>; };

  template <template <class> class _Fn, class _Arg>
  concept __mcallable1_q = requires { typename __mcall1_q<_Fn, _Arg>; };

  template <template <class, class> class _Fn, class _First, class _Second>
  concept __mcallable2_q = requires { typename __mcall2_q<_Fn, _First, _Second>; };

  //! `__i` is the implementation of P2300's
  //! [_`indirect-meta-apply`_](https://eel.is/c++draft/exec#cmplsig-5).
  //!
  //! > [Note [1](https://eel.is/c++draft/exec#cmplsig-note-1): The purpose
  //! > of META-APPLY is to make it valid to use non-variadic templates as
  //! > Variant and Tuple arguments to gather-signatures. — end note]
  //!
  //! It avoids the dreaded "pack expanded into non-pack argument" error. The
  //! `bool` parameter is always `true`; it is there so that uses of `__i`
  //! depend on the arguments, which defers the check until they are known. It
  //! must depend on the argument *types*: nvc++ treats an expression that only
  //! involves `sizeof...(_Args)` as non-dependent.
  template <class...>
  inline constexpr bool __true_v = true;

  template <bool>
  struct __i
  {
    template <class _Fn, class... _Args>
    using __f = _Fn::template __f<_Args...>;

    template <template <class...> class _Fn, class... _Args>
    using __g = _Fn<_Args...>;
  };

  //! "Function, indirect". Like `__mcall<_Fn, _Args...>`, but safe to use where
  //! `_Args...` is a pack that is forwarded from an enclosing alias template and
  //! `_Fn` may have a non-variadic `__f`. Plain `__mcall` would be rejected there
  //! (CWG 1430).
  STDEXEC_MODULE_EXPORT_META
  template <class _Fn>
  struct __fi
  {
    template <class... _Args>
    using __f = __i<__true_v<_Args...>>::template __f<_Fn, _Args...>;
  };

  //! "Quote, indirect". Like `__q<_Fn>`, but safe to use where `_Fn` is a
  //! non-variadic template (see `__fi`).
  STDEXEC_MODULE_EXPORT_META
  template <template <class...> class _Fn>
  struct __qi
  {
    template <class... _Args>
    using __f = __i<__true_v<_Args...>>::template __g<_Fn, _Args...>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <template <class> class _Fn>
  struct __q1
  {
    template <class _Ty>
    using __f = _Fn<_Ty>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <template <class, class> class _Fn>
  struct __q2
  {
    template <class _Ty, class _Uy>
    using __f = _Fn<_Ty, _Uy>;
  };

  //! This struct template is like
  //! [mpl::quote](https://www.boost.org/doc/libs/1_86_0/libs/mpl/doc/refmanual/quote.html).
  //! It turns an alias/class template into a metafunction.
  STDEXEC_MODULE_EXPORT_META
  template <template <class...> class _Fn>
  struct __q
  {
    template <class... _Args>
    using __f = _Fn<_Args...>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <template <class...> class _Fn, class... _Front>
  struct __mbind_front_q
  {
    template <class... _Args>
    using __f = __mcall_q<_Fn, _Front..., _Args...>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class... _Front>
  using __mbind_front = __mbind_front_q<_Fn::template __f, _Front...>;

  STDEXEC_MODULE_EXPORT_META
  template <template <class...> class _Fn, class... _Back>
  struct __mbind_back_q
  {
    template <class... _Args>
    using __f = __mcall_q<_Fn, _Args..., _Back...>;
  };

  template <class _Fn, class... _Back>
  using __mbind_back = __mbind_back_q<_Fn::template __f, _Back...>;

  template <class _Fn, class... _Args>
  struct __mdefer
  {};

  template <class _Fn, class... _Args>
    requires __mcallable<_Fn, _Args...>
  struct __mdefer<_Fn, _Args...>
  {
    using __t = __mcall<_Fn, _Args...>;
  };

  template <class _Fn, class... _Args>
  using __mmemoize = __t<__mdefer<_Fn, _Args...>>;

  template <template <class...> class _Fn, class... _Args>
  using __mmemoize_q = __mmemoize<__qi<_Fn>, _Args...>;

#  if STDEXEC_GCC() || (STDEXEC_CLANG() && STDEXEC_CLANG_VERSION < 1800)
  // GCC and Clang < 18 cannot mangle builtins. __mmangle_t introduces an
  // indirection that hides the builtin from the mangler.
  template <template <class...> class _Fn, class... _Args>
  using __mmangle_t = __mmemoize_q<_Fn, _Args...>;
#  else
  template <template <class...> class _Fn, class... _Args>
  using __mmangle_t = _Fn<_Args...>;
#  endif

  namespace __detail
  {
    template <bool>
    struct __if_
    {
      template <class _Then, class _Else>
      using __f = _Then;
    };

    template <>
    struct __if_<false>
    {
      template <class _Then, class _Else>
      using __f = _Else;
    };
  }  // namespace __detail

  //! Metafunction selects `_Then` if the bool template is `true`, otherwise the
  //! second. This is similar to `std::conditional_t<Pred, Then, Else>` but
  //! instantiates fewer templates.
  template <class _Pred, class _Then, class _Else>
  using __if = __detail::__if_<bool(_Pred::value)>::template __f<_Then, _Else>;

  STDEXEC_MODULE_EXPORT_META
  template <bool _Pred, class _Then, class _Else>
  using __if_c = __mcall<__detail::__if_<_Pred>, _Then, _Else>;

  template <class _Pred, class _Then, class _Else, class... _Args>
  using __mcall_if = __mcall<__if<_Pred, _Then, _Else>, _Args...>;

  STDEXEC_MODULE_EXPORT_META
  template <bool _Pred, class _Then, class _Else, class... _Args>
  using __mcall_if_c = __mcall<__if_c<_Pred, _Then, _Else>, _Args...>;

  STDEXEC_MODULE_EXPORT_META
  template <class _Tp>
  struct __mconst
  {
    template <class...>
    using __f = _Tp;
  };

  template <template <class...> class _Try, class _Catch>
  struct __mupon_error_q
  {
    template <class... _Args>
    using __f = __mcall<__if_c<__mcallable_q<_Try, _Args...>, __qi<_Try>, _Catch>, _Args...>;
  };

  template <class _Try, class _Catch>
  struct __mupon_error
  {
    template <class... _Args>
    using __f = __mcall_if_c<__mcallable<_Try, _Args...>, _Try, _Catch, _Args...>;
  };

  //! @brief Adds error propagation to a metafunction.
  //!
  //! `__mcall<__mtry<_Fn>, _Args...>` is the first of the `_Args` that is an
  //! error (see `__merror`) if there is one, and `__mcall<_Fn, _Args...>`
  //! otherwise. An error is itself a variadic template specialization, so a
  //! metafunction that treats its arguments as lists or types to be spliced
  //! would otherwise swallow it.
  STDEXEC_MODULE_EXPORT_META
  template <class _Fn>
  struct __mtry
  {
    template <class... _Args>
    using __f = __mcall_if_c<__merror<__mfind_error<_Args...>>,
                             __mconst<__mfind_error<_Args...>>,
                             _Fn,
                             _Args...>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class _Default>
  using __mwith_default = __mupon_error<_Fn, __mconst<_Default>>;

  STDEXEC_MODULE_EXPORT_META
  template <template <class...> class _Fn, class _Default>
  using __mwith_default_q = __mupon_error_q<_Fn, __mconst<_Default>>;

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class _Default, class... _Args>
  using __mcall_or = __mcall<__mwith_default<_Fn, _Default>, _Args...>;

  template <template <class...> class _Fn, class _Default, class... _Args>
  using __mcall_or_q = __mcall<__mwith_default_q<_Fn, _Default>, _Args...>;

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class _Continuation = __q<__mlist>>
  struct __mtransform
  {
    template <class... _Args>
    using __f = __mcall<_Continuation, __mcall1<_Fn, _Args>...>;
  };

#  define _M0(_Iy, _Ty) , class _Ty ## _Iy
#  define _M1(_Iy, _Fn) __mcall2<_Fn,
#  define _M2(_Iy, _Ty) , _Ty ## _Iy>

  template <std::size_t _Size>
  struct __mfold_left_
  {
    template <class _Fn, class _State STDEXEC_PP_REPEAT(8, _M0, _T), class... _Rest>
    using __f = __mcall<__mfold_left_<sizeof...(_Rest)>,
                        _Fn,
                        STDEXEC_PP_REPEAT(8, _M1, _Fn) _State STDEXEC_PP_REPEAT(8, _M2, _T),
                        _Rest...>;
  };

  template <>
  struct __mfold_left_<0>
  {
    template <class, class _State>
    using __f = _State;
  };

  template <>
  struct __mfold_left_<1>
  {
    template <class _Fn, class _State, class _T0>
    using __f = __mcall2<_Fn, _State, _T0>;
  };

  template <>
  struct __mfold_left_<2>
  {
    template <class _Fn, class _State STDEXEC_PP_REPEAT(2, _M0, _T)>
    using __f = STDEXEC_PP_REPEAT(2, _M1, _Fn) _State STDEXEC_PP_REPEAT(2, _M2, _T);
  };

  template <>
  struct __mfold_left_<3>
  {
    template <class _Fn, class _State STDEXEC_PP_REPEAT(3, _M0, _T)>
    using __f = STDEXEC_PP_REPEAT(3, _M1, _Fn) _State STDEXEC_PP_REPEAT(3, _M2, _T);
  };

  template <>
  struct __mfold_left_<4>
  {
    template <class _Fn, class _State STDEXEC_PP_REPEAT(4, _M0, _T)>
    using __f = STDEXEC_PP_REPEAT(4, _M1, _Fn) _State STDEXEC_PP_REPEAT(4, _M2, _T);
  };

  template <>
  struct __mfold_left_<5>
  {
    template <class _Fn, class _State STDEXEC_PP_REPEAT(5, _M0, _T)>
    using __f = STDEXEC_PP_REPEAT(5, _M1, _Fn) _State STDEXEC_PP_REPEAT(5, _M2, _T);
  };

  template <>
  struct __mfold_left_<6>
  {
    template <class _Fn, class _State STDEXEC_PP_REPEAT(6, _M0, _T)>
    using __f = STDEXEC_PP_REPEAT(6, _M1, _Fn) _State STDEXEC_PP_REPEAT(6, _M2, _T);
  };

  template <>
  struct __mfold_left_<7>
  {
    template <class _Fn, class _State STDEXEC_PP_REPEAT(7, _M0, _T)>
    using __f = STDEXEC_PP_REPEAT(7, _M1, _Fn) _State STDEXEC_PP_REPEAT(7, _M2, _T);
  };

  template <class _Init, class _Fn>
  struct __mfold_left
  {
    template <class... _Args>
    using __f = __mcall<__mfold_left_<sizeof...(_Args)>, _Fn, _Init, _Args...>;
  };

#  undef _M2
#  undef _M1
#  undef _M0

  // for:: [a] -> (a -> b) -> [b]
  template <class _Tp>
  struct __mfor;

  template <template <class...> class _Ap, class... _As>
  struct __mfor<_Ap<_As...>>
  {
    template <class _Fn>
    using __f = __mcall<_Fn, _As...>;
  };

  template <class... _As>
  struct __mfor<__mlist_ptr<_As...>>
  {
    template <class _Fn>
    using __f = __mcall<_Fn, _As...>;
  };

  template <class _Ret, class... _As>
  struct __mfor<_Ret(_As...)>
  {
    template <class _Fn>
    using __f = __mcall<_Fn, _Ret, _As...>;
  };

  template <std::size_t... _Ns>
  struct __mfor<__indices<_Ns...>>
  {
    template <class _Fn>
    using __f = __mcall<_Fn, __msize_t<_Ns>...>;
  };

  template <template <class _Np, _Np...> class _Cp, class _Np, _Np... _Ns>
  struct __mfor<_Cp<_Np, _Ns...>>
  {
    template <class _Fn>
    using __f = __mcall<_Fn, std::integral_constant<_Np, _Ns>...>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <class _Fn, class _List>
  using __mapply = __mcall1<__mfor<_List>, _Fn>;

  template <template <class...> class _Fn, class _List>
  using __mapply_q = __mcall1<__mfor<_List>, __q<_Fn>>;

  template <class _Fn>
  struct __muncurry
  {
    template <class _List>
    using __f = __mapply<_Fn, _List>;
  };

  template <std::size_t _Ny, class _Ty, class _Continuation = __q<__mlist>>
  using __mfill_c = __mapply<__mtransform<__mconst<_Ty>, _Continuation>, __make_indices<_Ny>>;

  template <class _Ny, class _Ty, class _Continuation = __q<__mlist>>
  using __mfill = __mfill_c<_Ny::value, _Ty, _Continuation>;

  template <bool _Empty>
  struct __mconcat_;

  template <class _List = __mlist<>, class... _Tail>
  using __mconcat_result_t =
    decltype(__mconcat_<(sizeof...(_Tail) == 0)>::__f(static_cast<_List *>(nullptr),
                                                      static_cast<_Tail *>(nullptr)...));

  template <>
  struct __mconcat_<true>
  {
    template <class... _As>
    static auto __f(__mlist_ptr<_As...>) -> __mlist<_As...>;
  };

  template <>
  struct __mconcat_<false>
  {
    template <class... _Ts,
              template <class...> class _Ap = __mlist,
              class... _As,
              template <class...> class _Bp = __mlist,
              class... _Bs,
              template <class...> class _Cp = __mlist,
              class... _Cs,
              template <class...> class _Dp = __mlist,
              class... _Ds,
              class... _Tail>
    static auto __f(__mlist_ptr<_Ts...>,
                    _Ap<_As...> *,
                    _Bp<_Bs...> * = nullptr,
                    _Cp<_Cs...> * = nullptr,
                    _Dp<_Ds...> * = nullptr,
                    _Tail *...__tail)
      -> __mconcat_result_t<__mlist<_Ts..., _As..., _Bs..., _Cs..., _Ds...>, _Tail...>;
  };

  template <class _Continuation = __q<__mlist>>
  struct __mconcat
  {
    template <class... _Args>
    using __f = __mapply<_Continuation, __mconcat_result_t<__mlist<>, _Args...>>;
  };

  STDEXEC_MODULE_EXPORT_META
  struct __msize
  {
    template <class... _Ts>
    using __f = __msize_t<sizeof...(_Ts)>;
  };

  struct __msizeof
  {
    template <class _Ty>
    using __f = __msize_t<sizeof(_Ty)>;
  };

  template <class _Ty>
  struct __mcount
  {
    template <class... _Ts>
    using __f = __msize_t<(__same_as<_Ts, _Ty> + ... + 0)>;
  };

  template <class _Fn>
  struct __mcount_if
  {
    template <class... _Ts>
    using __f = __msize_t<(bool(__mcall1<_Fn, _Ts>::value) + ... + 0)>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <class _Tp>
  struct __mcontains
  {
    template <class... _Args>
    using __f = __mbool<(__same_as<_Tp, _Args> || ...)>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <class...>
  struct __mcompose
  {};

  template <class _First>
  struct __mcompose<_First> : _First
  {};

  template <class _Second, class _First>
  struct __mcompose<_Second, _First>
  {
    template <class... _Args>
    using __f = __mcall1<_Second, __mcall<_First, _Args...>>;
  };

  template <class _Last, class _Penultimate, class... _Rest>
  struct __mcompose<_Last, _Penultimate, _Rest...>
  {
    template <class... _Args>
    using __f = __mcall1<_Last, __mcall<__mcompose<_Penultimate, _Rest...>, _Args...>>;
  };

  template <template <class...> class _Second, template <class...> class _First>
  struct __mcompose_q
  {
    template <class... _Args>
    using __f = _Second<_First<_Args...>>;
  };

  template <class _Old, class _New, class _Continuation = __q<__mlist>>
  struct __mreplace
  {
    template <class... _Args>
    using __f = __mcall<_Continuation, __if_c<__same_as<_Args, _Old>, _New, _Args>...>;
  };

  template <class _Old, class _Continuation = __q<__mlist>>
  struct __mremove
  {
    template <class... _Args>
    using __f = __mcall<__mconcat<_Continuation>,
                        __if_c<__same_as<_Args, _Old>, __mlist<>, __mlist<_Args>>...>;
  };

  template <class _Pred, class _Continuation = __q<__mlist>>
  struct __mremove_if
  {
    template <class... _Args>
    using __f =
      __mcall<__mconcat<_Continuation>, __if<__mcall1<_Pred, _Args>, __mlist<>, __mlist<_Args>>...>;
  };

  STDEXEC_MODULE_EXPORT_META
  template <class _Return>
  struct __qf
  {
    template <class... _Args>
    using __f = _Return(_Args...);
  };

  // Portably indexing a type pack:

#  if STDEXEC_CLANG() && !STDEXEC_NO_STDCPP_PACK_INDEXING()

  template <class _Np, class... _Ts>
  using __m_at = _Ts...[_Np::value];

  template <std::size_t _Np, class... _Ts>
  using __m_at_c = _Ts...[_Np];

#  elif STDEXEC_NVCC() && STDEXEC_MSVC()

  // MSVC rejects the pack expansion in nvcc's generated code for the fallback below.
  template <std::size_t _Np, class... _Ts>
    requires(_Np < sizeof...(_Ts))
  using __m_at_c = std::tuple_element_t<_Np, std::tuple<_Ts...>>;

  template <class _Np, class... _Ts>
  using __m_at = __m_at_c<_Np::value, _Ts...>;

#  elif !STDEXEC_NO_STDCPP_PACK_INDEXING() || STDEXEC_HAS_BUILTIN(__type_pack_element)

  // GCC and EDG-based compilers error eagerly on T...[N] when the pack T is
  // non-dependent and empty, even when N is dependent. The same workaround also
  // fixes the issue of mangling the __type_pack_element builtin when __m_at is
  // used in function signatures.

  namespace __detail
  {
    template <bool, bool>
    struct __m_at
    {
#    if STDEXEC_NO_STDCPP_PACK_INDEXING()
      template <std::size_t _Np, class... _Ts>
      using __f = __type_pack_element<_Np, _Ts...>;
#    else
      template <std::size_t _Np, class... _Ts>
      using __f = _Ts...[_Np];
#    endif
    };

    template <bool _Bp>
    struct __m_at<_Bp, true>
    {};
  }  // namespace __detail

  template <std::size_t _Np, class... _Ts>
  using __m_at_c = __detail::__m_at<_Np == ~0ul, sizeof...(_Ts) == 0>::template __f<_Np, _Ts...>;

  template <class _Np, class... _Ts>
  using __m_at = __m_at_c<_Np::value, _Ts...>;

#  else

  namespace __detail
  {
    template <std::size_t>
    using __void_ptr = void *;

    template <class _Ty>
    struct __m_at;

    template <std::size_t... _Is>
    struct __m_at<__indices<_Is...>>
    {
      template <class _Up, class... _Us>
      static _Up __f_(__void_ptr<_Is>..., _Up *, _Us *...);
      template <class... _Ts>
      using __f = decltype(__m_at::__f_(static_cast<__mtype<_Ts> *>(nullptr)...))::__t;
    };
  }  // namespace __detail

  template <std::size_t _Np, class... _Ts>
  using __m_at_c = __detail::__m_at<__make_indices<_Np>>::template __f<_Ts...>;

  template <class _Np, class... _Ts>
  using __m_at = __m_at_c<_Np::value, _Ts...>;

#  endif

  STDEXEC_MODULE_EXPORT_META
  template <class... _As>
  using __mfront = __m_at_c<0, _As...>;

  template <class... _As>
  using __mback = __m_at_c<sizeof...(_As) - 1, _As...>;

  template <class... _As>
    requires(sizeof...(_As) == 1)
  using __msingle = __mfront<_As...>;

  template <class _Default>
  struct __msingle_or
  {
    template <class... _As>
      requires(sizeof...(_As) <= 1)
    using __f = __mfront<_As..., _Default>;
  };

  template <class _Ty, class _Uy>
  using __msame_as = __mbool<STDEXEC_IS_SAME(_Ty, _Uy)>;

  template <class _Ty, class _Uy>
  using __mconvertible_to = __mbool<STDEXEC_IS_CONVERTIBLE_TO(_Ty, _Uy)>;

  template <bool>
  struct __mfind_if_
  {
    template <class _Fn, class _Continuation, class _Head, class... _Tail>
    using __f =
      __mcall_if_c<__mcall1<_Fn, _Head>::value,
                   __mbind_front<_Continuation, _Head>,
                   __mbind_front<__fi<__mfind_if_<(sizeof...(_Tail) != 0)>>, _Fn, _Continuation>,
                   _Tail...>;
  };

  template <>
  struct __mfind_if_<false>
  {
    template <class _Fn, class _Continuation>
    using __f = __mcall<_Continuation>;
  };

  template <class _Fn, class _Continuation = __q<__mlist>>
  struct __mfind_if
  {
    template <class... _Args>
    using __f = __mcall<__mfind_if_<(sizeof...(_Args) != 0)>, _Fn, _Continuation, _Args...>;
  };

  template <class _Needle, class _Continuation = __q<__mlist>>
  struct __mfind
  {
    template <class... _Args>
    using __f =
      __mcall<__mfind_if<__mbind_front<__qi<__msame_as>, _Needle>, _Continuation>, _Args...>;
  };

  template <class _Needle>
  struct __mfind_i
  {
    template <class... _Args>
    using __f = __msize_t<(sizeof...(_Args) - __mcall<__mfind<_Needle, __msize>, _Args...>::value)>;
  };

  template <class... _Booleans>
  using __mand_t = __mbool<(_Booleans::value && ...)>;
  STDEXEC_MODULE_EXPORT_META
  template <class... _Booleans>
  using __mand = __mand_t<_Booleans...>;

  template <class... _Booleans>
  using __mor_t = __mbool<(_Booleans::value || ...)>;
  template <class... _Booleans>
  using __mor = __mor_t<_Booleans...>;

  template <class _Boolean>
  using __mnot_t = __mbool<!_Boolean::value>;
  template <class _Boolean>
  using __mnot = __mnot_t<_Boolean>;

  template <class _Fn>
  struct __mall_of
  {
    template <class... _Args>
    using __f = __mand<__mcall1<_Fn, _Args>...>;
  };

  template <class _Fn>
  struct __mnone_of
  {
    template <class... _Args>
    using __f = __mand<__mnot<__mcall1<_Fn, _Args>>...>;
  };

  template <class _Fn>
  struct __many_of
  {
    template <class... _Args>
    using __f = __mor<__mcall1<_Fn, _Args>...>;
  };

  template <class _Set, class... _Ty>
  concept __mset_contains = (STDEXEC_IS_BASE_OF(__mtype<_Ty>, _Set) && ...);

  STDEXEC_MODULE_EXPORT_META
  template <class _Set, class... _Ty>
  using __mset_contains_t = __mbool<__mset_contains<_Set, _Ty...>>;

  struct __mset_nil;

  namespace __set
  {
    template <class... _Ts>
    struct __inherit : __mtype<__mset_nil>
    {
      template <template <class...> class _Fn>
      using rebind = _Fn<_Ts...>;
    };

    template <class _Ty, class... _Ts>
    struct __inherit<_Ty, _Ts...>
      : __mtype<_Ty>
      , __inherit<_Ts...>
    {
      template <template <class...> class _Fn>
      using rebind = _Fn<_Ty, _Ts...>;
    };

    template <class... _Set>
    auto operator+(__inherit<_Set...> &) -> __inherit<_Set...>;

    template <class... _Set, class _Ty>
    auto operator%(__inherit<_Set...> &, __mtype<_Ty> &) -> __inherit<_Set..., _Ty> &;

    template <class... _Set, class _Ty>
      requires __mset_contains<__inherit<_Set...>, _Ty>
    auto operator%(__inherit<_Set...> &, __mtype<_Ty> &) -> __inherit<_Set...> &;

    template <class _ExpectedSet, class... _Ts>
    concept __mset_eq = (sizeof...(_Ts) == __mapply<__msize, _ExpectedSet>::value)
                     && __mset_contains<_ExpectedSet, _Ts...>;

    template <class _ExpectedSet>
    struct __eq
    {
      template <class... _Ts>
      using __f = __mbool<__mset_eq<_ExpectedSet, _Ts...>>;
    };
  }  // namespace __set

  STDEXEC_MODULE_EXPORT_META
  template <class... _Ts>
  using __mset = __set::__inherit<_Ts...>;

  template <class _Set, class... _Ts>
  using __mset_insert = decltype(+(__declval<_Set &>() % ... % __declval<__mtype<_Ts> &>()));

  STDEXEC_MODULE_EXPORT_META
  template <class... _Ts>
  using __mmake_set = __mset_insert<__mset<>, _Ts...>;

  STDEXEC_MODULE_EXPORT_META
  template <class _Set1, class _Set2>
  concept __mset_eq = __mapply<__set::__eq<_Set1>, _Set2>::value;

  STDEXEC_MODULE_EXPORT_META
  template <class _Continuation = __q<__mlist>>
  struct __munique
  {
#  if STDEXEC_HAS_BUILTIN(__builtin_dedup_pack)
    template <class... _Ts>
    using __f = __mcall<_Continuation, __builtin_dedup_pack<_Ts...>...>;
#  else
    template <class... _Ts>
    using __f = __mapply<_Continuation, __mmake_set<_Ts...>>;
#  endif
  };

  namespace __detail
  {
    // Does the first name come before the second, as strcmp orders them?
    consteval auto __mname_less(char const *__lhs, char const *__rhs) noexcept -> bool
    {
#  if STDEXEC_HAS_BUILTIN(__builtin_strcmp)
      // The compiler compares the names itself: much faster than a loop that
      // it interprets.
      return __builtin_strcmp(__lhs, __rhs) < 0;
#  else
      for (; *__lhs == *__rhs && *__lhs != '\0'; ++__lhs, ++__rhs)
        ;
      return static_cast<unsigned char>(*__lhs) < static_cast<unsigned char>(*__rhs);
#  endif
    }

    // The permutation that sorts a list of types: the indices of the types, in
    // the order of their names.
    //
    // (A function of the types, and not of an array of their names: GCC
    // evaluates it measurably faster.)
    template <class... _Ts>
    consteval auto __msort_impl() noexcept -> std::array<std::size_t, sizeof...(_Ts)>
    {
      // (The array types are named explicitly: CTAD can't deduce one from an
      // empty pack.)
      std::array<char const *, sizeof...(_Ts)> const __names{
        __detail::__get_function_name<_Ts>()...};
      // An insertion sort: the lists are short, and for a short list it does
      // the least work in the compiler's interpreter. (Including <algorithm>
      // just for std::ranges::sort is not worth its parse time, either.)
      std::array<std::size_t, sizeof...(_Ts)> __arr{};
      for (std::size_t __i = 0; __i < sizeof...(_Ts); ++__i)
      {
        std::size_t __j = __i;
        for (; __j > 0 && __detail::__mname_less(__names[__i], __names[__arr[__j - 1]]); --__j)
          __arr[__j] = __arr[__j - 1];
        __arr[__j] = __i;
      }
      return __arr;
    }

    template <class _Continuation, auto _Order, class = __make_indices<_Order.size()>>
    struct __msort_apply;

    template <class _Continuation, auto _Order, std::size_t... _Is>
    struct __msort_apply<_Continuation, _Order, __indices<_Is...>>
    {
      template <class... _Ts>
      using __f = __mcall<_Continuation, __m_at_c<_Order[_Is], _Ts...>...>;
    };
  }  // namespace __detail

  // Sorts a list of types, so that lists of the same types in different orders
  // become the same list. The order is that of the pretty names of a function
  // of each type: it is the same in every translation unit, but it is not
  // otherwise meaningful, and it differs between compilers.
  //
  // (The names are compared whole, and the types are picked from the list by
  // their sorted indices. That costs a small fraction of what sorting
  // __mtypeid values and splicing them back into types does.)
  STDEXEC_MODULE_EXPORT_META
  template <class _Continuation = __q<__mlist>>
  struct __msort
  {
    template <class... _Ts>
    using __f = __detail::__msort_apply<_Continuation,
                                        __detail::__msort_impl<_Ts...>()>::template __f<_Ts...>;
  };
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW
