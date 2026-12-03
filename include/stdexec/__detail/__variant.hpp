/*
 * Copyright (c) 2024 NVIDIA Corporation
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

#  include "__meta.hpp"
#  include "__scope.hpp"
#  include "__type_traits.hpp"
#  include "__utility.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <memory>
#    include <new>
#    include <utility>
#  endif

/********************************************************************************/
/* NB: The variant type implemented here default-constructs into the valueless  */
/* state. This is different from std::variant which default-constructs into the */
/* first alternative. This is done to simplify the implementation and to avoid  */
/* the need for a default constructor for each alternative type.                */
/********************************************************************************/

#  include "__prologue.hpp"

STDEXEC_PRAGMA_IGNORE_GNU("-Wmissing-braces")

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
#  if STDEXEC_NVHPC()
  enum __variant_npos_t : std::size_t
  {
    __variant_npos = ~0UL
  };
#  else
  STDEXEC_GLOBAL_CONSTANT std::size_t __variant_npos = ~0UL;
#  endif

  struct __monostate
  {};

  struct __visit_t
  {
    template <class _Fn, class _Variant, class... _As>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto operator()(_Fn &&__fn, _Variant &&__var, _As &&...__as) const noexcept(  //
      noexcept(__var.__visit(__declval<_Fn>(), __declval<_Variant>(), __declval<_As>()...)))
      -> decltype(auto)
    {
      return __var.__visit(static_cast<_Fn &&>(__fn),
                           static_cast<_Variant &&>(__var),
                           static_cast<_As &&>(__as)...);
    }
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  STDEXEC_GLOBAL_CONSTANT __visit_t __visit{};

  namespace __var
  {
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __mk_index_guard(std::size_t &__index, std::size_t __new) noexcept
    {
      __index = __new;
      return __scope_guard{[&__index]() noexcept { __index = __variant_npos; }};
    }

    template <std::size_t _Ny, class _Variant>
    using __variant_alternative_t =
      __copy_cvref_t<_Variant, typename std::remove_reference_t<_Variant>::template __at_t<_Ny>>;

    template <std::size_t _Ny, class _Variant>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get(_Variant &&__var) noexcept -> __variant_alternative_t<_Ny, _Variant> &&
    {
      return __var.template __get<_Ny>(static_cast<_Variant &&>(__var));
    }

    template <size_t _Ny, class _Result, class _Fn, class _Self, class... _Us>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __visit_alt(_Fn &&__fn, _Self &&__self, _Us &&...__us) -> _Result
    {
      return static_cast<_Fn &&>(__fn)(static_cast<_Us &&>(__us)...,
                                       __var::__get<_Ny>(static_cast<_Self &&>(__self)));
    }

    template <class _Fn, class... _As>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __mk_emplace_from_fn(_Fn &&__fn, _As &&...__as) noexcept
    {
      return STDEXEC::__emplace_from(
        [&]() noexcept(__nothrow_callable<_Fn, _As...>)
        { return static_cast<_Fn &&>(__fn)(static_cast<_As &&>(__as)...); });
    }

    // Storage for the alternatives of a __variant. A union, rather than a byte buffer, so
    // that the alternatives' lifetimes can be managed in constant evaluation.
    template <class... _Ts>
    union __union;

    template <>
    union __union<>
    {};

    template <class _Head, class... _Tail>
    union __union<_Head, _Tail...>
    {
      STDEXEC_ATTRIBUTE(host, device)
      constexpr __union() noexcept {}  // NOLINT(modernize-use-equals-default)

      STDEXEC_ATTRIBUTE(host, device)
      constexpr ~__union() {}  // NOLINT(modernize-use-equals-default)

      _Head             __head_;
      __union<_Tail...> __tail_;
    };

    // Returns the _Ny-th alternative of a __union.
    // @pre It is the active alternative.
    template <std::size_t _Ny, class _Union>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto __union_get(_Union &__u) noexcept -> auto &
    {
      if constexpr (_Ny == 0)
      {
        return __u.__head_;
      }
      else
      {
        return __var::__union_get<_Ny - 1>(__u.__tail_);
      }
    }

    // Returns a pointer to the storage of the _Ny-th alternative of a __union with no
    // active alternative, at which it may be constructed. The nested unions enclosing it
    // are made active along the way, which constant evaluation requires and which is
    // otherwise a no-op.
    template <std::size_t _Ny, class _Union>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto __union_activate(_Union &__u) noexcept
    {
      if constexpr (_Ny == 0)
      {
        return std::addressof(__u.__head_);
      }
      else
      {
        std::construct_at(std::addressof(__u.__tail_));
        return __var::__union_activate<_Ny - 1>(__u.__tail_);
      }
    }

    template <auto _Idx, class... _Ts>
    class __variant;

    template <>
    class __variant<__indices<>{}>
    {
     public:
      STDEXEC_ATTRIBUTE(host, device)
      constexpr __variant(__no_init_t) noexcept {}

      template <class _Fn, class... _Us>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr void __visit(_Fn &&, _Us &&...) const noexcept
      {
        STDEXEC_ASSERT(false);
      }

      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto index() noexcept -> std::size_t
      {
        return __variant_npos;
      }

      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __is_valueless() noexcept -> bool
      {
        return true;
      }
    };

    template <std::size_t... _Is, __indices<_Is...> _Idx, class... _Ts>
    class __variant<_Idx, _Ts...>
    {
      struct __move_visitor
      {
        template <class _Self, class _Ty>
        STDEXEC_ATTRIBUTE(host, device)
        constexpr void operator()(_Self &__self, _Ty &&__val) const  //
          noexcept(__nothrow_decay_copyable<_Ty>)
        {
          __self.template emplace<__decay_t<_Ty>>(static_cast<_Ty &&>(__val));
        }
      };

      struct __copy_visitor
      {
        template <class _Self, class _Ty>
        STDEXEC_ATTRIBUTE(host, device)
        constexpr void operator()(_Self &__self, _Ty const &__val) const  //
          noexcept(__nothrow_decay_copyable<_Ty>)
        {
          __self.template emplace<__decay_t<_Ty>>(__val);
        }
      };

      STDEXEC_ATTRIBUTE(host, device)
      constexpr void __destroy() noexcept
      {
        auto __index = std::exchange(__index_, __variant_npos);
        if (__variant_npos != __index)
        {
          ((_Is == __index ? std::destroy_at(std::addressof(__var::__union_get<_Is>(__storage_)))
                           : void(0)),
           ...);
        }
      }

      std::size_t     __index_{__variant_npos};
      __union<_Ts...> __storage_;

     public:
      template <std::size_t _Ny>
      using __at_t = __m_at_c<_Ny, _Ts...>;

      // Construct into the valueless state:
      STDEXEC_ATTRIBUTE(host, device)
      constexpr explicit __variant(__no_init_t) noexcept {}

      STDEXEC_ATTRIBUTE(host, device)
      constexpr __variant(__variant &&__other) noexcept(__nothrow_move_constructible<_Ts...>)
        requires(std::move_constructible<_Ts> && ...)
      {
        if (!__other.__is_valueless())
        {
          __visit(__move_visitor{}, std::move(__other), *this);
        }
      }

      STDEXEC_ATTRIBUTE(host, device)
      constexpr __variant(__variant const &__other) noexcept(__nothrow_copy_constructible<_Ts...>)
        requires(std::copy_constructible<_Ts> && ...)
      {
        if (!__other.__is_valueless())
        {
          __visit(__copy_visitor{}, __other, *this);
        }
      }

      STDEXEC_ATTRIBUTE(host, device)
      constexpr ~__variant()
      {
        __destroy();
      }

      STDEXEC_ATTRIBUTE(host, device)
      constexpr __variant &
      operator=(__variant &&__other) noexcept(__nothrow_move_constructible<_Ts...>)
        requires(std::move_constructible<_Ts> && ...)
      {
        if (this != &__other)
        {
          __destroy();
          if (!__other.__is_valueless())
          {
            __visit(__move_visitor{}, std::move(__other), *this);
          }
        }
        return *this;
      }

      STDEXEC_ATTRIBUTE(host, device)
      constexpr __variant &operator=(__variant const &__other)
        requires(std::copy_constructible<_Ts> && ...)
      {
        if (this != &__other)
        {
          __destroy();
          if (!__other.__is_valueless())
          {
            __visit(__copy_visitor{}, __other, *this);
          }
        }
        return *this;
      }

      [[nodiscard]]
      STDEXEC_ATTRIBUTE(host, device, always_inline)  //
        constexpr auto __data() noexcept -> void *
      {
        return std::addressof(__storage_);
      }

      [[nodiscard]]
      STDEXEC_ATTRIBUTE(host, device, always_inline)  //
        constexpr auto __data() const noexcept -> void const *
      {
        return std::addressof(__storage_);
      }

      [[nodiscard]]
      STDEXEC_ATTRIBUTE(host, device, always_inline)  //
        constexpr auto index() const noexcept -> std::size_t
      {
        return __index_;
      }

      [[nodiscard]]
      STDEXEC_ATTRIBUTE(host, device, always_inline)  //
        constexpr auto __is_valueless() const noexcept -> bool
      {
        return __index_ == __variant_npos;
      }

      // The following emplace functions must take great care to avoid
      // use-after-free bugs. If the object being constructed calls `start` on a
      // newly created operation state (as does the object returned from
      // `submit`), and if `start` completes inline, it could cause the
      // destruction of the outer operation state that owns *this. The function
      // below uses the following pattern to avoid this:
      // 1. Store the new index in __index_.
      // 2. Create a scope guard that will reset __index_ to __variant_npos if
      //    the constructor throws.
      // 3. Construct the new object in the storage, which may cause the
      //    invalidation of *this. The emplace function must not access any
      //    members of *this after this point.
      // 4. Dismiss the scope guard, which will leave __index_ set to the new
      //    index.
      // 5. Return a reference to the new object -- which may be invalid!
      //    Calling code must be aware of the danger.
      template <class _Ty, class... _As>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto emplace(_As &&...__as) noexcept(__nothrow_constructible_from<_Ty, _As...>)
        -> _Ty &
      {
        constexpr std::size_t __new_index = STDEXEC::__index_of<_Ty, _Ts...>();
        static_assert(__new_index != __variant_npos, "Type not in variant");

        __destroy();
        auto  __sg  = __mk_index_guard(__index_, __new_index);
        auto *__ptr = std::construct_at(__var::__union_activate<__new_index>(__storage_),
                                        static_cast<_As &&>(__as)...);
        __sg.__dismiss();
        return *__ptr;
      }

      template <std::size_t _Ny, class... _As>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto emplace(_As &&...__as)
        noexcept(__nothrow_constructible_from<__at_t<_Ny>, _As...>) -> __at_t<_Ny> &
      {
        static_assert(_Ny < sizeof...(_Ts), "variant index is too large");

        __destroy();
        auto  __sg  = __mk_index_guard(__index_, _Ny);
        auto *__ptr = std::construct_at(__var::__union_activate<_Ny>(__storage_),
                                        static_cast<_As &&>(__as)...);
        __sg.__dismiss();
        return *__ptr;
      }

      template <std::size_t _Ny, class _Fn, class... _As>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto __emplace_from(_Fn &&__fn, _As &&...__as)
        noexcept(__nothrow_callable<_Fn, _As...>) -> __at_t<_Ny> &
      {
        using __value_t = __at_t<_Ny>;
        static_assert(__same_as<__call_result_t<_Fn, _As...>, __value_t>,
                      "callable does not return the correct type");

        __destroy();
        auto __sg = __mk_index_guard(__index_, _Ny);
        STDEXEC_IF_CONSTEVAL
        {
          auto *__ptr = std::construct_at(
            __var::__union_activate<_Ny>(__storage_),
            __var::__mk_emplace_from_fn(static_cast<_Fn &&>(__fn), static_cast<_As &&>(__as)...));
          __sg.__dismiss();
          return *__ptr;
        }
        else
        {
          auto *__ptr = ::new (static_cast<void *>(__var::__union_activate<_Ny>(__storage_)))
            __value_t(static_cast<_Fn &&>(__fn)(static_cast<_As &&>(__as)...));
          __sg.__dismiss();
          return *__ptr;
        }
      }

      template <class _Fn, class... _As>
      STDEXEC_ATTRIBUTE(host, device, always_inline)
      constexpr auto __emplace_from(_Fn &&__fn, _As &&...__as)
        noexcept(__nothrow_callable<_Fn, _As...>) -> __call_result_t<_Fn, _As...> &
      {
        using __result_t                  = __call_result_t<_Fn, _As...>;
        constexpr std::size_t __new_index = STDEXEC::__index_of<__result_t, _Ts...>();
        static_assert(__new_index != __variant_npos, "Type not in variant");
        return __emplace_from<__new_index>(static_cast<_Fn &&>(__fn), static_cast<_As &&>(__as)...);
      }

      template <class _Fn, class _Self, class... _Us>
        requires(__callable<_Fn, _Us..., __copy_cvref_t<_Self, _Ts>> && ...)
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __visit(_Fn &&__fn, _Self &&__self, _Us &&...__us)
        noexcept((__nothrow_callable<_Fn, _Us..., __copy_cvref_t<_Self, _Ts>> && ...))
          -> decltype(auto)
      {
        using __result_t   = __call_result_t<_Fn, _Us..., __copy_cvref_t<_Self, __at_t<0>>>;
        using __visit_fn_t = decltype(&__var::__visit_alt<0, __result_t, _Fn, _Self, _Us...>);
        STDEXEC_CONSTEXPR_LOCAL __visit_fn_t __vtable[] = {
          &__var::__visit_alt<_Is, __result_t, _Fn, _Self, _Us...>...};
        STDEXEC_ASSERT(__self.__index_ != __variant_npos);
        return (*__vtable[__self.__index_])(static_cast<_Fn &&>(__fn),
                                            static_cast<_Self &&>(__self),
                                            static_cast<_Us &&>(__us)...);
      }

      void swap(__variant &__other) noexcept(__nothrow_move_constructible<_Ts...>)
      {
        std::swap(*this, __other);
      }

      template <std::size_t _Ny, class _Self>
      STDEXEC_ATTRIBUTE(nodiscard, host, device, always_inline)
      static constexpr auto __get(_Self &&__self) noexcept -> __copy_cvref_t<_Self, __at_t<_Ny>> &&
      {
        STDEXEC_ASSERT(_Ny == __self.__index_);
        return static_cast<__copy_cvref_t<_Self, __at_t<_Ny>> &&>(
          __var::__union_get<_Ny>(__self.__storage_));
      }
    };

    template <class... _Ts>
    using __variant_base_t = __variant<__indices_for<_Ts...>{}, _Ts...>;
  }  // namespace __var

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _Ts>
  struct __variant : __var::__variant_base_t<_Ts...>
  {
    using __var::__variant_base_t<_Ts...>::__variant_base_t;
  };

  template <class... Ts>
  using __uniqued_variant = __mcall<__munique<__qq<__variant>>, __decay_t<Ts>...>;
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
