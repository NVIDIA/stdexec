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

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "__concepts.hpp"
#  include "__domain.hpp"
#  include "__meta.hpp"
#  include "__type_traits.hpp"

#  include "__prologue.hpp"

STDEXEC_PRAGMA_IGNORE_EDG(type_qualifiers_ignored_on_reference)

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  //////////////////////////////////////////////////////////////////////////////
  // [exec.snd.transform]
  namespace __detail
  {
    // A transformation step applied to the result of an earlier one returns a
    // reference to its argument when it leaves the sender as it is. When the
    // earlier step returned a new sender by value, that reference would
    // outlive it, so the step's result is returned by value instead.
    template <class _Arg, class _Result>
    using __step_result_t = __if_c<std::is_reference_v<_Arg> || !std::is_reference_v<_Result>,
                                   _Result,
                                   __decay_t<_Result>>;

    template <class _Arg, class _Result>
    inline constexpr bool __nothrow_step_result = std::is_reference_v<_Arg>
                                               || !std::is_reference_v<_Result>
                                               || __nothrow_decay_copyable<_Result>;

    template <class _Arg, auto _DeclFn>
    STDEXEC_ATTRIBUTE(nodiscard, host, device)
    consteval auto __step_declfn() noexcept
    {
      using __result_t = decltype(_DeclFn());
      if constexpr (__merror<__result_t>)
      {
        return _DeclFn;
      }
      else
      {
        return __declfn<__step_result_t<_Arg, __result_t>,
                        (noexcept(_DeclFn()) && __nothrow_step_result<_Arg, __result_t>)>();
      }
    }

    template <class _OpTag, class _Sndr, class _Env>
    concept __has_tag_transform_sender = requires {
      requires __has_transform_sender<tag_of_t<_Sndr>, _OpTag, _Sndr, _Env>;
    };

    template <class _Domain, class _OpTag>
    struct __transform_sender
    {
      template <class _Sndr, class _Env>
      using __domain_for_t =
        __if_c<__has_transform_sender<_Domain, _OpTag, _Sndr, _Env>, _Domain, default_domain>;

      // Whether this step is default_domain's, which returns the sender as it
      // is. A caller holding a new sender an earlier step returned by value
      // skips such a step, so that the sender can be returned without being
      // moved.
      //
      // (The tag's transformation is checked only when the domain's isn't: naming the concept
      // would check it even where `&&` skips it, and checking it can instantiate the tag's
      // default transformation, which a domain that transforms the sender replaces.)
      template <class _Sndr, class _Env>
      static consteval auto __is_leaves_alone() noexcept -> bool
      {
        if constexpr (__same_as<__domain_for_t<_Sndr, _Env>, default_domain>)
        {
          return !__has_tag_transform_sender<_OpTag, _Sndr, _Env>;
        }
        else
        {
          return false;
        }
      }

      template <class _Sndr, class _Env>
      static constexpr bool __leaves_alone = __is_leaves_alone<_Sndr, _Env>();

      template <class _Sndr, class _Env, bool _Nothrow = true>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      static consteval auto __get_declfn() noexcept
      {
        using __domain_t = __domain_for_t<_Sndr, _Env>;
        using __result_t = __transform_sender_result_t<__domain_t, _OpTag, _Sndr, _Env>;

        constexpr bool __is_nothrow =
          __has_nothrow_transform_sender<__domain_t, _OpTag, _Sndr, _Env>;

        if constexpr (__merror<__result_t>)
        {
          return __declfn<__result_t>();
        }
        else if constexpr (__same_as<__decay_t<__result_t>, __decay_t<_Sndr>>)
        {
          return __declfn<__result_t, (_Nothrow && __is_nothrow)>();
        }
        else if constexpr (__same_as<_OpTag, start_t>)
        {
          if constexpr (__leaves_alone<__result_t, _Env>)
          {
            return __declfn<__result_t, (_Nothrow && __is_nothrow)>();
          }
          else
          {
            return __step_declfn<__result_t,
                                 __get_declfn<__result_t, _Env, (_Nothrow && __is_nothrow)>()>();
          }
        }
        else
        {
          using __transform_recurse_t =
            __transform_sender<__completing_domain_t<void, __result_t, _Env>, set_value_t>;
          if constexpr (__transform_recurse_t::template __leaves_alone<__result_t, _Env>)
          {
            return __declfn<__result_t, (_Nothrow && __is_nothrow)>();
          }
          else
          {
            return __step_declfn<
              __result_t,
              __transform_recurse_t::template __get_declfn<__result_t,
                                                           _Env,
                                                           (_Nothrow && __is_nothrow)>()>();
          }
        }
      }

      template <class _Sndr>
      STDEXEC_ATTRIBUTE(nodiscard, host, device, always_inline)
      constexpr auto
      operator()(_Sndr&& __sndr) const noexcept(__nothrow_move_constructible<_Sndr>) -> _Sndr
      {
        return static_cast<_Sndr&&>(__sndr);
      }

      template <class _Sndr, class _Env, auto _DeclFn = __get_declfn<_Sndr, _Env>()>
        requires __callable<__mtypeof<_DeclFn>>
      STDEXEC_ATTRIBUTE(nodiscard, host, device)
      constexpr auto operator()(_Sndr&& __sndr, _Env const & __env) const
        noexcept(noexcept(_DeclFn())) -> decltype(_DeclFn())
      {
        using __domain_t = __domain_for_t<_Sndr, _Env>;
        using __result_t = __transform_sender_result_t<__domain_t, _OpTag, _Sndr, _Env>;

        if constexpr (__same_as<__decay_t<__result_t>, __decay_t<_Sndr>>)
        {
          return __domain_t().transform_sender(_OpTag(), static_cast<_Sndr&&>(__sndr), __env);
        }
        else if constexpr (__same_as<_OpTag, start_t>)
        {
          if constexpr (__leaves_alone<__result_t, _Env>)
          {
            return __domain_t().transform_sender(_OpTag(), static_cast<_Sndr&&>(__sndr), __env);
          }
          else
          {
            return (
              *this)(__domain_t().transform_sender(_OpTag(), static_cast<_Sndr&&>(__sndr), __env),
                     __env);
          }
        }
        else
        {
          using __transform_recurse_t =
            __transform_sender<__completing_domain_t<void, __result_t, _Env>, set_value_t>;
          if constexpr (__transform_recurse_t::template __leaves_alone<__result_t, _Env>)
          {
            return __domain_t().transform_sender(_OpTag(), static_cast<_Sndr&&>(__sndr), __env);
          }
          else
          {
            return __transform_recurse_t()(
              __domain_t().transform_sender(_OpTag(), static_cast<_Sndr&&>(__sndr), __env),
              __env);
          }
        }
      }
    };
  }  // namespace __detail

  struct transform_sender_t
  {
   private:
    template <class _Fn1, class _Fn2>
    struct __compose
    {
      template <class _Sndr, class _Env>
      using __first_t = __call_result_t<_Fn2, _Sndr, _Env const &>;

      template <class _Sndr, class _Env>
      using __second_t = __call_result_t<_Fn1, __first_t<_Sndr, _Env>, _Env const &>;

      // When the second step leaves alone what the first returns, it's skipped,
      // so that a new sender the first returns by value isn't moved.
      template <class _Sndr, class _Env>
        requires(_Fn1::template __leaves_alone<__first_t<_Sndr, _Env>, _Env>)
      STDEXEC_ATTRIBUTE(nodiscard, host, device, always_inline)
      constexpr auto operator()(_Sndr&& __sndr, _Env const & __env) const
        noexcept(__nothrow_callable<_Fn2, _Sndr, _Env const &>) -> __first_t<_Sndr, _Env>
      {
        return _Fn2()(static_cast<_Sndr&&>(__sndr), __env);
      }

      template <class _Sndr, class _Env>
      STDEXEC_ATTRIBUTE(nodiscard, host, device, always_inline)
      constexpr auto operator()(_Sndr&& __sndr, _Env const & __env) const noexcept(
        noexcept(_Fn1()(_Fn2()(static_cast<_Sndr&&>(__sndr), __env), __env))
        && __detail::__nothrow_step_result<__first_t<_Sndr, _Env>, __second_t<_Sndr, _Env>>)
        -> __detail::__step_result_t<__first_t<_Sndr, _Env>, __second_t<_Sndr, _Env>>
      {
        return _Fn1()(_Fn2()(static_cast<_Sndr&&>(__sndr), __env), __env);
      }
    };

    // Two-phase transformation per P3826R0
    // 1. Completing domain transformation (where the sender completes)
    // 2. Starting domain transformation (where the operation state starts)
    template <class _Sndr, class _Env>
    using __impl_fn_t =
      __compose<__detail::__transform_sender<__detail::__starting_domain_t<_Env>, start_t>,
                __detail::__transform_sender<__detail::__completing_domain_t<void, _Sndr, _Env>,
                                             set_value_t>>;

    // Does neither step transform the sender? Then transform_sender returns it as it is,
    // without composing the steps.
    template <class _Sndr, class _Env>
    static constexpr bool __leaves_alone =
      __detail::__transform_sender<__detail::__starting_domain_t<_Env>,
                                   start_t>::template __leaves_alone<_Sndr, _Env>
      && __detail::__transform_sender<__detail::__completing_domain_t<void, _Sndr, _Env>,
                                      set_value_t>::template __leaves_alone<_Sndr, _Env>;

   public:
    // NOT TO SPEC:
    template <class _Sndr>
    STDEXEC_ATTRIBUTE(nodiscard, host, device, always_inline)
    constexpr auto operator()(_Sndr&& __sndr) const  //
      noexcept(__nothrow_move_constructible<_Sndr>) -> _Sndr
    {
      return static_cast<_Sndr&&>(__sndr);
    }

    template <class _Sndr, class _Env>
      requires __leaves_alone<_Sndr, _Env>
    STDEXEC_ATTRIBUTE(nodiscard, host, device, always_inline)
    constexpr auto operator()(_Sndr&& __sndr, _Env const &) const noexcept -> _Sndr&&
    {
      return static_cast<_Sndr&&>(__sndr);
    }

    // (__impl_fn_t is named in the return type, not in a default template argument, which
    // would be substituted before the constraint is checked.)
    template <class _Sndr, class _Env>
      requires(!__leaves_alone<_Sndr, _Env>)
    STDEXEC_ATTRIBUTE(nodiscard, host, device, always_inline)
    constexpr auto operator()(_Sndr&& __sndr, _Env const & __env) const
      noexcept(__nothrow_callable<__impl_fn_t<_Sndr, _Env>, _Sndr, _Env const &>)
        -> __call_result_t<__impl_fn_t<_Sndr, _Env>, _Sndr, _Env const &>
    {
      return __impl_fn_t<_Sndr, _Env>()(static_cast<_Sndr&&>(__sndr), __env);
    }
  };

  STDEXEC_GLOBAL_CONSTANT transform_sender_t transform_sender{};

  //////////////////////////////////////////////////////////////////////////////
  template <class _Tag, class _Domain, class _Sender, class... _Args>
  concept __has_implementation_for =
    __detail::__has_apply_sender<_Domain, _Tag, _Sender, _Args...>
    || __detail::__has_apply_sender<default_domain, _Tag, _Sender, _Args...>;

  //////////////////////////////////////////////////////////////////////////////
  // [exec.snd.apply]
  STDEXEC_MODULE_EXPORT
  STDEXEC_GLOBAL_CONSTANT struct apply_sender_t
  {
    template <class _Domain, class _Tag, class _Sender, class... _Args>
      requires __has_implementation_for<_Tag, _Domain, _Sender, _Args...>
    STDEXEC_ATTRIBUTE(always_inline)
    auto
    operator()(_Domain __dom, _Tag, _Sender&& __sndr, _Args&&... __args) const -> decltype(auto)
    {
      if constexpr (__detail::__has_apply_sender<_Domain, _Tag, _Sender, _Args...>)
      {
        return __dom.apply_sender(_Tag(),
                                  static_cast<_Sender&&>(__sndr),
                                  static_cast<_Args&&>(__args)...);
      }
      else
      {
        return default_domain().apply_sender(_Tag(),
                                             static_cast<_Sender&&>(__sndr),
                                             static_cast<_Args&&>(__args)...);
      }
    }
  } apply_sender{};

  STDEXEC_MODULE_EXPORT
  template <class _Domain, class _Tag, class _Sender, class... _Args>
  using apply_sender_result_t = __call_result_t<apply_sender_t, _Domain, _Tag, _Sender, _Args...>;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Sender, class _Scheduler, class _Env, class _Tag = set_value_t>
  concept __completes_on =
    __decays_to<__call_result_t<get_completion_scheduler_t<_Tag>, env_of_t<_Sender>, _Env>,
                _Scheduler>;
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
