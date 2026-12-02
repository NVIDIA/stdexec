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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "../functional.hpp"
#  include "__completion_signatures.hpp"
#  include "__concat_completion_signatures.hpp"
#  include "__concepts.hpp"
#  include "__diagnostics.hpp"
#  include "__matching_completion_signature.hpp"
#  include "__meta.hpp"
#  include "__receivers.hpp"
#  include "__sender_facade.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"
#  include "__variant.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <exception>
#    include <tuple>
#    include <type_traits>
#  endif

#  include "__prologue.hpp"

// Turnkey, reference-aware storage for the completions of an operation, for later
// examination (__visit_stored_completion) or transmission (complete). See P4288.
//
// (Not standardized: exec:: exposes these under their P4288 names.)
//
// This diverges from P4288 in that a stored completion holds its arguments in an
// STDEXEC::__tuple rather than a std::tuple, so that it can be used in device code.
// Therefore __storage_for_completion_signature has no arguments() (which would return a
// reference to a std::tuple that it does not have). And besides forward_arguments(), which
// returns a std::tuple of references, it has __forward_arguments(), which returns an
// STDEXEC::__tuple of references and can be used in device code.
//
// The storage works with the sender facade:
//
//   - complete(__rcvr), where __rcvr is the receiver of a facade algorithm's state in the
//     walk (__facade::__walking_receiver), returns the token of every completion that it
//     can send, rather than whether it sent one.
//   - __visit_stored_completion(__visitor, __storages...) returns the union of the tokens
//     that the visitor returns, when it returns tokens.
//
// So a handler can send a stored completion with
//
//   return std::move(__state.__storage_).complete(__state.__rcvr_);
//
// or with
//
//   return STDEXEC::__visit_stored_completion(
//     __overload{[&]() noexcept { return __effects<>(); },
//                [&]<class _Completion>(_Completion&& __completion) noexcept { ... }},
//     std::move(__state.__storage_));

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class>
  struct __storage_for_completion_signature;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Tag, class... _Args>
  struct __storage_for_completion_signature<_Tag(_Args...)>
  {
    using tag_type                 = _Tag;
    using signature_type           = _Tag(_Args...);
    using __normalized_signature_t = _Tag(_Args &&...);

   private:
    using __tuple_t = __tuple<_Args...>;

    struct __forward_as_tuple_t
    {
      template <class... _Ts>
      constexpr auto operator()(_Ts &&...__args) const noexcept -> std::tuple<_Ts &&...>
      {
        return {static_cast<_Ts &&>(__args)...};
      }
    };

    struct __forward_as_internal_tuple_t
    {
      template <class... _Ts>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto operator()(_Ts &&...__args) const noexcept -> __tuple<_Ts &&...>
      {
        return {static_cast<_Ts &&>(__args)...};
      }
    };

   public:
    template <class... _OtherArgs>
      requires(sizeof...(_OtherArgs) == sizeof...(_Args))
           && (std::is_constructible_v<_Args, _OtherArgs> && ...)
    STDEXEC_ATTRIBUTE(host, device)
    constexpr explicit __storage_for_completion_signature(_Tag, _OtherArgs &&...__args)
      noexcept((std::is_nothrow_constructible_v<_Args, _OtherArgs> && ...))
      : __args_{static_cast<_OtherArgs &&>(__args)...}
    {}

    STDEXEC_ATTRIBUTE(host, device)
    static constexpr auto tag() noexcept -> _Tag
    {
      return {};
    }

    constexpr auto forward_arguments() & noexcept
    {
      return STDEXEC::__apply(__forward_as_tuple_t{}, __args_);
    }

    constexpr auto forward_arguments() const & noexcept
    {
      return STDEXEC::__apply(__forward_as_tuple_t{}, __args_);
    }

    constexpr auto forward_arguments() && noexcept
    {
      return STDEXEC::__apply(__forward_as_tuple_t{}, static_cast<__tuple_t &&>(__args_));
    }

    constexpr auto forward_arguments() const && noexcept
    {
      return STDEXEC::__apply(__forward_as_tuple_t{}, static_cast<__tuple_t const &&>(__args_));
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __forward_arguments() & noexcept
    {
      return STDEXEC::__apply(__forward_as_internal_tuple_t{}, __args_);
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __forward_arguments() const & noexcept
    {
      return STDEXEC::__apply(__forward_as_internal_tuple_t{}, __args_);
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __forward_arguments() && noexcept
    {
      return STDEXEC::__apply(__forward_as_internal_tuple_t{}, static_cast<__tuple_t &&>(__args_));
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __forward_arguments() const && noexcept
    {
      return STDEXEC::__apply(__forward_as_internal_tuple_t{},
                              static_cast<__tuple_t const &&>(__args_));
    }

   private:
    __tuple_t __args_;
  };

  namespace __completion_storage
  {
    template <class _Signatures, class _Tag, class... _Args>
    using __storage_for_arrival_t = __storage_for_completion_signature<
      __matching_completion_signature_t<_Signatures, _Tag, _Args...>>;

    template <class>
    struct __variant_for_signatures;

    template <class... _Signatures>
    struct __variant_for_signatures<completion_signatures<_Signatures...>>
    {
      using __t = __uniqued_variant<__storage_for_completion_signature<_Signatures>...>;
    };

    template <class>
    struct __nothrow_storable;

    template <class _Tag, class... _Args>
    struct __nothrow_storable<_Tag(_Args...)>
    {
      static constexpr bool value = (std::is_nothrow_constructible_v<_Args, _Args> && ...);
    };

    template <class, class...>
    struct __arrival_storable;

    template <class _Tag, class... _StoredArgs, class... _Args>
    struct __arrival_storable<__storage_for_completion_signature<_Tag(_StoredArgs...)>, _Args...>
    {
      static constexpr bool value =
        sizeof...(_StoredArgs) == sizeof...(_Args)
        && ((std::is_reference_v<_StoredArgs> || !std::is_lvalue_reference_v<_Args>) && ...);
    };

    struct __ambiguous_normalized_completion_signatures;
    struct __non_persistable_completion_signature;

    template <class>
    struct __persistable_completion_signature;

    template <class _Tag, class... _Args>
    struct __persistable_completion_signature<_Tag(_Args...)>
    {
      static constexpr bool value =
        ((std::is_reference_v<_Args> || std::is_move_constructible_v<_Args>) && ...);
    };

    template <class>
    struct __persistable_completion_signatures;

    template <class... _Signatures>
    struct __persistable_completion_signatures<completion_signatures<_Signatures...>>
    {
      static constexpr bool value = (__persistable_completion_signature<_Signatures>::value && ...);
    };

    template <class>
    struct __normalized_completion_signatures;

    template <class... _Signatures>
    struct __normalized_completion_signatures<completion_signatures<_Signatures...>>
    {
      using __t = __concat_completion_signatures_t<completion_signatures<
        typename __storage_for_completion_signature<_Signatures>::__normalized_signature_t...>>;
    };

    template <class _Signatures>
    using __normalized_completion_signatures_t =
      __normalized_completion_signatures<_Signatures>::__t;

    template <class _Signatures>
    inline constexpr bool __has_unique_normalized_completion_signatures =
      __mapply<__msize, _Signatures>::value
      == __mapply<__msize, __normalized_completion_signatures_t<_Signatures>>::value;

    template <class _InputSignatures, class _OutputSignatures>
    consteval auto __get_completion_signatures()
    {
      if constexpr (!__has_unique_normalized_completion_signatures<_InputSignatures>)
      {
        return STDEXEC::__throw_compile_time_error<__ambiguous_normalized_completion_signatures>();
      }
      else if constexpr (!__persistable_completion_signatures<_InputSignatures>::value)
      {
        return STDEXEC::__throw_compile_time_error<__non_persistable_completion_signature>();
      }
      else
      {
        return _OutputSignatures{};
      }
    }

    ////////////////////////////////////////////////////////////////////////////////////////
    // The facade's view of complete(): the token of the completions that it can send. The
    // arguments of a stored completion are sent as __forward_arguments() forwards them, so
    // the token's signatures are those that __facade::__send would record for them.
    template <class _Arg>
    using __sent_arg_t = __if_c<std::is_lvalue_reference_v<_Arg>, _Arg, __decay_t<_Arg>>;

    template <class>
    struct __sent_signature;

    template <class _Tag, class... _Args>
    struct __sent_signature<_Tag(_Args...)>
    {
      using __t = _Tag(__sent_arg_t<_Args>...);
    };

    template <class>
    struct __completion_token;

    template <class... _Signatures>
    struct __completion_token<completion_signatures<_Signatures...>>
    {
      using __t = __facade::__effects<typename __sent_signature<_Signatures>::__t...>;
    };

    template <class _Signatures, class _Receiver>
    using __completion_token_t = typename __completion_token<_Signatures>::__t;

    // What complete(__rcvr) returns: in the walk, the token of what it can send; otherwise,
    // whether it sent anything.
    template <class _Signatures, class _Receiver>
    using __complete_result_t = __if_c<__facade::__walking_receiver<__decay_t<_Receiver>>,
                                       __completion_token_t<_Signatures, __decay_t<_Receiver>>,
                                       bool>;

    ////////////////////////////////////////////////////////////////////////////////////////
    // Visiting
    template <class _Storage>
    using __variant_for_storage_t = decltype(__declval<_Storage>().__get_variant());

    template <class>
    struct __variant_alternatives;

    template <class... _Alternatives>
    struct __variant_alternatives<__variant<_Alternatives...>>
    {
      template <class _Variant>
      using __with_cvref_t = __mlist<__copy_cvref_t<_Variant, _Alternatives>...>;
    };

    template <class _Variant>
    using __variant_alternatives_t =
      __variant_alternatives<std::remove_cvref_t<_Variant>>::template __with_cvref_t<_Variant>;

    template <class _Storage>
    using __alternatives_of_storage_t = __variant_alternatives_t<__variant_for_storage_t<_Storage>>;

    // Applies _Fn to the visitor and to each combination of alternatives of the variants
    // (an __mlist each), giving an __mlist of the results
    template <template <class...> class _Fn, class _Visitor, class _Done, class... _Pending>
    struct __for_each_combination;

    template <template <class...> class _Fn, class _Visitor, class... _Done>
    struct __for_each_combination<_Fn, _Visitor, __mlist<_Done...>>
    {
      using __t = __mlist<_Fn<_Visitor, _Done...>>;
    };

    template <template <class...> class _Fn,
              class _Visitor,
              class... _Done,
              class... _Current,
              class... _Pending>
    struct __for_each_combination<_Fn,
                                  _Visitor,
                                  __mlist<_Done...>,
                                  __mlist<_Current...>,
                                  _Pending...>
    {
      using __t = __mcall<__mconcat<>,
                          typename __for_each_combination<_Fn,
                                                          _Visitor,
                                                          __mlist<_Done..., _Current>,
                                                          _Pending...>::__t...>;
    };

    // The results of every call that visiting the storages can make: the call with no
    // arguments, made when some storage has no completion, and the calls with each
    // combination of their completions
    template <template <class...> class _Fn, class _Visitor, class... _Storages>
    using __for_each_visit_t =
      __mcall<__mconcat<>,
              __mlist<_Fn<_Visitor>>,
              typename __for_each_combination<_Fn,
                                              _Visitor,
                                              __mlist<>,
                                              __alternatives_of_storage_t<_Storages>...>::__t>;

    template <class _Visitor, class... _Args>
    using __visit_call_result_t = __invoke_result_t<_Visitor, _Args...>;

    template <class _Visitor, class... _Args>
    using __visit_invocable_t = __mbool<__invocable<_Visitor, _Args...>>;

    // Can the visitor be given every combination of the storages' completions, and nothing?
    template <class _Visitor, class... _Storages>
    concept __visitable =
      __mapply<__q<__mand>, __for_each_visit_t<__visit_invocable_t, _Visitor, _Storages...>>::value;

    template <class _Ty>
    inline constexpr bool __is_token_v = false;

    template <class... _Items>
    inline constexpr bool __is_token_v<__facade::__effects<_Items...>> = true;

    // The result of visiting: the result of every call the visitor can be given, if they
    // are the same. If they are facade tokens (as are those of a visitor that sends a
    // completion from a handler), their union.
    template <class... _Results>
    struct __visit_result
    {};

    template <class _Result, class... _Results>
      requires(__same_as<_Result, _Results> && ...)
    struct __visit_result<_Result, _Results...>
    {
      using __t = _Result;
    };

    template <class _Result, class... _Results>
      requires(!(__same_as<_Result, _Results> && ...))
           && __is_token_v<_Result> && (__is_token_v<_Results> && ...)
    struct __visit_result<_Result, _Results...>
    {
      using __t = __facade::__union_t<_Result, _Results...>;
    };

    template <class _Visitor, class... _Storages>
    using __visit_result_t =
      __mapply<__q<__visit_result>,
               __for_each_visit_t<__visit_call_result_t, _Visitor, _Storages...>>::__t;

    template <class _Result>
    struct __nothrow_visit_r_fn
    {
      template <class _Visitor, class... _Args>
      using __f = __mbool<std::is_nothrow_invocable_r_v<_Result, _Visitor, _Args...>>;
    };

    template <class _Result, class _Visitor, class... _Storages>
    inline constexpr bool __nothrow_visit_stored_completion_r_v =
      __mapply<__q<__mand>,
               __for_each_visit_t<__nothrow_visit_r_fn<_Result>::template __f,
                                  _Visitor,
                                  _Storages...>>::value;

    template <class _Result, class _Fn, class... _Args>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto __invoke_r(_Fn &&__fn, _Args &&...__args) -> _Result
    {
      if constexpr (std::is_void_v<_Result>)
      {
        STDEXEC::__invoke(static_cast<_Fn &&>(__fn), static_cast<_Args &&>(__args)...);
      }
      else
      {
        return STDEXEC::__invoke(static_cast<_Fn &&>(__fn), static_cast<_Args &&>(__args)...);
      }
    }

    template <class _Result, class _Visitor, class _Storage>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __visit_present_stored_completion(_Visitor &&__visitor, _Storage &&__storage)
      -> _Result
    {
      return STDEXEC::__visit(
        [&]<class _Completion>(_Completion &&__completion) -> _Result
        {
          return __completion_storage::__invoke_r<_Result>(static_cast<_Visitor &&>(__visitor),
                                                           static_cast<_Completion &&>(
                                                             __completion));
        },
        static_cast<_Storage &&>(__storage).__get_variant());
    }

    template <class _Result, class _Visitor, class _Storage, class... _Storages>
      requires(sizeof...(_Storages) != 0)
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __visit_present_stored_completion(_Visitor &&__visitor,
                                                     _Storage &&__storage,
                                                     _Storages &&...__storages) -> _Result
    {
      return STDEXEC::__visit(
        [&]<class _Completion>(_Completion &&__completion) -> _Result
        {
          return __completion_storage::__visit_present_stored_completion<_Result>(
            [&]<class... _Completions>(_Completions &&...__completions) -> _Result
            {
              return __completion_storage::__invoke_r<_Result>(
                static_cast<_Visitor &&>(__visitor),
                static_cast<_Completion &&>(__completion),
                static_cast<_Completions &&>(__completions)...);
            },
            static_cast<_Storages &&>(__storages)...);
        },
        static_cast<_Storage &&>(__storage).__get_variant());
    }

    template <bool _Nothrow>
    struct __complete_stored_completion
    {
      template <class _Complete, class _Receiver>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr void operator()(_Complete &&__complete, _Receiver &&) const noexcept
      {
        static_cast<_Complete &&>(__complete)();
      }
    };

    template <>
    struct __complete_stored_completion<false>
    {
      template <class _Complete, class _Receiver>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr void operator()(_Complete &&__complete, _Receiver &&__rcvr) const noexcept
      {
        STDEXEC_TRY
        {
          static_cast<_Complete &&>(__complete)();
        }
        STDEXEC_CATCH_ALL
        {
          STDEXEC::set_error(static_cast<std::remove_reference_t<_Receiver> &&>(__rcvr),
                             std::current_exception());
        }
      }
    };
  }  // namespace __completion_storage

  // Visits the stored completions of the storages: invokes the visitor with them, if
  // every storage has a completion, or with no arguments otherwise, and returns what it
  // returns, as a _Result.
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Result, class _Visitor, class _Storage, class... _Storages>
  STDEXEC_ATTRIBUTE(host, device)
  constexpr auto __visit_stored_completion(_Visitor &&__visitor,
                                           _Storage &&__storage,
                                           _Storages &&...__storages)
    noexcept(__completion_storage::__nothrow_visit_stored_completion_r_v<_Result,
                                                                         _Visitor,
                                                                         _Storage,
                                                                         _Storages...>) -> _Result
  {
    if (!(__storage.has_completion() && ... && __storages.has_completion()))
    {
      return __completion_storage::__invoke_r<_Result>(static_cast<_Visitor &&>(__visitor));
    }
    return __completion_storage::__visit_present_stored_completion<_Result>(
      static_cast<_Visitor &&>(__visitor),
      static_cast<_Storage &&>(__storage),
      static_cast<_Storages &&>(__storages)...);
  }

  // As above, returning what the visitor returns: the same type from every call, or, if
  // the visitor returns facade tokens, their union
  //
  // (The constraint comes before the result, so that naming a result type,
  // __visit_stored_completion<_Result>(...), does not compute this overload's.)
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Visitor, class _Storage, class... _Storages>
    requires __completion_storage::__visitable<_Visitor, _Storage, _Storages...>
  STDEXEC_ATTRIBUTE(host, device)
  constexpr auto __visit_stored_completion(_Visitor &&__visitor,
                                           _Storage &&__storage,
                                           _Storages &&...__storages)
    noexcept(__completion_storage::__nothrow_visit_stored_completion_r_v<
             __completion_storage::__visit_result_t<_Visitor, _Storage, _Storages...>,
             _Visitor,
             _Storage,
             _Storages...>)
      -> __completion_storage::__visit_result_t<_Visitor, _Storage, _Storages...>
  {
    return STDEXEC::__visit_stored_completion<
      __completion_storage::__visit_result_t<_Visitor, _Storage, _Storages...>>(
      static_cast<_Visitor &&>(__visitor),
      static_cast<_Storage &&>(__storage),
      static_cast<_Storages &&>(__storages)...);
  }

  STDEXEC_MODULE_EXPORT_AUTHORING
  enum class __storage_for_completion_signatures_error_policy
  {
    internalize,
    propagate
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class,
            __storage_for_completion_signatures_error_policy =
              __storage_for_completion_signatures_error_policy::internalize>
  class __storage_for_completion_signatures;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <>
  class __storage_for_completion_signatures<
    completion_signatures<>,
    __storage_for_completion_signatures_error_policy::internalize>
  {
   public:
    using completion_signatures          = STDEXEC::completion_signatures<>;
    static constexpr bool nothrow_arrive = true;

    static consteval auto get_completion_signatures() noexcept
    {
      return completion_signatures{};
    }

    STDEXEC_ATTRIBUTE(host, device)
    static constexpr auto __get_variant() noexcept -> __variant<>
    {
      return __variant<>(__no_init);
    }

    STDEXEC_ATTRIBUTE(host, device)
    static constexpr auto has_completion() noexcept -> bool
    {
      return false;
    }

    template <class _Receiver>
      requires receiver<__decay_t<_Receiver>>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto complete(_Receiver &&) && noexcept
      -> __completion_storage::__complete_result_t<completion_signatures, _Receiver>
    {
      using __result_t =
        __completion_storage::__complete_result_t<completion_signatures, _Receiver>;
      if constexpr (__same_as<__result_t, bool>)
      {
        return false;
      }
      else
      {
        return __result_t();
      }
    }
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <>
  class __storage_for_completion_signatures<
    completion_signatures<>,
    __storage_for_completion_signatures_error_policy::propagate>
    : public __storage_for_completion_signatures<
        completion_signatures<>,
        __storage_for_completion_signatures_error_policy::internalize>
  {};

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _Signatures>
  class __storage_for_completion_signatures<
    completion_signatures<_Signatures...>,
    __storage_for_completion_signatures_error_policy::internalize>
  {
    using __input_completion_signatures_t =
      __concat_completion_signatures_t<STDEXEC::completion_signatures<_Signatures...>>;
    static constexpr auto __nothrow = (__completion_storage::__nothrow_storable<_Signatures>::value
                                       && ...);
    using __maybe_throwing_signature_t =
      __if_c<__nothrow,
             STDEXEC::completion_signatures<>,
             STDEXEC::completion_signatures<set_error_t(std::exception_ptr)>>;
   public:
    using completion_signatures = __concat_completion_signatures_t<__input_completion_signatures_t,
                                                                   __maybe_throwing_signature_t>;
    static constexpr bool nothrow_arrive = true;

    static consteval auto get_completion_signatures()
    {
      return __completion_storage::__get_completion_signatures<__input_completion_signatures_t,
                                                               completion_signatures>();
    }

   private:
    template <class _Tag, class... _Args>
    using __storage_for_arrival_t =
      __completion_storage::__storage_for_arrival_t<__input_completion_signatures_t, _Tag, _Args...>;
    using __storage_t = __completion_storage::__variant_for_signatures<completion_signatures>::__t;
    __storage_t __storage_;
   public:
    STDEXEC_ATTRIBUTE(host, device)
    constexpr __storage_for_completion_signatures() noexcept
      : __storage_(__no_init)
    {}

    template <class _Tag, class... _Args>
      requires std::is_constructible_v<__storage_for_arrival_t<_Tag, _Args...>, _Tag, _Args...>
            && __completion_storage::__arrival_storable<__storage_for_arrival_t<_Tag, _Args...>,
                                                        _Args...>::value
    STDEXEC_ATTRIBUTE(host, device)
    constexpr void arrive(_Tag __tag, _Args &&...__args) noexcept
    {
      STDEXEC_ASSERT(__storage_.__is_valueless());
      constexpr auto __nothrow =
        std::is_nothrow_constructible_v<__storage_for_arrival_t<_Tag, _Args...>, _Tag, _Args...>;
      auto const __impl = [&]() noexcept(__nothrow)
      {
        __storage_.template emplace<__storage_for_arrival_t<_Tag, _Args...>>(
          static_cast<_Tag &&>(__tag),
          static_cast<_Args &&>(__args)...);
      };
      if constexpr (__nothrow)
      {
        __impl();
      }
      else
      {
        STDEXEC_TRY
        {
          __impl();
        }
        STDEXEC_CATCH_ALL
        {
          __storage_
            .template emplace<__storage_for_completion_signature<set_error_t(std::exception_ptr)>>(
              set_error,
              std::current_exception());
        }
      }
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto has_completion() const noexcept -> bool
    {
      return !__storage_.__is_valueless();
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() & noexcept -> __storage_t &
    {
      return __storage_;
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() const & noexcept -> __storage_t const &
    {
      return __storage_;
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() && noexcept -> __storage_t &&
    {
      return static_cast<__storage_t &&>(__storage_);
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() const && noexcept -> __storage_t const &&
    {
      return static_cast<__storage_t const &&>(__storage_);
    }

    // Sends the stored completion, if there is one, to the receiver (an rvalue or an lvalue),
    // and returns whether it did. In the walk, returns the token of the completions it can
    // send.
    template <class _Receiver>
      requires receiver_of<__decay_t<_Receiver>, completion_signatures>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto complete(_Receiver &&__rcvr) && noexcept
      -> __completion_storage::__complete_result_t<completion_signatures, _Receiver>
    {
      using __result_t =
        __completion_storage::__complete_result_t<completion_signatures, _Receiver>;
      // The receiver is completed, so it is passed on as an rvalue, even if it was given as
      // an lvalue (as a facade algorithm's receiver is, from its state).
      using __rcvr_t = std::remove_reference_t<_Receiver>;
      if constexpr (!__same_as<__result_t, bool>)
      {
        return __result_t();
      }
      else
      {
        if (!has_completion())
        {
          return false;
        }
        STDEXEC::__visit(
          [&](auto &&__active_alternative) noexcept
          {
            using __completion_t = std::remove_cvref_t<decltype(__active_alternative)>;
            constexpr auto __nothrow =
              std::is_nothrow_constructible_v<__completion_t, __completion_t &&>;
            auto const __complete = [&]() noexcept(__nothrow)
            {
              // Odds are this is inside an operation state, which means that sending the
              // completion may end our lifetime, so we mustn't send references into
              // ourselves: move all the non-references onto the stack.
              auto __completion = __completion_t(std::move(__active_alternative));
              STDEXEC::__apply(
                [&](auto &&...__args) noexcept
                {
                  typename __completion_t::tag_type{}(static_cast<__rcvr_t &&>(__rcvr),
                                                      static_cast<decltype(__args) &&>(__args)...);
                },
                std::move(__completion).__forward_arguments());
            };
            __completion_storage::__complete_stored_completion<__nothrow>{}(
              __complete,
              static_cast<__rcvr_t &&>(__rcvr));
          },
          static_cast<__storage_t &&>(__storage_));
        return true;
      }
    }
  };

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _Signatures>
  class __storage_for_completion_signatures<
    completion_signatures<_Signatures...>,
    __storage_for_completion_signatures_error_policy::propagate>
  {
    using __input_completion_signatures_t =
      __concat_completion_signatures_t<STDEXEC::completion_signatures<_Signatures...>>;
   public:
    using completion_signatures = __input_completion_signatures_t;
    static constexpr bool nothrow_arrive =
      (__completion_storage::__nothrow_storable<_Signatures>::value && ...);

    static consteval auto get_completion_signatures()
    {
      return __completion_storage::__get_completion_signatures<__input_completion_signatures_t,
                                                               completion_signatures>();
    }

   private:
    template <class _Tag, class... _Args>
    using __storage_for_arrival_t =
      __completion_storage::__storage_for_arrival_t<__input_completion_signatures_t, _Tag, _Args...>;
    using __storage_t = __completion_storage::__variant_for_signatures<completion_signatures>::__t;
    __storage_t __storage_;

   public:
    STDEXEC_ATTRIBUTE(host, device)
    constexpr __storage_for_completion_signatures() noexcept
      : __storage_(__no_init)
    {}

    template <class _Tag, class... _Args>
      requires std::is_constructible_v<__storage_for_arrival_t<_Tag, _Args...>, _Tag, _Args...>
            && __completion_storage::__arrival_storable<__storage_for_arrival_t<_Tag, _Args...>,
                                                        _Args...>::value
    STDEXEC_ATTRIBUTE(host, device)
    constexpr void arrive(_Tag __tag, _Args &&...__args) noexcept(
      std::is_nothrow_constructible_v<__storage_for_arrival_t<_Tag, _Args...>, _Tag, _Args...>)
    {
      STDEXEC_ASSERT(__storage_.__is_valueless());
      __storage_.template emplace<__storage_for_arrival_t<_Tag, _Args...>>(
        static_cast<_Tag &&>(__tag),
        static_cast<_Args &&>(__args)...);
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto has_completion() const noexcept -> bool
    {
      return !__storage_.__is_valueless();
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() & noexcept -> __storage_t &
    {
      return __storage_;
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() const & noexcept -> __storage_t const &
    {
      return __storage_;
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() && noexcept -> __storage_t &&
    {
      return static_cast<__storage_t &&>(__storage_);
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto __get_variant() const && noexcept -> __storage_t const &&
    {
      return static_cast<__storage_t const &&>(__storage_);
    }

    // Sends the stored completion, if there is one, to the receiver (an rvalue or an lvalue),
    // and returns whether it did. In the walk, returns the token of the completions it can
    // send.
    template <class _Receiver>
      requires receiver_of<__decay_t<_Receiver>, completion_signatures>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto complete(_Receiver &&__rcvr) && noexcept(nothrow_arrive)
      -> __completion_storage::__complete_result_t<completion_signatures, _Receiver>
    {
      using __result_t =
        __completion_storage::__complete_result_t<completion_signatures, _Receiver>;
      // The receiver is completed, so it is passed on as an rvalue, even if it was given as
      // an lvalue (as a facade algorithm's receiver is, from its state).
      using __rcvr_t = std::remove_reference_t<_Receiver>;
      if constexpr (!__same_as<__result_t, bool>)
      {
        return __result_t();
      }
      else
      {
        if (!has_completion())
        {
          return false;
        }
        STDEXEC::__visit(
          [&](auto &&__active_alternative) noexcept(nothrow_arrive)
          {
            using __completion_t = std::remove_cvref_t<decltype(__active_alternative)>;
            auto __completion    = __completion_t(std::move(__active_alternative));
            STDEXEC::__apply(
              [&](auto &&...__args) noexcept
              {
                typename __completion_t::tag_type{}(static_cast<__rcvr_t &&>(__rcvr),
                                                    static_cast<decltype(__args) &&>(__args)...);
              },
              std::move(__completion).__forward_arguments());
          },
          static_cast<__storage_t &&>(__storage_));
        return true;
      }
    }
  };
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
