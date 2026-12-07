/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2026 Robert Leahy. All rights reserved.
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

#include "../stdexec/execution.hpp"

#include "../stdexec/__detail/__concat_completion_signatures.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/__detail/__tuple.hpp"
#include "../stdexec/__detail/__variant.hpp"

#include "completion_signatures.hpp"
#include "matching_completion_signature.hpp"

#include <exception>
#include <tuple>
#include <type_traits>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_GNU("-Wmissing-braces")

namespace experimental::execution
{
  template <class>
  class storage_for_completion_signature;

  enum class storage_for_completion_signatures_error_policy
  {
    internalize,
    propagate
  };

  template <class Signatures,
            storage_for_completion_signatures_error_policy Policy =
              storage_for_completion_signatures_error_policy::internalize>
  class storage_for_completion_signatures;

  struct AMBIGUOUS_NORMALIZED_COMPLETION_SIGNATURES;
  struct NON_PERSISTABLE_COMPLETION_SIGNATURE;
  struct WHILE_COMPUTING_STORAGE_FOR_COMPLETION_SIGNATURES;

  namespace detail::storage_for_completion_signatures
  {
    struct access
    {
      template <class Completion>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto arguments(Completion&& completion) noexcept -> decltype(auto)
      {
        return (static_cast<Completion&&>(completion).args_);
      }

      template <class Storage>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      static constexpr auto variant(Storage&& storage) noexcept -> auto&&
      {
        // Not decltype(auto) with a parenthesized operand: storage_ is named by a
        // using-declaration, and for such a member of an rvalue MSVC deduces an lvalue
        // reference, to which the xvalue then cannot bind.
        return static_cast<Storage&&>(storage).storage_;
      }
    };

    struct forward_as_tuple
    {
      template <class... Ts>
      STDEXEC_ATTRIBUTE(host, device)
      constexpr auto operator()(Ts&&... ts) const noexcept -> std::tuple<Ts&&...>
      {
        return {static_cast<Ts&&>(ts)...};
      }
    };
  }  // namespace detail::storage_for_completion_signatures

  template <class Tag, class... Args>
  class storage_for_completion_signature<Tag(Args...)>
  {
    friend detail::storage_for_completion_signatures::access;

    using forward_as_tuple = detail::storage_for_completion_signatures::forward_as_tuple;

    STDEXEC::__tuple<Args...> args_;

   public:
    using tag_type       = Tag;
    using signature_type = Tag(Args...);

    template <class... OtherArgs>
      requires(sizeof...(OtherArgs) == sizeof...(Args))
           && (STDEXEC::__std::constructible_from<Args, OtherArgs> && ...)
    STDEXEC_ATTRIBUTE(host, device)
    constexpr explicit storage_for_completion_signature(Tag, OtherArgs&&... args)
      noexcept((STDEXEC::__nothrow_constructible_from<Args, OtherArgs> && ...))
      : args_{static_cast<Args>(static_cast<OtherArgs&&>(args))...}
    {}

    STDEXEC_ATTRIBUTE(host, device)
    static constexpr auto tag() noexcept -> Tag
    {
      return {};
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto forward_arguments() & noexcept
    {
      return STDEXEC::__apply(forward_as_tuple{}, args_);
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto forward_arguments() const & noexcept
    {
      return STDEXEC::__apply(forward_as_tuple{}, args_);
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto forward_arguments() && noexcept
    {
      return STDEXEC::__apply(forward_as_tuple{}, std::move(args_));
    }

    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto forward_arguments() const && noexcept
    {
      return STDEXEC::__apply(forward_as_tuple{}, std::move(args_));
    }
  };

  namespace detail::storage_for_completion_signatures
  {
    using error_policy = storage_for_completion_signatures_error_policy;

    template <class Signatures, class Tag, class... Args>
    using arrival_t =
      storage_for_completion_signature<matching_completion_signature_t<Signatures, Tag, Args...>>;

    template <class>
    struct variant_for;

    template <class... Signatures>
    struct variant_for<STDEXEC::completion_signatures<Signatures...>>
    {
      using type = STDEXEC::__uniqued_variant<storage_for_completion_signature<Signatures>...>;
    };

    template <class Signatures>
    using variant_for_t = variant_for<Signatures>::type;

    template <class>
    inline constexpr bool nothrow_storable = false;

    template <class Tag, class... Args>
    inline constexpr bool nothrow_storable<Tag(Args...)> =
      STDEXEC::__nothrow_move_constructible<Args...>;

    template <class>
    inline constexpr bool persistable = false;

    template <class Tag, class... Args>
    inline constexpr bool persistable<Tag(Args...)> = (STDEXEC::__std::move_constructible<Args>
                                                       && ...);

    template <class... Signatures>
    inline constexpr bool persistable<STDEXEC::completion_signatures<Signatures...>> =
      (persistable<Signatures> && ...);

    template <class Signatures>
    inline constexpr bool unique_normalization =
      STDEXEC::__mapply<STDEXEC::__msize, Signatures>::value
      == STDEXEC::__mapply<
        STDEXEC::__msize,
        STDEXEC::__concat_completion_signatures_t<
          detail::matching_completion_signature::normalize_t<Signatures>>>::value;

    template <class InputSignatures, class OutputSignatures>
    consteval auto get_completion_signatures()
    {
      if constexpr (!unique_normalization<InputSignatures>)
      {
        return exec::throw_compile_time_error<
          STDEXEC::_WHAT_(AMBIGUOUS_NORMALIZED_COMPLETION_SIGNATURES),
          STDEXEC::_WHERE_(WHILE_COMPUTING_STORAGE_FOR_COMPLETION_SIGNATURES),
          STDEXEC::_WITH_COMPLETION_SIGNATURES_(InputSignatures)>();
      }
      else if constexpr (!persistable<InputSignatures>)
      {
        return exec::throw_compile_time_error<
          STDEXEC::_WHAT_(NON_PERSISTABLE_COMPLETION_SIGNATURE),
          STDEXEC::_WHERE_(WHILE_COMPUTING_STORAGE_FOR_COMPLETION_SIGNATURES),
          STDEXEC::_WITH_COMPLETION_SIGNATURES_(InputSignatures)>();
      }
      else
      {
        return OutputSignatures{};
      }
    }

    template <class Signatures, class Receiver>
    using complete_result_t =
      STDEXEC::__if_c<STDEXEC::__facade::__walking_receiver<STDEXEC::__decay_t<Receiver>>,
                      STDEXEC::__mapply_q<STDEXEC::__facade::__effects, Signatures>,
                      bool>;

    template <class Storage>
    using variant_of_t = decltype(access::variant(STDEXEC::__declval<Storage>()));

    template <class>
    struct alternatives_of;

    template <class... Alternatives>
    struct alternatives_of<STDEXEC::__variant<Alternatives...>>
    {
      template <class Variant>
      using type = STDEXEC::__mlist<STDEXEC::__copy_cvref_t<Variant, Alternatives>...>;
    };

    template <class... Storages>
    concept never_stores =
      (STDEXEC::__same_as<STDEXEC::__decay_t<variant_of_t<Storages>>, STDEXEC::__variant<>> || ...);

    template <class Storage>
    using alternatives_of_t = alternatives_of<
      STDEXEC::__decay_t<variant_of_t<Storage>>>::template type<variant_of_t<Storage>>;

    template <template <class...> class Fun, class Visitor, class Done, class... Pending>
    struct for_each_combination;

    template <template <class...> class Fun, class Visitor, class... Done>
    struct for_each_combination<Fun, Visitor, STDEXEC::__mlist<Done...>>
    {
      using type = STDEXEC::__mlist<Fun<Visitor, Done...>>;
    };

    template <template <class...> class Fun,
              class Visitor,
              class... Done,
              class... Current,
              class... Pending>
    struct for_each_combination<Fun,
                                Visitor,
                                STDEXEC::__mlist<Done...>,
                                STDEXEC::__mlist<Current...>,
                                Pending...>
    {
      using type =
        STDEXEC::__mcall<STDEXEC::__mconcat<>,
                         typename for_each_combination<Fun,
                                                       Visitor,
                                                       STDEXEC::__mlist<Done..., Current>,
                                                       Pending...>::type...>;
    };

    template <template <class...> class Fun, class Visitor, class... Storages>
    using for_each_visit_t =
      STDEXEC::__mcall<STDEXEC::__mconcat<>,
                       STDEXEC::__mlist<Fun<Visitor>>,
                       typename for_each_combination<Fun,
                                                     Visitor,
                                                     STDEXEC::__mlist<>,
                                                     alternatives_of_t<Storages>...>::type>;

    template <class Visitor, class... Args>
    using callable_t = STDEXEC::__mbool<STDEXEC::__callable<Visitor, Args...>>;

    template <class Visitor, class... Storages>
    concept visitable =
      STDEXEC::__mapply<STDEXEC::__q<STDEXEC::__mand>,
                        for_each_visit_t<callable_t, Visitor, Storages...>>::value;

    template <class Items>
    inline constexpr bool is_effects =
      STDEXEC::__is_instance_of<Items, STDEXEC::__facade::__effects>;

    template <class... Results>
    struct visit_result
    {};

    template <class Result, class... Results>
      requires(STDEXEC::__same_as<Result, Results> && ...)
    struct visit_result<Result, Results...>
    {
      using type = Result;
    };

    template <class Result, class... Results>
      requires(!(STDEXEC::__same_as<Result, Results> && ...))
           && is_effects<Result> && (is_effects<Results> && ...)
    struct visit_result<Result, Results...>
    {
      using type = STDEXEC::__facade::__union_t<Result, Results...>;
    };

    template <class Visitor, class... Storages>
    using visit_result_t =
      STDEXEC::__mapply<STDEXEC::__q<visit_result>,
                        for_each_visit_t<STDEXEC::__call_result_t, Visitor, Storages...>>::type;

    template <class Result, class Visitor, class... Args>
    concept nothrow_callable_r =
      STDEXEC::__nothrow_callable<Visitor, Args...>
      && (STDEXEC::__same_as<Result, void>
          || std::is_nothrow_convertible_v<STDEXEC::__call_result_t<Visitor, Args...>, Result>);

    template <class Result>
    struct nothrow_callable_r_t
    {
      template <class Visitor, class... Args>
      using type = STDEXEC::__mbool<nothrow_callable_r<Result, Visitor, Args...>>;
    };

    template <class Result, class Visitor, class... Storages>
    inline constexpr bool nothrow_visitable_r = STDEXEC::__mapply<
      STDEXEC::__q<STDEXEC::__mand>,
      for_each_visit_t<nothrow_callable_r_t<Result>::template type, Visitor, Storages...>>::value;

    template <class Result, class Visitor, class... Args>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto call_r(Visitor&& visitor, Args&&... args) -> Result
    {
      if constexpr (STDEXEC::__same_as<Result, void>)
      {
        static_cast<Visitor&&>(visitor)(static_cast<Args&&>(args)...);
      }
      else
      {
        return static_cast<Visitor&&>(visitor)(static_cast<Args&&>(args)...);
      }
    }

    template <class Result, class Visitor, class Storage, class... Storages>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto visit_present(Visitor&& visitor, Storage&& storage, Storages&&... storages)
      -> Result
    {
      return STDEXEC::__visit(
        [&]<class Completion>(Completion&& completion) -> Result
        {
          if constexpr (sizeof...(Storages) == 0)
          {
            return detail::storage_for_completion_signatures::call_r<Result>(
              static_cast<Visitor&&>(visitor),
              static_cast<Completion&&>(completion));
          }
          else
          {
            return detail::storage_for_completion_signatures::visit_present<Result>(
              [&]<class... Completions>(Completions&&... completions) -> Result
              {
                return detail::storage_for_completion_signatures::call_r<Result>(
                  static_cast<Visitor&&>(visitor),
                  static_cast<Completion&&>(completion),
                  static_cast<Completions&&>(completions)...);
              },
              static_cast<Storages&&>(storages)...);
          }
        },
        access::variant(static_cast<Storage&&>(storage)));
    }

    template <class Send, class Receiver>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr void send_or_set_error(Send& send, Receiver&& rcvr) noexcept
    {
      STDEXEC_TRY
      {
        send();
      }
      STDEXEC_CATCH_ALL
      {
        STDEXEC::set_error(static_cast<Receiver&&>(rcvr), std::current_exception());
      }
    }

    template <class Signatures, error_policy Policy>
    struct signatures_for;

    template <class... Signatures, error_policy Policy>
    struct signatures_for<STDEXEC::completion_signatures<Signatures...>, Policy>
    {
      static constexpr bool internalize = Policy == error_policy::internalize;
      static constexpr bool nothrow     = (nothrow_storable<Signatures> && ...);

      using input =
        STDEXEC::__concat_completion_signatures_t<STDEXEC::completion_signatures<Signatures...>>;
      using output = STDEXEC::__concat_completion_signatures_t<
        input,
        STDEXEC::__eptr_completion_unless_t<STDEXEC::__mbool<nothrow || !internalize>>>;
    };

    template <class Variant>
    struct holder
    {
      STDEXEC_ATTRIBUTE(host, device)
      constexpr holder() noexcept
        : storage_(STDEXEC::__no_init)
      {}

      Variant storage_;
    };

    template <>
    struct holder<STDEXEC::__variant<>>
    {
      static constexpr STDEXEC::__variant<> storage_{STDEXEC::__no_init};
    };
  }  // namespace detail::storage_for_completion_signatures

  template <class Result, class Visitor, class Storage, class... Storages>
  STDEXEC_ATTRIBUTE(host, device)
  constexpr auto visit_stored_completion(Visitor&& visitor,
                                         Storage&& storage,
                                         Storages&&... storages)
    noexcept(detail::storage_for_completion_signatures::nothrow_visitable_r<Result,
                                                                            Visitor,
                                                                            Storage,
                                                                            Storages...>) -> Result
  {
    if constexpr (!detail::storage_for_completion_signatures::never_stores<Storage, Storages...>)
    {
      if ((storage.has_completion() && ... && storages.has_completion()))
      {
        return detail::storage_for_completion_signatures::visit_present<Result>(
          static_cast<Visitor&&>(visitor),
          static_cast<Storage&&>(storage),
          static_cast<Storages&&>(storages)...);
      }
    }
    return detail::storage_for_completion_signatures::call_r<Result>(
      static_cast<Visitor&&>(visitor));
  }

  template <class Signatures, storage_for_completion_signatures_error_policy Policy>
  class storage_for_completion_signatures
    : private detail::storage_for_completion_signatures::holder<
        detail::storage_for_completion_signatures::variant_for_t<
          typename detail::storage_for_completion_signatures::signatures_for<Signatures,
                                                                             Policy>::output>>
  {
    friend detail::storage_for_completion_signatures::access;

    using signatures_for =
      detail::storage_for_completion_signatures::signatures_for<Signatures, Policy>;
    using input_signatures            = signatures_for::input;
    static constexpr bool internalize = signatures_for::internalize;

   public:
    using completion_signatures = signatures_for::output;

    static constexpr bool nothrow_arrive = internalize || signatures_for::nothrow;

    static consteval auto get_completion_signatures()
    {
      return detail::storage_for_completion_signatures::get_completion_signatures<
        input_signatures,
        completion_signatures>();
    }

   private:
    template <class Tag, class... Args>
    using arrival_t =
      detail::storage_for_completion_signatures::arrival_t<input_signatures, Tag, Args...>;

    template <class Tag, class... Args>
    static constexpr bool nothrow_arrival =
      STDEXEC::__nothrow_constructible_from<arrival_t<Tag, Args...>, Tag, Args...>;

    using detail::storage_for_completion_signatures::holder<
      detail::storage_for_completion_signatures::variant_for_t<completion_signatures>>::storage_;

   public:
    template <class Tag, class... Args>
      requires STDEXEC::__std::constructible_from<arrival_t<Tag, Args...>, Tag, Args...>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr void arrive(Tag tag, Args&&... args)
      noexcept(internalize || nothrow_arrival<Tag, Args...>)
    {
      STDEXEC_ASSERT(storage_.__is_valueless());
      if constexpr (!internalize || nothrow_arrival<Tag, Args...>)
      {
        storage_.template emplace<arrival_t<Tag, Args...>>(tag, static_cast<Args&&>(args)...);
      }
      else
      {
        STDEXEC_TRY
        {
          storage_.template emplace<arrival_t<Tag, Args...>>(tag, static_cast<Args&&>(args)...);
        }
        STDEXEC_CATCH_ALL
        {
          storage_.template emplace<storage_for_completion_signature<STDEXEC::set_error_t(
            std::exception_ptr)>>(STDEXEC::set_error, std::current_exception());
        }
      }
    }

    STDEXEC_ATTRIBUTE(host, device, nodiscard)
    constexpr auto has_completion() const noexcept -> bool
    {
      return !storage_.__is_valueless();
    }

    template <class Receiver>
      requires STDEXEC::receiver_of<STDEXEC::__decay_t<Receiver>, completion_signatures>
    STDEXEC_ATTRIBUTE(host, device, nodiscard)
    constexpr auto complete(Receiver&& rcvr) && noexcept(nothrow_arrive)
      -> detail::storage_for_completion_signatures::complete_result_t<completion_signatures,
                                                                      Receiver>
    {
      using result_type =
        detail::storage_for_completion_signatures::complete_result_t<completion_signatures,
                                                                     Receiver>;
      if constexpr (!STDEXEC::__same_as<result_type, bool>)
      {
        return result_type();
      }
      else
      {
        if (!has_completion())
        {
          return false;
        }
        STDEXEC::__visit(
          [&]<class Alternative>(Alternative&& alternative) noexcept(nothrow_arrive)
          {
            using completion_type          = STDEXEC::__decay_t<Alternative>;
            constexpr bool nothrow_move    = STDEXEC::__nothrow_move_constructible<completion_type>;
            auto const     send_completion = [&]() noexcept(nothrow_move)
            {
              auto completion = completion_type(static_cast<Alternative&&>(alternative));
              STDEXEC::__apply(
                [&]<class... Args>(Args&&... args) noexcept
                {
                  typename completion_type::tag_type{}(std::move(rcvr),
                                                       static_cast<Args&&>(args)...);
                },
                detail::storage_for_completion_signatures::access::arguments(
                  std::move(completion)));
            };
            if constexpr (!internalize || nothrow_move)
            {
              send_completion();
            }
            else
            {
              detail::storage_for_completion_signatures::send_or_set_error(send_completion,
                                                                           std::move(rcvr));
            }
          },
          std::move(storage_));
        return true;
      }
    }
  };

  template <int = 0, class Visitor, class Storage, class... Storages>
    requires detail::storage_for_completion_signatures::visitable<Visitor, Storage, Storages...>
  STDEXEC_ATTRIBUTE(always_inline, host, device)
  constexpr auto visit_stored_completion(Visitor&& visitor,
                                         Storage&& storage,
                                         Storages&&... storages)
    STDEXEC_AUTO_RETURN(
      experimental::execution::visit_stored_completion<
        detail::storage_for_completion_signatures::visit_result_t<Visitor, Storage, Storages...>>(
        static_cast<Visitor&&>(visitor),
        static_cast<Storage&&>(storage),
        static_cast<Storages&&>(storages)...))
}  // namespace experimental::execution

namespace exec = experimental::execution;

STDEXEC_PRAGMA_POP()

#include "../stdexec/__detail/__epilogue.hpp"
