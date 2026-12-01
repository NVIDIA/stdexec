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

#include "../stdexec/__detail/__meta.hpp"
#include "../stdexec/execution.hpp"
#include "completion_behavior.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct AN_ERROR_COMPLETION_MUST_HAVE_EXACTLY_ONE_ERROR_ARGUMENT;
  struct A_STOPPED_COMPLETION_MUST_HAVE_NO_ARGUMENTS;

  struct just_from_t;
  struct just_error_from_t;
  struct just_stopped_from_t;

  namespace detail
  {
    auto _just_from(just_from_t *) -> STDEXEC::set_value_t;
    auto _just_from(just_error_from_t *) -> STDEXEC::set_error_t;
    auto _just_from(just_stopped_from_t *) -> STDEXEC::set_stopped_t;
  }  // namespace detail

  template <class JustTag>
  struct _just_from
  {  // NOLINT(bugprone-crtp-constructor-accessibility)
   private:
    friend JustTag;
    using _set_tag_t = decltype(detail::_just_from(static_cast<JustTag *>(nullptr)));

    using _diag_t = STDEXEC::__if_c<STDEXEC_IS_SAME(_set_tag_t, STDEXEC::set_error_t),
                                    AN_ERROR_COMPLETION_MUST_HAVE_EXACTLY_ONE_ERROR_ARGUMENT,
                                    A_STOPPED_COMPLETION_MUST_HAVE_NO_ARGUMENTS>;

    template <class... Ts>
    using _error_t = STDEXEC::_ERROR_<STDEXEC::_WHAT_(_diag_t),
                                      STDEXEC::_WHERE_(STDEXEC::_IN_ALGORITHM_, JustTag),
                                      STDEXEC::_WITH_COMPLETION_SIGNATURE_<_set_tag_t(Ts...)>>;

    struct _probe_fn
    {
      template <class... Ts>
      auto operator()(Ts &&...ts) const noexcept -> _error_t<Ts...>;

      template <class... Ts>
        requires STDEXEC::__completion_signature<_set_tag_t(Ts...)>
      auto operator()(Ts &&...) const noexcept -> STDEXEC::completion_signatures<_set_tag_t(Ts...)>
      {
        return {};
      }
    };

    template <class Rcvr>
    struct _complete_fn
    {
      Rcvr &_rcvr;

      template <class... Ts>
      STDEXEC_ATTRIBUTE(always_inline, host, device)
      void operator()(Ts &&...ts) const noexcept
      {
        (void) STDEXEC::__facade::__send(_rcvr, _set_tag_t(), static_cast<Ts &&>(ts)...);
      }
    };

    struct _nothrow_completions
    {
      template <class Fn>
      using __f = STDEXEC::__call_result_t<Fn, _probe_fn>;
    };

    struct _throw_completions
    {
      template <class Fn>
      using __f = STDEXEC::__concat_completion_signatures_t<STDEXEC::__call_result_t<Fn, _probe_fn>,
                                                            STDEXEC::__eptr_completion_t>;
    };

    template <class Fn>
    using _completions = STDEXEC::__minvoke_if_c<STDEXEC::__nothrow_callable<Fn, _probe_fn>,
                                                 _nothrow_completions,
                                                 _throw_completions,
                                                 Fn>;

    template <class... Tags>
    struct _attrs
    {
      template <STDEXEC::__one_of<Tags...> Tag>
      [[nodiscard]]
      constexpr auto query(get_completion_behavior_t<Tag>) const noexcept
      {
        return completion_behavior::inline_completion;
      }
    };

    // just_from(fn): calls fn with a sink when the operation starts. The sink completes the
    // receiver. The completions are the ones that fn says it has.
    struct _algo : STDEXEC::__facade::__defaults
    {
      template <class Sndr, class... Env>
      static consteval auto __get_completion_signatures()
      {
        return _completions<STDEXEC::__decay_t<STDEXEC::__facade::__data_of_t<Sndr>>>();
      }

      template <class Sndr>
      static constexpr auto __get_attrs(Sndr const &) noexcept
      {
        // Extract the tags from the completion signatures and use them to
        // construct the attributes.
        return STDEXEC::__mapply<
          STDEXEC::__mtransform<STDEXEC::__q1<STDEXEC::__signature_tag_t>,
                                STDEXEC::__munique<STDEXEC::__qq<_just_from::_attrs>>>,
          _completions<STDEXEC::__decay_t<STDEXEC::__facade::__data_of_t<Sndr>>>>();
      }

      template <class State, class Children>
      STDEXEC_ATTRIBUTE(host, device)
      static constexpr auto __start(State &__state, Children &) noexcept
      {
        using fn_t   = STDEXEC::__decay_t<decltype(__state.__data_)>;
        using sink_t = _complete_fn<decltype(__state.__rcvr_)>;
        if constexpr (STDEXEC::__nothrow_callable<fn_t, sink_t>)
        {
          static_cast<State &&>(__state).__data_(sink_t{__state.__rcvr_});
        }
        else
        {
          STDEXEC_TRY
          {
            static_cast<State &&>(__state).__data_(sink_t{__state.__rcvr_});
          }
          STDEXEC_CATCH_ALL
          {
            (void) STDEXEC::__facade::__send(__state.__rcvr_,
                                             STDEXEC::set_error,
                                             std::current_exception());
          }
        }
        return STDEXEC::__facade::__effects<>();
      }
    };

    template <class Fn>
    struct _sndr_base : STDEXEC::__facade::__sender<JustTag, Fn>
    {
      template <class Rcvr>
      STDEXEC_ATTRIBUTE(host, device)
      auto submit(Rcvr rcvr) && noexcept(STDEXEC::__nothrow_decay_copyable<Rcvr, Fn>) -> void
      {
        auto op = STDEXEC::connect(static_cast<_sndr_base &&>(*this), static_cast<Rcvr &&>(rcvr));
        STDEXEC::start(op);
      }

      template <class Rcvr>
      STDEXEC_ATTRIBUTE(host, device)
      auto submit(Rcvr rcvr) const & noexcept(STDEXEC::__nothrow_decay_copyable<Rcvr, Fn const &>)
        -> void
      {
        auto op = STDEXEC::connect(*this, static_cast<Rcvr &&>(rcvr));
        STDEXEC::start(op);
      }
    };

    template <class Fn, class Tag = JustTag>
    using _sndr = Tag::template _sndr<Fn>;

   public:
    using _algo_t = _algo;

    template <class Fn>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    auto operator()(Fn fn) const noexcept(STDEXEC::__nothrow_move_constructible<Fn>)
    {
      if constexpr (STDEXEC::__callable<Fn, _probe_fn>)
      {
        using _completions_t = STDEXEC::__call_result_t<Fn, _probe_fn>;
        static_assert(STDEXEC::__is_instance_of<_completions_t, STDEXEC::completion_signatures>,
                      "The function passed to just_from, just_error_from, and just_stopped_from "
                      "must return an instance of a specialization of " STDEXEC_PP_STRINGIZE(
                        STDEXEC) "::completion_signatures<>.");
        return _sndr<Fn>{
          {JustTag(), static_cast<Fn &&>(fn)}
        };
      }
      else
      {
        static_assert(STDEXEC::__callable<Fn, _probe_fn>,
                      "The function passed to just_from, just_error_from, and just_stopped_from "
                      "must be "
                      "callable with a sink function.");
      }
    }
  };

  //! @brief `just_from(fn)` creates a sender that completes inline by passing a
  //! "sink" function to `fn`. Calling the sink function with arguments sends
  //! the arguments as values to the receiver.
  //!
  //! @post The sink function passed to `fn` must be called exactly once.
  //!
  //! @param fn The callable to be invoked when the sender is started.
  //!
  //! @par
  //! The function passed to `just_from` must return an instance of a
  //! specialization of `STDEXEC::completion_signatures<>` that describes the
  //! ways the sink function might be invoked. The sink function returns such a
  //! specialization of `STDEXEC::completion_signatures<>` corresponding to the
  //! arguments passed to it, but if your function uses the sink function in
  //! several different ways, you must specify the return type explicitly.
  //!
  //! @par Example:
  //! @code
  //! // The following sender is equivalent to just(42, 3.14):
  //! auto sndr = exec::just_from([](auto sink) { return sink(42, 3.14); });
  //! @endcode
  //!
  //! @par Example:
  //! @code
  //! // A just_from sender can have multiple completion signatures:
  //! auto sndr = exec::just_from(
  //!   [](auto sink) {
  //!     if (some-condition) {
  //!       sink(42);
  //!     } else {
  //!       sink(3.14);
  //!     }
  //!     return STDEXEC::completion_signatures<STDEXEC::set_value_t(int),
  //!                                           STDEXEC::set_value_t(double)>{};
  //!   });
  //! @endcode
  struct just_from_t : _just_from<just_from_t>
  {
    template <class _Fn>
    struct _sndr : _just_from::_sndr_base<_Fn>
    {};
  };

  //! @brief `just_error_from(fn)` creates a sender that completes inline by
  //! passing a "sink" function to `fn`. Calling the sink function with an
  //! argument sends that argument as an error to the receiver.
  //!
  //! @sa just_from
  struct just_error_from_t : _just_from<just_error_from_t>
  {
    template <class _Fn>
    struct _sndr : _just_from::_sndr_base<_Fn>
    {};
  };

  //! @brief `just_stopped_from(fn)` creates a sender that completes inline by
  //! passing a "sink" function to `fn`. Calling the sink function with no
  //! arguments sends a stopped signal to the receiver.
  //!
  //! @sa just_from
  struct just_stopped_from_t : _just_from<just_stopped_from_t>
  {
    template <class _Fn>
    struct _sndr : _just_from::_sndr_base<_Fn>
    {};
  };

  inline constexpr just_from_t         just_from{};
  inline constexpr just_error_from_t   just_error_from{};
  inline constexpr just_stopped_from_t just_stopped_from{};

}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::just_from_t> : exec::_just_from<exec::just_from_t>::_algo_t
  {};

  template <>
  struct __facade::__algorithm<exec::just_error_from_t>
    : exec::_just_from<exec::just_error_from_t>::_algo_t
  {};

  template <>
  struct __facade::__algorithm<exec::just_stopped_from_t>
    : exec::_just_from<exec::just_stopped_from_t>::_algo_t
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
