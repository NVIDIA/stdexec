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

#include "../stdexec/__detail/__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#include "../stdexec/__detail/__completion_behavior.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  //! @brief The possible answers to the @c get_completion_behavior query, and
  //!        functions for reasoning about them.
  //!
  //! A sender's completion behavior says *where and when* it completes
  //! relative to the call to @c start. The possible values are:
  //!
  //! - @c completion_behavior::inline_completion: the operation completes
  //!   synchronously, before @c start returns, on the thread that called it.
  //! - @c completion_behavior::asynchronous_affine: the operation completes
  //!   asynchronously, but on the execution context that started it.
  //! - @c completion_behavior::asynchronous: the operation completes
  //!   asynchronously, and possibly on a different context than the one that
  //!   started it.
  //! - @c completion_behavior::unknown: nothing is known. This is the answer
  //!   for a sender that does not answer the query, and the weakest of them.
  //!
  //! Behaviors combine with @c operator|, and @c completion_behavior::common
  //! computes the combination for any number of them; the result is the
  //! strongest statement true of all of the inputs. For example, a sender
  //! that may complete inline or asynchronously on the starting context has
  //! the combination of @c inline_completion and @c asynchronous_affine,
  //! which is still affine.
  //!
  //! @see exec::get_completion_behavior
  struct completion_behavior
  {
   private:
    using __cb_t = STDEXEC::__completion_behavior;

   public:
    using unknown_t             = __cb_t::__unknown_t;
    using asynchronous_t        = __cb_t::__asynchronous_t;
    using asynchronous_affine_t = __cb_t::__asynchronous_affine_t;
    using inline_completion_t   = __cb_t::__inline_completion_t;
    using common_t              = __cb_t::__common_t;

    static constexpr auto const &unknown             = __cb_t::__unknown;
    static constexpr auto const &asynchronous        = __cb_t::__asynchronous;
    static constexpr auto const &asynchronous_affine = __cb_t::__asynchronous_affine;
    static constexpr auto const &inline_completion   = __cb_t::__inline_completion;
    static constexpr auto const &common              = __cb_t::__common;

    //! @brief True if the behavior guarantees that the operation completes on
    //!        the context that started it.
    template <class _CB>
    static constexpr bool is_affine(_CB cb) noexcept
    {
      return __cb_t::__is_affine(cb);
    }

    //! @brief True if the behavior guarantees that the operation never
    //!        completes inline.
    template <class _CB>
    static constexpr bool is_always_asynchronous(_CB cb) noexcept
    {
      return __cb_t::__is_always_asynchronous(cb);
    }

    //! @brief True if the operation may complete asynchronously.
    template <class _CB>
    static constexpr bool may_be_asynchronous(_CB cb) noexcept
    {
      return __cb_t::__may_be_asynchronous(cb);
    }
  };

  //! @brief The type of the @c get_completion_behavior sender attribute query.
  //!
  //! A sender advertises how it completes by providing, in its attributes, a
  //! @c noexcept member
  //! <tt>query(exec::get_completion_behavior_t<Tag>)</tt>, for @c Tag one of
  //! @c set_value_t, @c set_error_t and @c set_stopped_t, that returns one of
  //! the constants of @ref exec::completion_behavior. The member may take the
  //! receiver's environment as a second parameter. A sender that does not
  //! answer is assumed to be @c completion_behavior::unknown.
  //!
  //! This is a *sender attribute query* and it is forwarding.
  //!
  //! @code{.cpp}
  //! struct my_attrs
  //! {
  //!   template <class Tag>
  //!   constexpr auto query(exec::get_completion_behavior_t<Tag>) const noexcept
  //!   {
  //!     return exec::completion_behavior::inline_completion;
  //!   }
  //! };
  //! @endcode
  //!
  //! @tparam _Tag One of @c set_value_t, @c set_error_t or @c set_stopped_t.
  template <STDEXEC::__completion_tag _Tag>
  using get_completion_behavior_t = STDEXEC::__get_completion_behavior_t<_Tag>;

  //! @brief Asks a sender how it completes with a given kind of completion.
  //!
  //! <tt>exec::get_completion_behavior<Tag, Sndr, Env...>()</tt> evaluates
  //! the @ref exec::get_completion_behavior_t "get_completion_behavior_t<Tag>"
  //! query on the attributes of @c Sndr, optionally in the environment
  //! @c Env, and returns the resulting constant, one of those of
  //! @ref exec::completion_behavior. Algorithms use it to pick a cheaper
  //! implementation when they can prove, for example, that a child completes
  //! inline or on the starting context.
  //!
  //! @code{.cpp}
  //! constexpr auto cb =
  //!   exec::get_completion_behavior<stdexec::set_value_t,
  //!                                 decltype(stdexec::just(42))>();
  //! static_assert(exec::completion_behavior::is_affine(cb));
  //! @endcode
  //!
  //! @tparam _Tag  One of @c set_value_t, @c set_error_t or @c set_stopped_t.
  //! @tparam _Sndr The sender type to ask.
  //! @tparam _Env  Optionally, the environment of the receiver.
  template <class _Tag, class _Sndr, class... _Env>
  STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
  constexpr auto get_completion_behavior() noexcept
  {
    return STDEXEC::__completion_behavior_of_v<_Tag, STDEXEC::env_of_t<_Sndr>, _Env...>();
  }
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
