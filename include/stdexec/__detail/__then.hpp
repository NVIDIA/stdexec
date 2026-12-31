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

#  include "__sender_adaptor_closure.hpp"
#  include "__sender_facade.hpp"
#  include "__senders.hpp"
#  include "__upon.hpp"

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  //////////////////////////////////////////////////////////////////////////////
  // [exec.then]

  //////////////////////////////////////////////////////////////////////////////
  //! @brief A pipeable sender adaptor that transforms a predecessor sender's
  //!        value completion by invoking a callable on the values it produces.
  //!
  //! @c then maps the value channel of a sender through a function while
  //! forwarding the error and stopped channels unchanged. It is the
  //! asynchronous analogue of applying `std::invoke` to the result of a
  //! synchronous computation, and is the most common sender adaptor in
  //! practice; most sender pipelines contain at least one @c then.
  //!
  //! Both call syntaxes are supported (the second is the *pipeable* form):
  //!
  //! @code{.cpp}
  //! auto s1 = stdexec::then(sndr, f);   // direct invocation
  //! auto s2 = sndr | stdexec::then(f);  // pipe syntax
  //! @endcode
  //!
  //! The two forms are expression-equivalent. See [exec.then] in the
  //! C++26 working draft for the normative specification.
  //!
  //! **Completion signatures.**
  //!
  //! Given a predecessor sender @c sndr with completion signatures
  //!
  //! @code{.cpp}
  //! set_value_t(Vs...)               // one or more value completions
  //! set_error_t(Es)...               // zero or more error completions
  //! set_stopped_t()                  // optional stopped completion
  //! @endcode
  //!
  //! the sender produced by `then(sndr, f)` has completion signatures
  //!
  //! @code{.cpp}
  //! set_value_t(R)                   // R = decltype(std::invoke(f, Vs...))
  //!                                  // (or set_value_t() when R is void)
  //! set_error_t(Es)...               // forwarded unchanged from sndr
  //! set_error_t(std::exception_ptr)  // added when invoking f may throw
  //! set_stopped_t()                  // forwarded unchanged from sndr
  //! @endcode
  //!
  //! If @c sndr has multiple value completions, @c f must be invocable with
  //! every one of them; otherwise the program is ill-formed and the diagnostic
  //! surfaces at the point where the resulting sender is connected to a
  //! receiver. The resulting value-completion arity is always one: each
  //! distinct return type
  //! @c R from invoking @c f contributes a @c set_value_t(R) overload.
  //!
  //! **Exception behavior.**
  //!
  //! If invoking @c f throws, the exception is delivered through
  //! @c set_error_t(std::exception_ptr) on the resulting sender. When @c f is
  //! @c noexcept for every value-argument pack of @c sndr, no additional
  //! @c std::exception_ptr error completion is added.
  //!
  //! **Cancellation.**
  //!
  //! @c then does not interact with the receiver's stop token. When @c sndr
  //! completes with @c set_stopped, @c f is not invoked and the stopped
  //! completion is forwarded to the downstream receiver.
  //!
  //! **Example.**
  //!
  //! @code{.cpp}
  //! #include <stdexec/execution.hpp>
  //! #include <cassert>
  //!
  //! int main() {
  //!   using namespace stdexec;
  //!
  //!   auto sndr = just(21)
  //!             | then([](int x) { return x * 2; })
  //!             | then([](int x) { return x + 1; });
  //!
  //!   auto [v] = sync_wait(std::move(sndr)).value();
  //!   assert(v == 43);
  //! }
  //! @endcode
  //!
  //! @see stdexec::upon_error   — adapt the error channel
  //! @see stdexec::upon_stopped — adapt the stopped channel
  //! @see stdexec::let_value    — adapt the value channel with a
  //!                              sender-returning function
  struct then_t
  {
    using __sender_adaptor = void;

    //! @brief Construct a sender that adapts @c __sndr by invoking @c __fun
    //!        with each value-completion argument pack it produces.
    //!
    //! @tparam _Sender A type satisfying the @c stdexec::sender concept.
    //! @tparam _Fun    A decayed, move-constructible callable type
    //!                 (satisfying the internal `__movable_value` concept).
    //!
    //! @param __sndr   The predecessor sender whose value-completion is to be
    //!                 adapted. Perfect-forwarded into the resulting sender, so
    //!                 an rvalue is moved and an lvalue copied as needed.
    //! @param __fun    The function (or callable) to invoke with each
    //!                 value-completion of @c __sndr. Stored by value (decayed)
    //!                 in the resulting sender.
    //!
    //! @returns A sender that, when connected to a receiver and started, drives
    //!          @c __sndr and routes each of its value-completions through
    //!          @c __fun. The error and stopped channels are forwarded
    //!          unchanged.
    //!
    //! @pre @c __fun must be invocable with every value-completion argument
    //!      pack of @c __sndr (with appropriate value categories). Otherwise
    //!      the program is ill-formed at the point where the resulting sender
    //!      is connected to a receiver.
    template <class _Sender, __movable_value _Fun>
      requires(!__detail::__adaptor_needs_a_sender<_Sender>) && sender<_Sender>
    STDEXEC_ATTRIBUTE(host, device)
    constexpr auto operator()(_Sender&& __sndr, _Fun __fun) const
      noexcept(__nothrow_decay_copyable<_Sender, _Fun>) -> __well_formed_sender auto;

    //! @brief Construct a sender-adaptor closure that, when applied to a
    //!        sender, produces `then(sndr, __fun)`.
    //!
    //! This overload enables the pipe syntax: `sndr | then(__fun)` is
    //! equivalent to `then(sndr, __fun)`.
    //!
    //! @tparam _Fun  A decayed, move-constructible callable type
    //!               (satisfying the internal `__movable_value` concept).
    //! @param __fun  The callable to invoke on the predecessor's value
    //!               completions when the closure is later applied to a sender.
    //!
    //! @returns A sender-adaptor closure object that captures @c __fun by
    //!          value. When piped against a sender @c sndr, it yields the
    //!          sender `then(sndr, std::move(__fun))`.
    template <__movable_value _Fun>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto operator()(_Fun __fun) const noexcept(__nothrow_decay_copyable<_Fun>)
    {
      return __closure(*this, static_cast<_Fun&&>(__fun));
    }
  };

  template <>
  struct __facade::__algorithm<then_t> : __upon::__algo<then_t, set_value_t>
  {};

  template <class _Fun, class _Sender>
  struct __then_sender : __facade::__sender<then_t, _Fun, _Sender>
  {};

  template <class _Fun, class _Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    __then_sender(then_t, _Fun, _Sender) -> __then_sender<_Fun, _Sender>;

  template <class _Sender, __movable_value _Fun>
    requires(!__detail::__adaptor_needs_a_sender<_Sender>) && sender<_Sender>
  STDEXEC_ATTRIBUTE(host, device)
  inline constexpr auto then_t::operator()(_Sender && __sndr, _Fun __fun) const
    noexcept(__nothrow_decay_copyable<_Sender, _Fun>) -> __well_formed_sender auto
  {
    return __then_sender{then_t(), static_cast<_Fun&&>(__fun), static_cast<_Sender&&>(__sndr)};
  }

  //! @brief The customization point object for the @c then sender adaptor.
  //!
  //! @c then is an instance of @c then_t. See @ref then_t for the full
  //! description, the completion-signature transformation rules, exception and
  //! cancellation behavior, and a usage example.
  //!
  //! @hideinitializer
  STDEXEC_GLOBAL_CONSTANT then_t then{};
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
