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

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "__completion_behavior.hpp"
#  include "__concepts.hpp"
#  include "__query.hpp"

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  //////////////////////////////////////////////////////////////////////////////
  // [exec.queries]

  // [exec.get.await.adapt]
  struct get_await_completion_adaptor_t : __query<get_await_completion_adaptor_t>
  {
    template <class _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      static_assert(STDEXEC::__nothrow_callable<get_await_completion_adaptor_t, _Env const &>);
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    static consteval auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  STDEXEC_GLOBAL_CONSTANT get_await_completion_adaptor_t get_await_completion_adaptor{};

  // The attributes of a sender adaptor that does not introduce asynchrony.
  template <class _Sender>
  struct __sync_attrs
  {
    template <class _Tag, class... _Env>
    [[nodiscard]]
    constexpr auto query(__get_completion_behavior_t<_Tag>, _Env const &...) const noexcept
    {
      return __get_completion_behavior<_Tag, _Sender, _Env...>();
    }

    template <class _Attrs = env_of_t<_Sender>, __forwarding_query _Query, class... _Args>
      requires __queryable_with<_Attrs, _Query, _Args...>
    [[nodiscard]]
    constexpr auto query(_Query, _Args &&...__args) const
      noexcept(__nothrow_queryable_with<_Attrs, _Query, _Args...>)
        -> __query_result_t<_Attrs, _Query, _Args...>
    {
      return get_env(__sndr_).query(_Query(), static_cast<_Args &&>(__args)...);
    }

    _Sender const &__sndr_;
  };

  template <class _Sender>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __sync_attrs(_Sender const &) -> __sync_attrs<_Sender>;
}  // namespace STDEXEC

#  include "__epilogue.hpp"

STDEXEC_P2300_NAMESPACE_BEGIN()
  //////////////////////////////////////////////////////////////////////////////
  //! @brief The type of the @c get_allocator query object [exec.get.allocator].
  //!
  //! @c get_allocator(env) asks the queryable object @c env for the allocator
  //! that operations connected to it should use for any memory they need to
  //! allocate.
  //!
  //! - <tt>get_allocator(env)</tt> returns <tt>env.query(get_allocator)</tt>.
  //!   The call must be @c noexcept and the result must model a simple
  //!   allocator. There is no default: the call is ill-formed if @c env does
  //!   not answer the query.
  //! - <tt>get_allocator()</tt>, with no argument, returns a sender that
  //!   completes with the allocator of the receiver's environment. It is
  //!   equivalent to <tt>read_env(get_allocator)</tt>.
  //!
  //! The query is forwarding: environments that wrap another environment
  //! forward it to the wrapped one.
  //!
  //! @code{.cpp}
  //! auto env = stdexec::prop{stdexec::get_allocator, std::allocator<int>{}};
  //! auto alloc = stdexec::get_allocator(env);
  //! @endcode
  //!
  //! @see stdexec::read_env
  struct get_allocator_t : STDEXEC::__query<get_allocator_t>
  {
    using STDEXEC::__query<get_allocator_t>::operator();

    // defined in __read_env.hpp
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto operator()() const noexcept;

    template <class _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      static_assert(STDEXEC::__nothrow_callable<get_allocator_t, _Env const &>);
      using __alloc_t = STDEXEC::__call_result_t<get_allocator_t, _Env const &>;
      static_assert(STDEXEC::__simple_allocator<STDEXEC::__decay_t<__alloc_t>>);
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    static consteval auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  //! @brief The @c get_allocator query object. See @ref get_allocator_t.
  //! @hideinitializer
  STDEXEC_GLOBAL_CONSTANT get_allocator_t get_allocator{};

  // [exec.get.scheduler.allocator]
  struct get_scheduler_allocator_t : STDEXEC::__query<get_scheduler_allocator_t>
  {
    using STDEXEC::__query<get_scheduler_allocator_t>::operator();

    // defined in __read_env.hpp
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto operator()() const noexcept;

    template <class _Env>
      requires(!STDEXEC::__callable<STDEXEC::__query<get_scheduler_allocator_t>, _Env const &>)
           && STDEXEC::__callable<get_allocator_t, _Env const &>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto operator()(_Env const &__env) const
      noexcept(STDEXEC::__nothrow_callable<get_allocator_t, _Env const &>)
        -> STDEXEC::__call_result_t<get_allocator_t, _Env const &>
    {
      return get_allocator(__env);
    }

    template <class _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      static_assert(STDEXEC::__nothrow_callable<get_scheduler_allocator_t, _Env const &>);
      using __alloc_t = STDEXEC::__call_result_t<get_scheduler_allocator_t, _Env const &>;
      static_assert(STDEXEC::__simple_allocator<STDEXEC::__decay_t<__alloc_t>>);
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    static consteval auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  STDEXEC_GLOBAL_CONSTANT get_scheduler_allocator_t get_scheduler_allocator{};
STDEXEC_P2300_NAMESPACE_END()
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
