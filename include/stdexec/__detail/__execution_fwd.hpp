/*
 * Copyright (c) 2023 NVIDIA Corporation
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

// IWYU pragma: always_keep

#include "__config.hpp"  // IWYU pragma: export

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__concepts.hpp"
#  include "__meta.hpp"
#  include "__type_traits.hpp"
#  include "__utility.hpp"

#  include "__prologue.hpp"

#  if !STDEXEC_USE_MODULES()
// NOLINTBEGIN(bugprone-std-namespace-modification)
STDEXEC_NAMESPACE_STD_BEGIN
  struct monostate;

  template <class...>
  class variant;

  template <class...>
  class tuple;
STDEXEC_NAMESPACE_STD_END
#  endif
// NOLINTEND(bugprone-std-namespace-modification)

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  struct __none_such;
  struct __void
  {};

  namespace __detail
  {
    struct __not_a_variant
    {
      constexpr __not_a_variant() = delete;
    };
  }  // namespace __detail

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _Ts>
  using __std_variant =
    __mcall_if_c<sizeof...(_Ts) == 0,
                 __mconst<__detail::__not_a_variant>,
                 __mtransform<__q1<__decay_t>, __munique<__msort<__q<std::variant>>>>,
                 _Ts...>;

  template <class... _Ts>
  using __nullable_std_variant =
    __mcall<__munique<__msort<__mbind_front<__q<std::variant>, std::monostate>>>,
            __decay_t<_Ts>...>;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _Ts>
  using __decayed_std_tuple = std::tuple<__decay_t<_Ts>...>;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct default_domain;

  STDEXEC_MODULE_EXPORT
  template <class...>
  struct indeterminate_domain;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct set_value_t;
  STDEXEC_MODULE_EXPORT
  struct set_error_t;
  STDEXEC_MODULE_EXPORT
  struct set_stopped_t;

  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT set_value_t const set_value;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT set_error_t const set_error;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT set_stopped_t const set_stopped;

  enum class __disposition
  {
    __value,
    __error,
    __stopped
  };

  constexpr auto __invalid_disposition = static_cast<__disposition>(3);  // invalid value

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Tag>
  concept __completion_tag = __one_of<_Tag, set_value_t, set_error_t, set_stopped_t>;

  STDEXEC_MODULE_EXPORT
  template <class _Sender>
  extern STDEXEC_FWD_DECL_INLINE bool const enable_receiver;

  namespace __env
  {
    template <class _Query, auto _Value>
    struct cprop;
  }  // namespace __env

  STDEXEC_MODULE_EXPORT
  template <class _Query, class _Value>
  struct prop;

  STDEXEC_MODULE_EXPORT
  template <class... _Envs>
  struct env;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct get_env_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_env_t const get_env;

  STDEXEC_MODULE_EXPORT
  template <class _EnvProvider>
  using env_of_t = decltype(STDEXEC::get_env(__declval<_EnvProvider>()));

  //////////////////////////////////////////////////////////////////////////////
  //! @brief The forward progress guarantee that a scheduler's execution agents
  //!        provide [exec.sched].
  //!
  //! Returned by @ref stdexec::get_forward_progress_guarantee. The
  //! enumerators are ordered from strongest to weakest:
  //!
  //! - @c concurrent: once an execution agent has started, it is guaranteed
  //!   to make progress eventually, and a thread of execution is guaranteed
  //!   to be created for it.
  //! - @c parallel: once an execution agent has started, it is guaranteed to
  //!   make progress eventually.
  //! - @c weakly_parallel: an execution agent that has started is not
  //!   guaranteed to make progress eventually unless it is given a chance to
  //!   run by some other mechanism, such as the caller of the scheduler
  //!   driving a run loop.
  STDEXEC_MODULE_EXPORT
  enum class forward_progress_guarantee
  {
    concurrent,
    parallel,
    weakly_parallel
  };

  struct __execute_may_block_caller_t;
  STDEXEC_MODULE_EXPORT
  struct get_forward_progress_guarantee_t;
  STDEXEC_MODULE_EXPORT
  struct get_scheduler_t;
  STDEXEC_MODULE_EXPORT
  struct get_start_scheduler_t;
  STDEXEC_MODULE_EXPORT
  struct get_delegation_scheduler_t;
  STDEXEC_MODULE_EXPORT
  template <__completion_tag _CPO>
  struct get_completion_scheduler_t;
  STDEXEC_MODULE_EXPORT
  template <class _CPO = void>
  struct get_completion_domain_t;
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <__completion_tag _CPO>
  struct __get_completion_behavior_t;
  STDEXEC_MODULE_EXPORT
  struct get_domain_t;
  STDEXEC_MODULE_EXPORT
  struct get_await_completion_adaptor_t;

  struct __debug_env_t;

  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT __execute_may_block_caller_t const
    __execute_may_block_caller;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_forward_progress_guarantee_t const
    get_forward_progress_guarantee;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_scheduler_t const get_scheduler;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_start_scheduler_t const get_start_scheduler;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_delegation_scheduler_t const get_delegation_scheduler;
#  if STDEXEC_NVCC() && STDEXEC_MSVC()
  STDEXEC_MODULE_EXPORT
  template <__completion_tag _CPO>
  STDEXEC_GLOBAL_CONSTANT_TEMPLATE get_completion_scheduler_t<_CPO> get_completion_scheduler{};
  STDEXEC_MODULE_EXPORT
  template <class _CPO = void>
  STDEXEC_GLOBAL_CONSTANT_TEMPLATE get_completion_domain_t<_CPO> get_completion_domain{};
#  else
  STDEXEC_MODULE_EXPORT
  template <__completion_tag _CPO>
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT_TEMPLATE get_completion_scheduler_t<_CPO>
                                                   get_completion_scheduler;
  STDEXEC_MODULE_EXPORT
  template <class _CPO = void>
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT_TEMPLATE get_completion_domain_t<_CPO>
                                                   get_completion_domain;
#  endif
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_domain_t const get_domain;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_await_completion_adaptor_t const
    get_await_completion_adaptor;

  template <class _Tag, class _Attrs, class... _Env>
  using __completion_domain_t = __call_result_or_t<get_completion_domain_t<_Tag>,
                                                   indeterminate_domain<>,
                                                   _Attrs,
                                                   _Env const &...>;

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Env>
  concept __is_debug_env = __callable<__debug_env_t, _Env>;

  // With STDEXEC_ENABLE_EXTRA_TYPE_CHECKING, connect checks a sender's completions by also
  // connecting it to a debug receiver, which instantiates its children's operations as well.
  // So the check happens once, at the outermost connect: a receiver to which an algorithm
  // connects a child (or subscribes a sequence) declares a member type __child_receiver_t,
  // and connecting to it skips the check. (Checking each child again would instantiate the
  // operations below it again, at every level.)
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Receiver>
  concept __child_receiver = requires { typename __decay_t<_Receiver>::__child_receiver_t; };

  namespace __debug
  {
    struct __completion_signatures
    {};
  }  // namespace __debug

  //////////////////////////////////////////////////////////////////////////////
  // concept tag types:
  STDEXEC_MODULE_EXPORT
  struct sender_tag;
  STDEXEC_MODULE_EXPORT
  struct operation_state_tag;
  STDEXEC_MODULE_EXPORT
  struct scheduler_tag;
  STDEXEC_MODULE_EXPORT
  struct receiver_tag;

  // concept tag aliases for backwards compatibility:
  STDEXEC_MODULE_EXPORT
  using sender_t = sender_tag;
  STDEXEC_MODULE_EXPORT
  using operation_state_t = operation_state_tag;
  STDEXEC_MODULE_EXPORT
  using scheduler_t = scheduler_tag;
  STDEXEC_MODULE_EXPORT
  using receiver_t = receiver_tag;

  template <class _Tag, class _Sndr, class... _Env>
  STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
  constexpr auto __get_completion_behavior() noexcept;

  template <class _Env>
  using __domain_of_t = __decay_t<__call_result_t<get_domain_t, _Env>>;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  template <class... _Sigs>
  struct completion_signatures;

  template <class _Completions>
  concept __valid_completion_signatures = __ok<_Completions>
                                       && __is_instance_of<_Completions, completion_signatures>;

  STDEXEC_MODULE_EXPORT
  struct dependent_sender_error;

  namespace __cmplsigs
  {
    STDEXEC_MODULE_EXPORT
    struct get_completion_signatures_t;
  }  // namespace __cmplsigs

  STDEXEC_MODULE_EXPORT
  using __cmplsigs::get_completion_signatures_t;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _WHAT_;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _WHERE_;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _WHY_;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _IN_ALGORITHM_;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _WITH_FUNCTION_;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _WITH_ARGUMENTS_;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _WITH_QUERY_;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct _FUNCTION_IS_NOT_CALLABLE_WITH_THE_GIVEN_ARGUMENTS_;

#  if STDEXEC_NO_STDCPP_CONSTEXPR_EXCEPTIONS()

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class... _What, class... _Values>
  [[nodiscard]]
  consteval auto __throw_compile_time_error(_Values...) -> __mexception<_What...>;

#  else  // ^^^ no constexpr exceptions ^^^ / vvv constexpr exceptions vvv

  // C++26, https://wg21.link/p3068
  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _What, class... _More, class... _Values>
  [[noreturn, nodiscard]]
  consteval auto __throw_compile_time_error(_Values...) -> completion_signatures<>;

#  endif  // ^^^ constexpr exceptions ^^^

  template <class... _What>
  [[nodiscard]]
  consteval auto __throw_compile_time_error(__mexception<_What...>);

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct connect_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT connect_t const connect;

  STDEXEC_MODULE_EXPORT
  template <class _Sender, class _Receiver>
  using connect_result_t = decltype(STDEXEC::connect(__declval<_Sender>(), __declval<_Receiver>()));

#  if STDEXEC_NVCC() && STDEXEC_MSVC()
  namespace __detail
  {
    template <class _Sender>
    constexpr bool __enable_sender_impl() noexcept;
  }  // namespace __detail
  STDEXEC_MODULE_EXPORT
  template <class _Sender>
  inline constexpr bool enable_sender = __detail::__enable_sender_impl<_Sender>();
#  else
  STDEXEC_MODULE_EXPORT
  template <class _Sender>
  extern STDEXEC_FWD_DECL_INLINE bool const enable_sender;
#  endif

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct start_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT start_t const start;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct schedule_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT schedule_t const schedule;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct as_awaitable_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT as_awaitable_t const as_awaitable;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct transform_sender_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT transform_sender_t const transform_sender;

  STDEXEC_MODULE_EXPORT
  template <class _Sender, class... _Env>
  using transform_sender_result_t = decltype(STDEXEC::transform_sender(__declval<_Sender>(),
                                                                       __declval<_Env>()...));

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct starts_on_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT starts_on_t const starts_on;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct schedule_from_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT schedule_from_t const schedule_from;

  STDEXEC_MODULE_EXPORT
  struct continues_on_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT continues_on_t const continues_on;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct bulk_t;
  STDEXEC_MODULE_EXPORT
  struct bulk_chunked_t;
  STDEXEC_MODULE_EXPORT
  struct bulk_unchunked_t;

  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT bulk_t const bulk;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT bulk_chunked_t const bulk_chunked;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT bulk_unchunked_t const bulk_unchunked;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct just_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT just_t const just;

  STDEXEC_MODULE_EXPORT
  struct just_error_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT just_error_t const just_error;

  STDEXEC_MODULE_EXPORT
  struct just_stopped_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT just_stopped_t const just_stopped;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct then_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT then_t const then;

  STDEXEC_MODULE_EXPORT
  struct upon_error_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT upon_error_t const upon_error;

  STDEXEC_MODULE_EXPORT
  struct upon_stopped_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT upon_stopped_t const upon_stopped;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct let_value_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT let_value_t const let_value;

  STDEXEC_MODULE_EXPORT
  struct let_error_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT let_error_t const let_error;

  STDEXEC_MODULE_EXPORT
  struct let_stopped_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT let_stopped_t const let_stopped;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct when_all_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT when_all_t const when_all;

  STDEXEC_MODULE_EXPORT
  struct when_all_with_variant_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT when_all_with_variant_t const when_all_with_variant;

  //////////////////////////////////////////////////////////////////////////////
  struct __read_env_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT __read_env_t const read_env;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct __write_env_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT __write_env_t const write_env;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct into_variant_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT into_variant_t const into_variant;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct on_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT on_t const on;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct affine_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT affine_t const affine;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  struct stopped_as_error_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT stopped_as_error_t const stopped_as_error;

  STDEXEC_MODULE_EXPORT
  struct stopped_as_optional_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT stopped_as_optional_t const stopped_as_optional;

  //////////////////////////////////////////////////////////////////////////////
  STDEXEC_MODULE_EXPORT
  template <__class _Derived>
  struct sender_adaptor_closure;

  //////////////////////////////////////////////////////////////////////////////
  // coroutine-related types

  STDEXEC_MODULE_EXPORT
  template <class _Ty = void, class _TaskEnv = env<>>
  class [[nodiscard]] task;

  // `task_scheduler` is an alias for a nested class of a class template so that
  // its (expensive) type-erased backend member is not instantiated until a
  // task_scheduler is actually used. The class is defined in
  // __task_scheduler.hpp.
  template <class _Dep = void>
  struct __task_scheduler_
  {
    class type;
  };

  STDEXEC_MODULE_EXPORT
  using task_scheduler = __task_scheduler_<>::type;

  STDEXEC_MODULE_EXPORT
  struct task_scheduler_domain;

  //////////////////////////////////////////////////////////////////////////////
  // deprecated interfaces (see __deprecations.hpp):
  STDEXEC_MODULE_EXPORT_AUTHORING
  struct __transfer_just_t;
  STDEXEC_MODULE_EXPORT_AUTHORING
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT __transfer_just_t const __transfer_just;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct __transfer_when_all_t;
  STDEXEC_MODULE_EXPORT_AUTHORING
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT __transfer_when_all_t const __transfer_when_all;

  STDEXEC_MODULE_EXPORT_AUTHORING
  struct __transfer_when_all_with_variant_t;
  STDEXEC_MODULE_EXPORT_AUTHORING
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT __transfer_when_all_with_variant_t const
    __transfer_when_all_with_variant;
}  // namespace STDEXEC

// Moved to namespace experimental::execution from namespace STDEXEC because
// they are no longer getting standardized:
namespace experimental::execution
{
  struct split_t;
  struct ensure_started_t;
  struct start_detached_t;
  struct __execute_t;

  // These cannot be forward-declared `inline` because the deprecated aliases in
  // __deprecations.hpp odr-use them without their definitions being visible.
#  if !STDEXEC_GCC_MODULES_INLINE_REDECL_BUG()
  extern split_t const          split;
  extern ensure_started_t const ensure_started;
  extern start_detached_t const start_detached;
  extern __execute_t const      __execute;
#  endif
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTBEGIN(bugprone-std-namespace-modification)
STDEXEC_P2300_NAMESPACE_BEGIN()
  STDEXEC_MODULE_EXPORT
  struct forwarding_query_t;
  STDEXEC_MODULE_EXPORT
  struct get_allocator_t;
  STDEXEC_MODULE_EXPORT
  struct get_scheduler_allocator_t;
  STDEXEC_MODULE_EXPORT
  struct get_stop_token_t;

  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT forwarding_query_t const forwarding_query;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_allocator_t const get_allocator;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_scheduler_allocator_t const get_scheduler_allocator;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT get_stop_token_t const get_stop_token;

  STDEXEC_MODULE_EXPORT
  template <class _Env>
  using stop_token_of_t = STDEXEC::__decay_t<STDEXEC::__call_result_t<get_stop_token_t, _Env>>;

  STDEXEC_MODULE_EXPORT
  struct never_stop_token;
  STDEXEC_MODULE_EXPORT
  class inplace_stop_source;
  STDEXEC_MODULE_EXPORT
  class inplace_stop_token;
  STDEXEC_MODULE_EXPORT
  template <class _Fn>
  class inplace_stop_callback;
STDEXEC_P2300_NAMESPACE_END()

////////////////////////////////////////////////////////////////////////////////
STDEXEC_P2300_NAMESPACE_BEGIN(this_thread)
  STDEXEC_MODULE_EXPORT
  struct sync_wait_t;
  STDEXEC_MODULE_EXPORT
  struct sync_wait_with_variant_t;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT sync_wait_t const sync_wait;
  STDEXEC_MODULE_EXPORT
  extern STDEXEC_FWD_DECL_GLOBAL_CONSTANT sync_wait_with_variant_t const sync_wait_with_variant;
STDEXEC_P2300_NAMESPACE_END(this_thread)
// NOLINTEND(bugprone-std-namespace-modification)

// NOT TO SPEC: make sync_wait et. al. available in namespace STDEXEC (possibly
// std::execution) as well:
// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::forwarding_query_t)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::get_allocator_t)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::get_scheduler_allocator_t)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::get_stop_token_t)

  STDEXEC_P2300_DEPRECATED_SYMBOL(std::forwarding_query)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::get_stop_token)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::get_allocator)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::get_scheduler_allocator)

  STDEXEC_P2300_DEPRECATED_SYMBOL(std::stop_token_of_t)

  STDEXEC_P2300_DEPRECATED_SYMBOL(std::never_stop_token)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::inplace_stop_source)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::inplace_stop_token)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::inplace_stop_callback)

  STDEXEC_P2300_DEPRECATED_SYMBOL(std::this_thread::sync_wait_t)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::this_thread::sync_wait)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::this_thread::sync_wait_with_variant_t)
  STDEXEC_P2300_DEPRECATED_SYMBOL(std::this_thread::sync_wait_with_variant)
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
