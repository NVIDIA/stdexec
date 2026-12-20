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

#  include "../stop_token.hpp"
#  include "__affine.hpp"
#  include "__as_awaitable.hpp"
#  include "__awaitable.hpp"
#  include "__meta.hpp"
#  include "__optional.hpp"
#  include "__schedulers.hpp"
#  include "__task_scheduler.hpp"  // IWYU pragma: export

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <exception>
#    include <memory>
#    include <type_traits>
#    include <utility>
#  endif

#  include "__prologue.hpp"

STDEXEC_PRAGMA_IGNORE_GNU("-Wmismatched-new-delete")

// NOLINTBEGIN(bugprone-derived-method-shadowing-base-method)

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
#  if !STDEXEC_NO_STDCPP_COROUTINES()
  //////////////////////////////////////////////////////////////////////////////
  // STDEXEC::with_error
  STDEXEC_MODULE_EXPORT
  template <class _Error>
  struct with_error
  {
    using type = __decay_t<_Error>;
    type error;
  };

  template <class _Error>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE with_error(_Error) -> with_error<_Error>;

  //////////////////////////////////////////////////////////////////////////////
  // STDEXEC::with_stopped
  STDEXEC_MODULE_EXPORT
  struct with_stopped
  {};

  struct _THE_CURRENT_ENVIRONMENT_IS_INCOMPATIBLE_WITH_THE_TASK_ENVIRONMENT_;
  struct _THE_ALLOCATOR_IN_THE_ENVIRONMENT_IS_INCOMPATIBLE_WITH_THE_TASK_ALLOCATOR_;
  struct _THE_START_SCHEDULER_IN_THE_ENVIRONMENT_IS_INCOMPATIBLE_WITH_THE_TASK_START_SCHEDULER_;

  namespace __task
  {
    // `co_return with_stopped{}` completes the task with set_stopped, unless _Ty
    // can be constructed from with_stopped, in which case it is an ordinary value.
    template <class _Ty, class _Value>
    inline constexpr bool __co_returns_stopped_v = __same_as<__decay_t<_Value>, with_stopped>
                                                && !__std::convertible_to<with_stopped, _Ty>;

    ////////////////////////////////////////////////////////////////////////////
    // A base class for task::promise_type so it can be specialized when _Ty is
    // void:
    template <class _Promise, class _Ty>
    struct __promise_base
    {
      template <class _Value = _Ty>
        requires(!__co_returns_stopped_v<_Ty, _Value>)
      constexpr void return_value(_Value&& __value)
      {
        __result_.emplace(static_cast<_Value&&>(__value));
      }

      template <class _Error>
        requires(!__std::convertible_to<with_error<_Error>, _Ty>)
      constexpr void return_value(with_error<_Error> __error)  //
        noexcept(noexcept(static_cast<_Promise&>(*this).__set_error(std::move(__error).error)))
      {
        static_cast<_Promise&>(*this).__set_error(std::move(__error).error);
      }

      // This is a template so that `co_return {};` can't deduce it. A non-template
      // `with_stopped` parameter would accept `{}` (with_stopped is an empty
      // aggregate) and tie with the value overload above for any _Ty that `{}`
      // converts to by a user-defined conversion, silently stopping the task.
      template <class _Stopped>
        requires(__co_returns_stopped_v<_Ty, _Stopped>)
      constexpr void return_value(_Stopped&&) noexcept
      {
        static_cast<_Promise&>(*this).__set_stopped();
      }

      [[nodiscard]]
      constexpr auto __result() noexcept -> _Ty&
      {
        return *__result_;
      }

      __optional<_Ty> __result_{};
    };

    template <class _Promise>
    struct __promise_base<_Promise, void>
    {
      constexpr void return_void() {}

#    if !STDEXEC_NO_STDCPP_COROUTINE_RETURN_VOID_AND_VALUE()
      template <class _Error>
      constexpr void return_value(with_error<_Error> __error)  //
        noexcept(noexcept(static_cast<_Promise&>(*this).__set_error(std::move(__error).error)))
      {
        static_cast<_Promise&>(*this).__set_error(std::move(__error).error);
      }

      constexpr void return_value(with_stopped) noexcept
      {
        static_cast<_Promise&>(*this).__set_stopped();
      }
#    endif

      constexpr void __result() {}
    };

    constexpr size_t __divmod(size_t __total_size, size_t __chunk_size) noexcept
    {
      return (__total_size / __chunk_size) + (__total_size % __chunk_size != 0);
    }

    struct alignas(__STDCPP_DEFAULT_NEW_ALIGNMENT__) __memblock
    {
      std::byte __storage_[__STDCPP_DEFAULT_NEW_ALIGNMENT__];
    };

    struct __any_alloc_base
    {
      virtual void __deallocate_(void* __ptr, size_t __bytes) noexcept = 0;
    };

    template <class _PAlloc>
    struct __any_alloc final : __any_alloc_base
    {
      using value_type = std::allocator_traits<_PAlloc>::value_type;
      static_assert(__same_as<value_type, __memblock>);

      explicit __any_alloc(_PAlloc __alloc)
        : __alloc_(std::move(__alloc))
      {}

      void __deallocate_(void* __ptr, size_t __bytes) noexcept final
      {
        // __bytes here is the same as __bytes passed to promise_type::operator
        // new. We overallocated to store the allocator in the blocks
        // immediately following the promise object. We now use that allocator
        // to deallocate the entire block of memory:
        size_t const __promise_blocks = __task::__divmod(__bytes, sizeof(__memblock));
        [[maybe_unused]]
        void* const __alloc_loc = static_cast<__memblock*>(__ptr) + __promise_blocks;
        // the number of blocks needed to store an object of type __palloc_t:
        static constexpr size_t __alloc_blocks =
          __task::__divmod(sizeof(__task::__any_alloc<_PAlloc>), sizeof(__task::__memblock));

        // Quick sanity check to make sure the allocator is where we expect it
        // to be.
        STDEXEC_ASSERT(__alloc_loc == static_cast<void*>(this));

        // Move the allocator out of the block before deallocating, in case the
        // allocator is stateful and its destructor does something interesting:
        auto __alloc = std::move(__alloc_);
        // Destroy self:
        std::destroy_at(this);
        // Deallocate the entire block of memory:
        std::allocator_traits<_PAlloc>::deallocate(__alloc,
                                                   static_cast<__memblock*>(__ptr),
                                                   __promise_blocks + __alloc_blocks);
      }

      _PAlloc __alloc_;
    };

    template <class _StopSource>
    using __stop_source_token_t = decltype(__declval<_StopSource>().get_token());

    template <class _TaskEnv>
    using __allocator_t = _TaskEnv::allocator_type;

    template <class _TaskEnv>
    using __start_scheduler_t = _TaskEnv::start_scheduler_type;

    template <class _TaskEnv>
    using __stop_source_t = _TaskEnv::stop_source_type;

    template <class _TaskEnv>
    using __error_t = _TaskEnv::error_types;

    template <class _TaskEnv, class _ParentEnv>
    using __environment_t = _TaskEnv::template env_type<_ParentEnv>;

    template <class _TaskEnv>
    using __allocator_type = __mcall_or<__qi<__allocator_t>, std::allocator<std::byte>, _TaskEnv>;

    template <class _TaskEnv>
    using __start_scheduler_type = __mcall_or<__qi<__start_scheduler_t>, task_scheduler, _TaskEnv>;

    template <class _TaskEnv>
    using __stop_source_type = __mcall_or<__qi<__stop_source_t>, inplace_stop_source, _TaskEnv>;

    template <class _TaskEnv>
    using __stop_token_type = __stop_source_token_t<__stop_source_type<_TaskEnv>>;

    template <class _TaskEnv>
    using __error_types = __mcall_or<__qi<__error_t>, __eptr_completion_t, _TaskEnv>;

    template <class _TaskEnv, class _ParentEnv>
    using __environment_type = __mcall_or<__qi<__environment_t>, env<>, _TaskEnv, _ParentEnv>;

    template <class _Promise>
    concept __stoppable_promise = requires(_Promise& __promise) {
      {
        __promise.unhandled_stopped()
      } noexcept -> __std::convertible_to<__std::coroutine_handle<>>;
    };

    ////////////////////////////////////////////////////////////////////////////
    // Awaiting an awaitable that yields a reference
    //
    // A task whose scheduler is not inline awaits `affine(sndr)`, so that the
    // coroutine resumes on the task's scheduler. For an awaitable that is not
    // otherwise a sender, that sender's value completion carries what the
    // awaitable yields, and affine saves it by value while it returns to the
    // scheduler. An awaitable that yields a reference would then yield a copy,
    // where the same awaitable in a task with an inline scheduler, which
    // awaits it directly, yields the reference.
    //
    // So such an awaitable is not passed to affine as it is. Its awaiter is
    // kept in the awaiting coroutine's frame, as it is when it is awaited
    // directly, and affine is given an awaiter that refers to it and yields
    // the address of what it yields. A pointer survives being saved by value,
    // and the awaiter that the task awaits dereferences it.

    // An awaiter that refers to another, and yields the address of what that
    // one yields.
    template <class _Awaiter>
    struct __addressof_awaiter
    {
      _Awaiter* __awaiter_;

      constexpr auto await_ready() const noexcept(noexcept(__awaiter_->await_ready())) -> bool
      {
        return __awaiter_->await_ready() ? true : false;
      }

      template <class _Promise>
      constexpr auto await_suspend(__std::coroutine_handle<_Promise> __coro) const
        noexcept(noexcept(__awaiter_->await_suspend(__coro)))
          -> decltype(__awaiter_->await_suspend(__coro))
      {
        return __awaiter_->await_suspend(__coro);
      }

      constexpr auto await_resume() const noexcept(noexcept(__awaiter_->await_resume()))
      {
        auto&& __result = __awaiter_->await_resume();
        return std::addressof(__result);
      }
    };

    template <class _Awaitable>
    using __addressof_awaiter_t =
      __addressof_awaiter<std::remove_reference_t<__awaiter_of_t<_Awaitable>>>;

    // The awaiter of affine(__addressof_awaiter) in a coroutine with the given
    // promise.
    template <class _Awaitable, class _Promise>
    using __affine_addressof_awaiter_t = decltype(STDEXEC::as_awaitable(
      STDEXEC::affine(__declval<__addressof_awaiter_t<_Awaitable>>()),
      __declval<_Promise&>()));

    // An awaitable that yields a reference, and that is a sender only because
    // it is awaitable.
    template <class _Awaitable, class _Promise>
    concept __awaitable_of_reference =
      (!requires { typename __decay_t<_Awaitable>::sender_concept; })
      && __awaitable<_Awaitable> && std::is_reference_v<__await_result_t<_Awaitable>>
      && requires(__affine_addressof_awaiter_t<_Awaitable, _Promise>& __awaiter) {
           {
             __awaiter.await_resume()
           } -> __std::same_as<std::add_pointer_t<__await_result_t<_Awaitable>>>;
         };

    // What a task whose scheduler is not inline awaits in place of an awaitable
    // that yields a reference. It resumes the coroutine on the task's
    // scheduler, and yields the reference.
    template <class _Awaitable, class _Promise>
    struct __affine_reference_awaiter
    {
      constexpr explicit __affine_reference_awaiter(_Awaitable&& __awaitable, _Promise& __promise)
        : __awaiter_(STDEXEC::__get_awaiter(static_cast<_Awaitable&&>(__awaitable)))
        , __affine_awaiter_(STDEXEC::as_awaitable(STDEXEC::affine(__addressof_awaiter_t<_Awaitable>{
                                                    std::addressof(__awaiter_)}),
                                                  __promise))
      {}

      // __affine_awaiter_ refers to __awaiter_.
      STDEXEC_IMMOVABLE(__affine_reference_awaiter);

      constexpr auto await_ready() noexcept(noexcept(__affine_awaiter_.await_ready())) -> bool
      {
        return __affine_awaiter_.await_ready();
      }

      template <class _Promise2>
      constexpr auto await_suspend(__std::coroutine_handle<_Promise2> __coro)
        noexcept(noexcept(__affine_awaiter_.await_suspend(__coro))) -> decltype(auto)
      {
        return __affine_awaiter_.await_suspend(__coro);
      }

      constexpr auto await_resume() -> __await_result_t<_Awaitable>
      {
        return static_cast<__await_result_t<_Awaitable>>(*__affine_awaiter_.await_resume());
      }

     private:
      // (A reference, if the awaitable is its own awaiter.)
      __awaiter_of_t<_Awaitable>                         __awaiter_;
      __affine_addressof_awaiter_t<_Awaitable, _Promise> __affine_awaiter_;
    };

    template <class _ParentEnv, class _Alloc>
    concept __has_allocator_compatible_with = requires(_ParentEnv const & __parent_env) {
      _Alloc(STDEXEC::get_allocator(__parent_env));
    };

    template <class _ParentEnv, class _Alloc>
    concept __has_compatible_allocator = __has_allocator_compatible_with<_ParentEnv, _Alloc>
                                      || std::default_initializable<_Alloc>;

    template <class _Scheduler, class _ParentEnv>
    concept __same_start_scheduler = requires(_ParentEnv const & __parent_env) {
      { STDEXEC::get_start_scheduler(__parent_env) } -> __decays_to<_Scheduler>;
    };

    template <class _Scheduler, class _ParentEnv>
    concept __sched_constructible_from_sched_and_alloc = requires(_ParentEnv const & __parent_env) {
      _Scheduler(STDEXEC::get_start_scheduler(__parent_env),
                 STDEXEC::get_scheduler_allocator(__parent_env));
    };

    template <class _Scheduler, class _ParentEnv>
    concept __sched_constructible_from_sched = requires(_ParentEnv const & __parent_env) {
      _Scheduler(STDEXEC::get_start_scheduler(__parent_env));
    };

    template <class _Scheduler, class _ParentEnv>
    concept __sched_constructible_from_alloc = requires(_ParentEnv const & __parent_env) {
      _Scheduler(STDEXEC::get_scheduler_allocator(__parent_env));
    };

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _ParentEnv, class _Scheduler>
    concept __has_compatible_scheduler =
      __same_start_scheduler<_Scheduler, _ParentEnv>
      || __sched_constructible_from_sched_and_alloc<_Scheduler, _ParentEnv>
      || __sched_constructible_from_sched<_Scheduler, _ParentEnv>
      || __sched_constructible_from_alloc<_Scheduler, _ParentEnv>
      || __std::default_initializable<_Scheduler>;

    template <class _StopSource, class _StopToken>
    struct __stop_callback_box
    {
      void __register_callback(__ignore, __ignore) noexcept {}
      void __reset_callback() noexcept {}
    };

    template <class _StopSource, __not_same_as<__stop_source_token_t<_StopSource>> _StopToken>
    struct __stop_callback_box<_StopSource, _StopToken>
    {
      using __stop_variant_t  = __variant<_StopSource, __stop_source_token_t<_StopSource>>;
      using __callback_fn_t   = __forward_stop_request<_StopSource>;
      using __stop_callback_t = stop_callback_for_t<_StopToken, __callback_fn_t>;

      template <class _Env>
      void __register_callback(_Env const & __env, __stop_variant_t& __stop)
        noexcept(__nothrow_constructible_from<__stop_callback_t, _StopToken, _StopSource&>)
      {
        static_assert(__std::constructible_from<__stop_callback_t, _StopToken, _StopSource&>);
        static_assert(__same_as<_StopToken, stop_token_of_t<_Env>>);
        __cb_.__construct(get_stop_token(__env), __var::__get<0>(__stop));
      }

      void __reset_callback() noexcept
      {
        __cb_.__destroy();
      }

      __manual_lifetime<__stop_callback_t> __cb_;
    };

    template <class _Env, class _StopSource>
    using __stop_callback_box_t = __stop_callback_box<_StopSource, stop_token_of_t<_Env>>;

    STDEXEC_GLOBAL_CONSTANT struct __throw_error_t
    {
      template <class _Error>
      [[noreturn]]
      void operator()([[maybe_unused]] _Error&& __error) const
      {
        STDEXEC_THROW(static_cast<_Error&&>(__error));
      }
      [[noreturn]]
      void operator()([[maybe_unused]] std::error_code __ec) const
      {
        STDEXEC_THROW(std::system_error(__ec));
      }
      [[noreturn]]
      void operator()([[maybe_unused]] std::exception_ptr __eptr) const
      {
        std::rethrow_exception(__eptr);
      }
    } __throw_error{};

    template <class _TaskEnv, class _Env>
    consteval bool __nothrow_mk_alloc() noexcept
    {
      using __allocator_t = __allocator_type<_TaskEnv>;

      if constexpr (__task::__has_allocator_compatible_with<_Env, __allocator_t>)
      {
        return noexcept(__allocator_t(get_allocator(__declval<_Env const &>())));
      }
      else if constexpr (__std::default_initializable<__allocator_t>)
      {
        return noexcept(__allocator_t());
      }
      else
      {
        return false;
      }
    }

    template <class _TaskEnv, class _Env>
    [[nodiscard]]
    auto __mk_alloc(_Env const & __env) noexcept(__nothrow_mk_alloc<_TaskEnv, _Env>())
      -> __allocator_type<_TaskEnv>
    {
      using __allocator_t = __allocator_type<_TaskEnv>;

      if constexpr (__task::__has_allocator_compatible_with<_Env, __allocator_t>)
      {
        return __allocator_t(get_allocator(__env));
      }
      else if constexpr (__std::default_initializable<__allocator_t>)
      {
        return __allocator_t();
      }
      else
      {
        static_assert(__task::__has_compatible_allocator<_Env, __allocator_t>,
                      "Unable to construct the task's allocator. No suitable constructor found.");
        __std::unreachable();
      }
    }

    template <class _TaskEnv, class _Env>
    consteval bool __nothrow_mk_sched() noexcept
    {
      using __start_scheduler_t = __start_scheduler_type<_TaskEnv>;

      if constexpr (__task::__same_start_scheduler<__start_scheduler_t, _Env>)
      {
        return noexcept(STDEXEC::get_start_scheduler(__declval<_Env const &>()));
      }
      else if constexpr (__task::__sched_constructible_from_sched_and_alloc<__start_scheduler_t,
                                                                            _Env>)
      {
        return noexcept(
          __start_scheduler_t(STDEXEC::get_start_scheduler(__declval<_Env const &>()),
                              STDEXEC::get_scheduler_allocator(__declval<_Env const &>())));
      }
      else if constexpr (__task::__sched_constructible_from_sched<__start_scheduler_t, _Env>)
      {
        return noexcept(
          __start_scheduler_t(STDEXEC::get_start_scheduler(__declval<_Env const &>())));
      }
      else if constexpr (__task::__sched_constructible_from_alloc<__start_scheduler_t, _Env>)
      {
        return noexcept(
          __start_scheduler_t(STDEXEC::get_scheduler_allocator(__declval<_Env const &>())));
      }
      else if constexpr (__std::default_initializable<__start_scheduler_t>)
      {
        return noexcept(__start_scheduler_t());
      }
      else
      {
        return false;
      }
    }

    template <class _TaskEnv, class _Env>
    [[nodiscard]]
    auto __mk_sched(_Env const & __env) noexcept(__nothrow_mk_sched<_TaskEnv, _Env>())
      -> __start_scheduler_type<_TaskEnv>
    {
      using __start_scheduler_t = __start_scheduler_type<_TaskEnv>;

      if constexpr (__task::__same_start_scheduler<__start_scheduler_t, _Env>)
      {
        return STDEXEC::get_start_scheduler(__env);
      }
      else if constexpr (__task::__sched_constructible_from_sched_and_alloc<__start_scheduler_t,
                                                                            _Env>)
      {
        return __start_scheduler_t(STDEXEC::get_start_scheduler(__env),
                                   STDEXEC::get_scheduler_allocator(__env));
      }
      else if constexpr (__task::__sched_constructible_from_sched<__start_scheduler_t, _Env>)
      {
        return __start_scheduler_t(STDEXEC::get_start_scheduler(__env));
      }
      else if constexpr (__task::__sched_constructible_from_alloc<__start_scheduler_t, _Env>)
      {
        return __start_scheduler_t(STDEXEC::get_scheduler_allocator(__env));
      }
      else if constexpr (__std::default_initializable<__start_scheduler_t>)
      {
        return __start_scheduler_t();
      }
      else
      {
        static_assert(__task::__has_compatible_scheduler<_Env, __start_scheduler_t>,
                      "Unable to construct the task's start scheduler. No suitable constructor "
                      "found.");
        __std::unreachable();
      }
    }

    template <class _TaskEnv, class _Env>
    consteval bool __nothrow_mk_own_env() noexcept
    {
      using __own_env_t = __environment_type<_TaskEnv, _Env>;
      if constexpr (__std::constructible_from<__own_env_t, _Env const &>)
      {
        return noexcept(__own_env_t(__declval<_Env const &>()));
      }
      else if constexpr (__std::default_initializable<__own_env_t>)
      {
        return noexcept(__own_env_t());
      }
      else
      {
        return false;
      }
    }

    template <class _TaskEnv, class _Env>
    [[nodiscard]]
    auto __mk_own_env(_Env const & __env) noexcept(__nothrow_mk_own_env<_TaskEnv, _Env>())
      -> __environment_type<_TaskEnv, _Env>
    {
      using __own_env_t = __environment_type<_TaskEnv, _Env>;
      if constexpr (__std::constructible_from<__own_env_t, _Env const &>)
      {
        return __own_env_t(__env);
      }
      else
      {
        return __own_env_t{};
      }
    }

    template <class _TaskEnv, class _Env>
    consteval bool __nothrow_mk_env() noexcept
    {
      if constexpr (__std::constructible_from<_TaskEnv, __environment_type<_TaskEnv, _Env> const &>)
      {
        return noexcept(_TaskEnv(__declval<__environment_type<_TaskEnv, _Env> const &>()));
      }
      else if constexpr (__std::constructible_from<_TaskEnv, _Env const &>)
      {
        return noexcept(_TaskEnv(__declval<_Env const &>()));
      }
      else if constexpr (__std::default_initializable<_TaskEnv>)
      {
        return noexcept(_TaskEnv());
      }
      else
      {
        return false;
      }
    }

    template <class _TaskEnv, class _Env>
    [[nodiscard]]
    auto __mk_env(_Env const & __env, __environment_type<_TaskEnv, _Env> const & __own_env)
      noexcept(__nothrow_mk_env<_TaskEnv, _Env>()) -> _TaskEnv
    {
      if constexpr (__std::constructible_from<_TaskEnv, __environment_type<_TaskEnv, _Env> const &>)
      {
        return _TaskEnv(__own_env);
      }
      else if constexpr (__std::constructible_from<_TaskEnv, _Env const &>)
      {
        return _TaskEnv(__env);
      }
      else
      {
        return _TaskEnv{};
      }
    }

    template <class _TaskEnv, class _Env>
    consteval bool __nothrow_stop_source_constructible() noexcept
    {
      using __stop_source_t = __stop_source_type<_TaskEnv>;
      using __stop_token_t  = __stop_token_type<_TaskEnv>;
      if constexpr (__not_same_as<__stop_token_t, stop_token_of_t<_Env>>)
      {
        return noexcept(__stop_source_t());
      }
      else
      {
        return noexcept(__stop_token_t(STDEXEC::get_stop_token(__declval<_Env const &>())));
      }
    }

    ////////////////////////////////////////////////////////////////////////////
    // Starting a task whose scheduler is not the one it was started on
    //
    // A task's scheduler is made from the start scheduler of the environment
    // it is connected in, if it can be. The task is then started on its
    // scheduler already, because that environment says where it is started.
    //
    // Otherwise the scheduler is made from an allocator, or from nothing, and
    // is unrelated to where the task is started. The coroutine must not be
    // resumed there: the environment that the task gives to the senders it
    // awaits says that they are started on the task's scheduler. So the task
    // first schedules on its scheduler, and resumes the coroutine from there.
    //
    // (A scheduler that completes where it is started, like inline_scheduler,
    // needs no such step.)
    template <class _Scheduler, class _ParentEnv>
    concept __starts_on_own_scheduler =
      !__same_start_scheduler<_Scheduler, _ParentEnv>
      && !__sched_constructible_from_sched_and_alloc<_Scheduler, _ParentEnv>
      && !__sched_constructible_from_sched<_Scheduler, _ParentEnv>
      && !__completes_where_it_starts<set_value_t, env_of_t<schedule_result_t<_Scheduler>>, env<>>;

    // Resumes a coroutine when the schedule operation completes.
    struct __resume_receiver
    {
      using receiver_concept = receiver_tag;

      void set_value() noexcept
      {
        STDEXEC::__coroutine_resume_nothrow(__coro_);
      }

      __std::coroutine_handle<> __coro_;
    };

    // Starts a task's coroutine: by resuming it, or by scheduling on the task's
    // scheduler first (see above).
    template <class _Scheduler, class _ParentEnv>
    struct __starter
    {
      static constexpr bool __schedules = false;

      constexpr explicit __starter(_Scheduler const &, __std::coroutine_handle<>) noexcept {}

      static constexpr void __schedule() noexcept {}
    };

    template <class _Scheduler, class _ParentEnv>
      requires __starts_on_own_scheduler<_Scheduler, _ParentEnv>
    struct __starter<_Scheduler, _ParentEnv>
    {
      // The receiver has no way to report that the task could not get to its
      // scheduler. (Awaiting any sender in the task requires as much of the
      // scheduler: see affine.)
      static_assert(__infallible_scheduler<_Scheduler, env<>>,
                    "A task that is not started on its scheduler schedules on it before it "
                    "resumes its coroutine, so the scheduler's schedule sender must complete "
                    "with set_value() only.");

      using __opstate_t =
        connect_result_t<schedule_result_t<_Scheduler const &>, __resume_receiver>;

      static constexpr bool __schedules = true;

      constexpr explicit __starter(_Scheduler const & __sch, __std::coroutine_handle<> __coro)
        noexcept(__nothrow_callable<schedule_t, _Scheduler const &>
                 && __nothrow_connectable<schedule_result_t<_Scheduler const &>, __resume_receiver>)
        : __opstate_(STDEXEC::connect(STDEXEC::schedule(__sch), __resume_receiver{__coro}))
      {}

      constexpr void __schedule() noexcept
      {
        STDEXEC::start(__opstate_);
      }

      __opstate_t __opstate_;
    };

    template <class _TaskEnv, class _Env>
    using __starter_t = __starter<__start_scheduler_type<_TaskEnv>, __decay_t<_Env>>;

    ////////////////////////////////////////////////////////////////////////////
    // Where a task completes
    //
    // A task completes on its scheduler: its coroutine starts there (see
    // above) and returns there after each sender it awaits. Whether that is
    // where the task was started depends on the scheduler.
    //
    // It is, if the task's scheduler is the start scheduler of the environment
    // the task is connected in. That is known in two cases only: the scheduler
    // is a copy of that start scheduler, or it is a task_scheduler made from
    // it, which wraps it. A scheduler of some other type that can be
    // constructed from the start scheduler may schedule anywhere, so it is not
    // trusted. Nor is a scheduler that completes inline, like
    // inline_scheduler: a task with one completes wherever the last sender it
    // awaited did.
    template <class _Scheduler, class _ParentEnv>
    concept __completes_on_start_scheduler =
      (__same_start_scheduler<_Scheduler, _ParentEnv>
       || (__same_as<_Scheduler, task_scheduler>
           && (__sched_constructible_from_sched_and_alloc<_Scheduler, _ParentEnv>
               || __sched_constructible_from_sched<_Scheduler, _ParentEnv>) ))
      && !__completes_inline<set_value_t, env_of_t<schedule_result_t<_Scheduler>>, _ParentEnv>;

    // Finishes an awaited task: by resuming the coroutine that awaits it, or,
    // if that coroutine asked to be resumed where it was suspended and the
    // task does not complete there, by scheduling on that coroutine's start
    // scheduler first.
    struct __resumes_awaiting_coroutine
    {
      static constexpr bool __schedules = false;

      constexpr explicit __resumes_awaiting_coroutine(__ignore) noexcept {}
    };

    template <class _ParentScheduler>
    struct __schedules_awaiting_coroutine
    {
      // The receiver has no way to report that the awaiting coroutine could not
      // be resumed on its scheduler. (affine requires as much.)
      static_assert(__infallible_scheduler<_ParentScheduler, env<>>,
                    "A coroutine that awaits affine(task) is resumed on its start scheduler, so "
                    "that scheduler's schedule sender must complete with set_value() only.");

      using __next_fn_t = auto(void*) noexcept -> __std::coroutine_handle<>;

      struct __receiver
      {
        using receiver_concept = receiver_tag;

        void set_value() noexcept
        {
          STDEXEC::__coroutine_resume_nothrow(__self_->__next_(__self_->__arg_));
        }

        __schedules_awaiting_coroutine* __self_;
      };

      using __opstate_t = connect_result_t<schedule_result_t<_ParentScheduler>, __receiver>;

      static constexpr bool __schedules = true;

      template <class _ParentEnv>
      constexpr explicit __schedules_awaiting_coroutine(_ParentEnv const & __parent_env)
        noexcept(__nothrow_callable<schedule_t, _ParentScheduler>
                 && __nothrow_connectable<schedule_result_t<_ParentScheduler>, __receiver>)
        : __opstate_(STDEXEC::connect(STDEXEC::schedule(STDEXEC::get_start_scheduler(__parent_env)),
                                      __receiver{this}))
      {}

      STDEXEC_IMMOVABLE(__schedules_awaiting_coroutine);

      // Schedules on the awaiting coroutine's scheduler. From there, calls
      // __next(__arg) and resumes the coroutine it returns.
      auto __finish(__next_fn_t* __next, void* __arg) noexcept -> __std::coroutine_handle<>
      {
        __next_ = __next;
        __arg_  = __arg;
        STDEXEC::start(__opstate_);
        return __std::noop_coroutine();
      }

      __next_fn_t* __next_ = nullptr;
      void*        __arg_  = nullptr;
      __opstate_t  __opstate_;
    };

    template <class _ParentEnv>
    using __parent_scheduler_t =
      __decay_t<__call_result_t<get_start_scheduler_t, _ParentEnv const &>>;

    template <class _TaskEnv, class _ParentEnv, bool _Affine>
    using __finisher_t = __if_c<
      !_Affine || __completes_on_start_scheduler<__start_scheduler_type<_TaskEnv>, _ParentEnv>,
      __mconst<__resumes_awaiting_coroutine>,
      __q1<__schedules_awaiting_coroutine>>::template __f<__mcall_or<__qi<__parent_scheduler_t>,
                                                                     __not_a_scheduler<>,
                                                                     _ParentEnv>>;

    template <class _TaskEnv, class _Env>
    consteval bool __nothrow_opstate_constructible() noexcept
    {
      using __env_t = __decay_t<_Env>;
      return __nothrow_mk_alloc<_TaskEnv, __env_t>() && __nothrow_mk_sched<_TaskEnv, __env_t>()
          && __nothrow_mk_env<_TaskEnv, __env_t>()
          && __nothrow_stop_source_constructible<_TaskEnv, __env_t>();
    }

    template <class _TaskEnv, class _Env>
    consteval bool __nothrow_connectable() noexcept
    {
      using __env_t     = __decay_t<_Env>;
      using __box_env_t = __environment_type<_TaskEnv, _Env>;
      using __mk_env_t  = __environment_type<_TaskEnv, __env_t>;
      return __nothrow_mk_own_env<_TaskEnv, __env_t>()
          && (__same_as<__box_env_t, __mk_env_t>
              || __nothrow_constructible_from<__box_env_t, __mk_env_t>)
          && __nothrow_opstate_constructible<_TaskEnv, __env_t>()
          && __nothrow_constructible_from<__starter_t<_TaskEnv, _Env>,
                                          __start_scheduler_type<_TaskEnv> const &,
                                          __std::coroutine_handle<>>;
    }
  }  // namespace __task

  //////////////////////////////////////////////////////////////////////////////
  // STDEXEC::task
  template <class _Ty /* = void */, class _TaskEnv /* = env<> */>
  class [[nodiscard]] task
  {
    struct __promise;
    struct __affine_sender;
    template <class _ParentPromise, bool _Affine>
    struct __awaiter;
    template <class _Receiver>
    struct __opstate;

   public:
    using sender_concept       = sender_tag;
    using promise_type         = __promise;
    using allocator_type       = __task::__allocator_type<_TaskEnv>;
    using start_scheduler_type = __task::__start_scheduler_type<_TaskEnv>;
    using stop_source_type     = __task::__stop_source_type<_TaskEnv>;
    using stop_token_type      = __task::__stop_source_token_t<stop_source_type>;
    using error_types          = __task::__error_types<_TaskEnv>;

    constexpr task(task&& __that) noexcept
      : __coro_(std::exchange(__that.__coro_, {}))
    {}

    constexpr ~task()
    {
      if (__coro_)
        STDEXEC::__coroutine_destroy_nothrow(__coro_);
    }

    [[nodiscard]]
    constexpr auto get_env() const noexcept
    {
      return __attrs{};
    }

    template <class _Self, class _Env>
    static consteval auto get_completion_signatures()
    {
      if constexpr (!__task::__has_compatible_allocator<_Env, allocator_type>)
      {
        return __throw_compile_time_error<
          _WHAT_(_THE_CURRENT_ENVIRONMENT_IS_INCOMPATIBLE_WITH_THE_TASK_ENVIRONMENT_),
          _WHY_(_THE_ALLOCATOR_IN_THE_ENVIRONMENT_IS_INCOMPATIBLE_WITH_THE_TASK_ALLOCATOR_),
          _WITH_ALLOCATOR_(allocator_type),
          _WITH_ENVIRONMENT_(_Env)>();
      }
      else if constexpr (!__task::__has_compatible_scheduler<_Env, start_scheduler_type>)
      {
        return __throw_compile_time_error<
          _WHAT_(_THE_CURRENT_ENVIRONMENT_IS_INCOMPATIBLE_WITH_THE_TASK_ENVIRONMENT_),
          _WHY_(
            _THE_START_SCHEDULER_IN_THE_ENVIRONMENT_IS_INCOMPATIBLE_WITH_THE_TASK_START_SCHEDULER_),
          _WITH_SCHEDULER_(start_scheduler_type),
          _WITH_ENVIRONMENT_(_Env)>();
      }
      else if constexpr (__nothrow_callback_registration<_Env>)
      {
        return __concat_completion_signatures_t<
          completion_signatures<__single_value_sig_t<_Ty>, set_stopped_t()>,
          error_types>{};
      }
      else
      {
        // Registering the stop callback with the environment's stop token can
        // throw. The operation state's start() reports that to the receiver as
        // a std::exception_ptr, whatever the task's error_types are.
        return __concat_completion_signatures_t<
          completion_signatures<__single_value_sig_t<_Ty>, set_stopped_t()>,
          error_types,
          completion_signatures<set_error_t(std::exception_ptr)>>{};
      }
    }

    // This transforms a task into an __awaiter that can perform symmetric transfer when
    // co_awaited. The awaiting coroutine is resumed where the task completes: on the task's
    // scheduler.
    template <class _ParentPromise>
    [[nodiscard]]
    constexpr auto
    as_awaitable(_ParentPromise& __parent) && noexcept(__nothrow_awaitable<_ParentPromise, false>)
      -> __awaiter<_ParentPromise, false>
    {
      return static_cast<task&&>(*this).template __as_awaitable<false>(__parent);
    }

    // affine(task) is task.affine() unless the task is known to complete where it starts
    // (see __attrs). The sender it returns completes on the start scheduler of the
    // environment it is connected in. A coroutine that awaits it still starts the task by
    // symmetric transfer, and is resumed on its own start scheduler when the task completes.
    [[nodiscard]]
    constexpr auto affine() && noexcept -> __affine_sender
    {
      return __affine_sender{static_cast<task&&>(*this)};
    }

    // Connecting a task to a receiver, like co_awaiting it, requires the
    // receiver's environment to be compatible with the task's configuration
    // (allocator, start scheduler, stop token, ...). Unlike co_awaiting a task
    // — which reports errors by throwing them as exceptions at the await point
    // — connecting a task to a receiver delivers the task's errors with their
    // declared types directly to the receiver, rather than always delivering
    // them as std::exception_ptr. (The completion signatures advertised by
    // get_completion_signatures above describe exactly what the operation state
    // returned from this member delivers.)
    template <class _Receiver>
    [[nodiscard]]
    constexpr auto connect(_Receiver __rcvr) && noexcept(
      __task::__nothrow_connectable<_TaskEnv, env_of_t<_Receiver>>()
      && __nothrow_move_constructible<_Receiver>) -> __opstate<_Receiver>
    {
      static_assert(__task::__has_compatible_allocator<env_of_t<_Receiver>, allocator_type>,
                    "Cannot connect task to receiver: the allocator in the receiver's environment "
                    "is incompatible with the task's allocator.");
      static_assert(__task::__has_compatible_scheduler<env_of_t<_Receiver>, start_scheduler_type>,
                    "Cannot connect task to receiver: the start scheduler in the receiver's "
                    "environment is incompatible with the task's scheduler.");
      return __opstate<_Receiver>(static_cast<task&&>(*this), static_cast<_Receiver&&>(__rcvr));
    }

   private:
    template <class _ParentPromise, bool _Affine>
    using __finisher_t = __task::__finisher_t<_TaskEnv, env_of_t<_ParentPromise>, _Affine>;

    template <class _ParentPromise, bool _Affine>
    static constexpr bool __nothrow_awaitable =
      __task::__nothrow_connectable<_TaskEnv, env_of_t<_ParentPromise>>()
      && __nothrow_constructible_from<__finisher_t<_ParentPromise, _Affine>,
                                      env_of_t<_ParentPromise>>;

    template <bool _Affine, class _ParentPromise>
    [[nodiscard]]
    constexpr auto __as_awaitable(_ParentPromise& __parent) && noexcept(
      __nothrow_awaitable<_ParentPromise, _Affine>) -> __awaiter<_ParentPromise, _Affine>
    {
      static_assert(__task::__stoppable_promise<_ParentPromise>,
                    "Cannot await task from this coroutine: the promise type of the parent "
                    "coroutine does not implement unhandled_stopped().");
      static_assert(__task::__has_compatible_allocator<env_of_t<_ParentPromise&>, allocator_type>,
                    "Cannot await task from this coroutine: the allocator in the parent "
                    "coroutine's environment is incompatible with the task's allocator.");
      static_assert(
        __task::__has_compatible_scheduler<env_of_t<_ParentPromise&>, start_scheduler_type>,
        "Cannot await task from this coroutine: the start scheduler in the parent "
        "coroutine's environment is incompatible with the task's scheduler.");
      return __awaiter<_ParentPromise, _Affine>(static_cast<task&&>(*this), __parent);
    }

    using __on_stopped_t   = __forward_stop_request<stop_source_type>;
    using __stop_variant_t = __variant<stop_source_type, stop_token_type>;

    template <class _Env>
    using __stop_callback_box_t = __task::__stop_callback_box_t<_Env, stop_source_type>;

    template <class _Env>
    static constexpr bool __nothrow_callback_registration = noexcept(
      __declval<__stop_callback_box_t<_Env>&>()
        .__register_callback(__declval<_Env&>(), __declval<__stop_variant_t&>()));

    using __error_variant_t = __error_types_t<error_types, __q<__variant>, __q1<__decay_t>>;

    struct __awaiter_base : private allocator_type
    {
      template <class _ParentEnv, class _OwnEnv>
      constexpr explicit __awaiter_base(task&&             __task,
                                        _ParentEnv const & __parent_env,
                                        _OwnEnv const &    __own_env)
        noexcept(__task::__nothrow_opstate_constructible<_TaskEnv, _ParentEnv>())
        : allocator_type(__task::__mk_alloc<_TaskEnv>(__parent_env))
        , __sch_(__task::__mk_sched<_TaskEnv>(__parent_env))
        , __env_(__task::__mk_env<_TaskEnv>(__parent_env, __own_env))
        , __task_(static_cast<task&&>(__task))
      {
        auto& __promise = __task_.__coro_.promise();
        // Set the promise's state pointer to this operation state, so it can
        // call back into it when the coroutine completes or is stopped.
        __promise.__state_ = this;

        // Initialize the promise's stop source if translation is needed between
        // the receiver's stop token and the task's stop token:
        if constexpr (__not_same_as<stop_token_type, stop_token_of_t<_ParentEnv>>)
        {
          __promise.__stop_.template emplace<0>();
        }
        else
        {
          __promise.__stop_.template emplace<1>(get_stop_token(__parent_env));
        }
      }

      STDEXEC_IMMOVABLE(__awaiter_base);

      [[nodiscard]]
      virtual auto __completed() noexcept -> __std::coroutine_handle<> = 0;
      [[nodiscard]]
      virtual auto __canceled() noexcept -> __std::coroutine_handle<> = 0;

      [[nodiscard]]
      constexpr auto __get_allocator() const noexcept -> allocator_type const &
      {
        return static_cast<allocator_type const &>(*this);
      }

      constexpr auto __handle() const noexcept -> __std::coroutine_handle<promise_type>
      {
        return __task_.__coro_;
      }

      start_scheduler_type __sch_;
      _TaskEnv             __env_;
      task                 __task_;
      __error_variant_t    __errors_{__no_init};
      bool                 __stopped_{};
    };

    template <class _ParentEnv>
    struct __own_env_box
    {
      using __own_env_t = __task::__environment_type<_TaskEnv, _ParentEnv>;
      __own_env_t __own_env_;
    };

    // _Affine says that the awaiting coroutine is to be resumed where it was
    // suspended: on its start scheduler. (It awaited affine(task).)
    template <class _ParentPromise, bool _Affine>
    struct STDEXEC_ATTRIBUTE(empty_bases) __awaiter final
      : __own_env_box<env_of_t<_ParentPromise>>
      , __awaiter_base
      , __stop_callback_box_t<env_of_t<_ParentPromise>>
      , __task::__starter_t<_TaskEnv, env_of_t<_ParentPromise>>
      , __finisher_t<_ParentPromise, _Affine>
    {
      using __finisher = __finisher_t<_ParentPromise, _Affine>;

      constexpr explicit __awaiter(task&& __task, _ParentPromise& __parent)
        noexcept(__nothrow_awaitable<_ParentPromise, _Affine>)
        : __awaiter::__own_env_box{__task::__mk_own_env<_TaskEnv>(STDEXEC::get_env(__parent))}
        , __awaiter_base(static_cast<task&&>(__task), STDEXEC::get_env(__parent), this->__own_env_)
        , __awaiter::__starter(this->__sch_, this->__handle())
        , __finisher(STDEXEC::get_env(__parent))
        , __continuation_(__std::coroutine_handle<_ParentPromise>::from_promise(__parent))
      {}

      static constexpr auto await_ready() noexcept -> bool
      {
        return false;
      }

      constexpr auto await_suspend(__std::coroutine_handle<_ParentPromise> __continuation)
        noexcept(__nothrow_callback_registration<env_of_t<_ParentPromise>>)
          -> __std::coroutine_handle<>
      {
        STDEXEC_ASSERT(__continuation == this->__continuation_);
        auto& __task_promise    = this->__handle().promise();
        __task_promise.__state_ = this;
        // If the following throws, the coroutine is immediately resumed and the
        // exception is rethrown at the suspension point.
        this->__register_callback(STDEXEC::get_env(__continuation.promise()),
                                  __task_promise.__stop_);
        if constexpr (__awaiter::__starter::__schedules)
        {
          // The task is not being started on its scheduler. Its coroutine is
          // resumed when the schedule operation completes.
          this->__schedule();
          return __std::noop_coroutine();
        }
        else
        {
          return this->__handle();
        }
      }

      constexpr auto await_resume() -> _Ty
      {
        // Destroy the coroutine after moving the result/error out of it
        auto __task = std::move(this->__task_);
        if (!this->__errors_.__is_valueless())
        {
          __visit(__task::__throw_error, std::move(this->__errors_));
          __std::unreachable();
        }
        using __rvalue_ref_t = std::add_rvalue_reference_t<_Ty>;
        return static_cast<__rvalue_ref_t>(__task.__coro_.promise().__result());
      }

      [[nodiscard]]
      auto __completed() noexcept -> __std::coroutine_handle<> final
      {
        if (this->__stopped_)
        {
          return STDEXEC::__coroutine_unhandled_stopped(this->__handle());
        }
        this->__reset_callback();
        if constexpr (__finisher::__schedules)
        {
          // The task did not complete on the awaiting coroutine's scheduler.
          return this->__finish([](void* __self) noexcept -> __std::coroutine_handle<>
                                { return static_cast<__awaiter*>(__self)->__continuation_; },
                                this);
        }
        else
        {
          return this->__continuation_;
        }
      }

      [[nodiscard]]
      auto __canceled() noexcept -> __std::coroutine_handle<> final
      {
        this->__reset_callback();
        auto const __coro = std::exchange(this->__task_.__coro_, {});
        STDEXEC::__coroutine_destroy_nothrow(__coro);
        if constexpr (__finisher::__schedules)
        {
          // The awaiting coroutine handles the stopped completion on its
          // scheduler too.
          return this->__finish(
            [](void* __self) noexcept -> __std::coroutine_handle<>
            {
              return static_cast<__awaiter*>(__self)->__continuation_.promise().unhandled_stopped();
            },
            this);
        }
        else
        {
          return this->__continuation_.promise().unhandled_stopped();
        }
      }

      __std::coroutine_handle<_ParentPromise> __continuation_;
    };

    // The operation state produced by connecting a task to a receiver. Like
    // __awaiter, it drives the task's coroutine to completion; unlike
    // __awaiter, it has no parent coroutine to symmetrically transfer control
    // back to, so instead it completes the receiver directly. Because the
    // task's errors are stored (typed) in the error variant below, they can be
    // delivered to the receiver with their declared types instead of being
    // converted to exceptions and caught as std::exception_ptr.
    template <class _Receiver>
    struct STDEXEC_ATTRIBUTE(empty_bases) __opstate final
      : __own_env_box<env_of_t<_Receiver>>
      , __awaiter_base
      , __stop_callback_box_t<env_of_t<_Receiver>>
      , __task::__starter_t<_TaskEnv, env_of_t<_Receiver>>
    {
      constexpr explicit __opstate(task&& __task, _Receiver&& __rcvr)
        noexcept(__task::__nothrow_connectable<_TaskEnv, env_of_t<_Receiver>>()
                 && __nothrow_move_constructible<_Receiver>)
        : __opstate::__own_env_box{__task::__mk_own_env<_TaskEnv>(STDEXEC::get_env(__rcvr))}
        , __awaiter_base(static_cast<task&&>(__task), STDEXEC::get_env(__rcvr), this->__own_env_)
        , __opstate::__starter(this->__sch_, this->__handle())
        , __rcvr_(static_cast<_Receiver&&>(__rcvr))
      {}

      STDEXEC_IMMOVABLE(__opstate);

      void start() & noexcept
      {
        // Register a stop callback that forwards stop requests from the
        // receiver's stop token to the task's stop source, then start the
        // task's coroutine.
        auto& __task_promise    = this->__handle().promise();
        __task_promise.__state_ = this;
        STDEXEC_TRY
        {
          this->__register_callback(STDEXEC::get_env(__rcvr_), __task_promise.__stop_);
          if constexpr (__opstate::__starter::__schedules)
          {
            // The task is not being started on its scheduler. Its coroutine is
            // resumed when the schedule operation completes.
            this->__schedule();
          }
          else
          {
            STDEXEC::__coroutine_resume_nothrow(this->__handle());
          }
        }
        STDEXEC_CATCH_ALL
        {
          if constexpr (__nothrow_callback_registration<env_of_t<_Receiver>>)
          {
            __std::unreachable();
          }
          else
          {
            // The stop callback is not known to construct without throwing, so
            // it may throw. In that case the task's coroutine never starts:
            // destroy it and report the failure to the receiver as an
            // exception.
            auto const __coro = std::exchange(this->__task_.__coro_, {});
            STDEXEC::__coroutine_destroy_nothrow(__coro);
            STDEXEC::set_error(static_cast<_Receiver&&>(__rcvr_), std::current_exception());
          }
        }
      }

      [[nodiscard]]
      auto __completed() noexcept -> __std::coroutine_handle<> final
      {
        // Destroy the stop callback before completing the receiver:
        this->__reset_callback();
        if (this->__stopped_)
        {
          // The task completed with with_stopped: destroy the coroutine and
          // report the stopped completion.
          auto const __coro = std::exchange(this->__task_.__coro_, {});
          STDEXEC::__coroutine_destroy_nothrow(__coro);
          STDEXEC::set_stopped(static_cast<_Receiver&&>(__rcvr_));
        }
        else if (!this->__errors_.__is_valueless())
        {
          // The task completed with an error. Destroy the coroutine and deliver
          // the error with its declared type -- not as an std::exception_ptr:
          auto const __coro = std::exchange(this->__task_.__coro_, {});
          STDEXEC::__coroutine_destroy_nothrow(__coro);
          __visit(STDEXEC::set_error,
                  std::move(this->__errors_),
                  static_cast<_Receiver&&>(__rcvr_));
        }
        else
        {
          // The task completed successfully. Move/copy the result out of the
          // coroutine before destroying it:
          auto const __coro = std::exchange(this->__task_.__coro_, {});

          if constexpr (std::is_void_v<_Ty>)
          {
            __coro.promise().__result();
            STDEXEC::__coroutine_destroy_nothrow(__coro);
            STDEXEC::set_value(static_cast<_Receiver&&>(__rcvr_));
          }
          else
          {
            // NOTE: _Ty could be a reference type here:
            _Ty __value = static_cast<_Ty&&>(__coro.promise().__result());
            STDEXEC::__coroutine_destroy_nothrow(__coro);
            STDEXEC::set_value(static_cast<_Receiver&&>(__rcvr_), static_cast<_Ty&&>(__value));
          }
        }
        return __std::noop_coroutine();
      }

      [[nodiscard]]
      auto __canceled() noexcept -> __std::coroutine_handle<> final
      {
        // The task was stopped while awaiting a child operation. Destroy the
        // coroutine and report the stopped completion to the receiver.
        this->__reset_callback();
        auto const __coro = std::exchange(this->__task_.__coro_, {});
        STDEXEC::__coroutine_destroy_nothrow(__coro);
        STDEXEC::set_stopped(static_cast<_Receiver&&>(__rcvr_));
        return __std::noop_coroutine();
      }

      _Receiver __rcvr_;
    };

    // A task completes where it starts if its scheduler is known to be the start scheduler
    // of the environment it is connected in (see __task::__completes_on_start_scheduler).
    // Nothing is known about any other task, or without an environment.
    struct __attrs
    {
      template <class _Tag, class... _OtherEnv>
      [[nodiscard]]
      constexpr auto query(__get_completion_behavior_t<_Tag>, _OtherEnv&&...) const noexcept
      {
        if constexpr ((__task::__completes_on_start_scheduler<start_scheduler_type,
                                                              __decay_t<_OtherEnv>>
                       && ... && (sizeof...(_OtherEnv) == 1)))
        {
          return __completion_behavior::__asynchronous_affine
               | __completion_behavior::__inline_completion;
        }
        else
        {
          return __completion_behavior::__unknown;
        }
      }
    };

    // The attributes of task.affine(): it completes where it starts.
    struct __affine_attrs
    {
      template <class _Tag, class... _OtherEnv>
      [[nodiscard]]
      constexpr auto query(__get_completion_behavior_t<_Tag>, _OtherEnv&&...) const noexcept
      {
        return __completion_behavior::__asynchronous_affine
             | __completion_behavior::__inline_completion;
      }
    };

    // The sender that task.affine() returns.
    struct __affine_sender
    {
      using sender_concept = sender_tag;

      // What the sender is when it is connected to a receiver: the task, and then a move to
      // the start scheduler of the receiver's environment.
      template <class _Env>
      using __lowered_t = decltype(STDEXEC::__finally_(__declval<task>(),
                                                       unstoppable(schedule(get_start_scheduler(
                                                         __declval<_Env const &>())))));

      template <class _Env>
      static constexpr bool __has_infallible_start_scheduler =
        __infallible_scheduler<__call_result_t<get_start_scheduler_t, _Env const &>,
                               __unstoppable_env_t<_Env>>;

      template <class _Self, class _Env>
        requires __has_infallible_start_scheduler<_Env>
      static consteval auto get_completion_signatures()
      {
        return STDEXEC::get_completion_signatures<__lowered_t<_Env>, _Env>();
      }

      template <class _Receiver>
        requires __has_infallible_start_scheduler<env_of_t<_Receiver>>
      [[nodiscard]]
      constexpr auto connect(_Receiver __rcvr) &&  //
        -> connect_result_t<__lowered_t<env_of_t<_Receiver>>, _Receiver>
      {
        auto __sch = get_start_scheduler(STDEXEC::get_env(__rcvr));
        return STDEXEC::connect(STDEXEC::__finally_(static_cast<task&&>(__task_),
                                                    unstoppable(schedule(std::move(__sch)))),
                                static_cast<_Receiver&&>(__rcvr));
      }

      template <class _ParentPromise>
      [[nodiscard]]
      constexpr auto
      as_awaitable(_ParentPromise& __parent) && noexcept(__nothrow_awaitable<_ParentPromise, true>)
        -> __awaiter<_ParentPromise, true>
      {
        return static_cast<task&&>(__task_).template __as_awaitable<true>(__parent);
      }

      [[nodiscard]]
      constexpr auto get_env() const noexcept -> __affine_attrs
      {
        return {};
      }

      task __task_;
    };

    constexpr explicit task(__std::coroutine_handle<promise_type> __coro) noexcept
      : __coro_(std::move(__coro))
    {}

    __std::coroutine_handle<promise_type> __coro_;
  };

  //////////////////////////////////////////////////////////////////////////////
  // task<T,E>::promise_type
  template <class _Ty, class _TaskEnv>
  struct STDEXEC_ATTRIBUTE(empty_bases) task<_Ty, _TaskEnv>::__promise
    : __task::__promise_base<__promise, _Ty>
  {
   private:
    struct __env;
    struct __completed_awaiter;

   public:
    __promise() noexcept = default;

    [[nodiscard]]
    auto get_return_object() noexcept -> task
    {
      return task(__std::coroutine_handle<__promise>::from_promise(*this));
    }

    static constexpr auto initial_suspend() noexcept -> __std::suspend_always
    {
      return {};
    }

    auto final_suspend() noexcept -> __completed_awaiter
    {
      return __completed_awaiter{};
    }

    void unhandled_exception() noexcept
    {
      if constexpr (!__mapply<__mcontains<std::exception_ptr>, __error_variant_t>::value)
      {
        STDEXEC::__die("A task threw an exception but does not have std::exception_ptr in its "
                       "error_types. Either add std::exception_ptr to the task's error_types or "
                       "ensure that all code called by the task is noexcept.");
      }
      else
      {
        __state_->__errors_.template emplace<std::exception_ptr>(std::current_exception());
      }
    }

    [[nodiscard]]
    auto unhandled_stopped() const noexcept -> __std::coroutine_handle<>
    {
      return __state_->__canceled();
    }

    template <class _Error>
    static consteval bool __nothrow_error_conversion()
    {
      using __is_convertible_error = __mbind_front<__qi<__mconvertible_to>, _Error>;
      constexpr auto __count =
        __mapply<__mcount_if<__is_convertible_error>, __error_variant_t>::value;
      if constexpr (__count == 1)
      {
        using __error_t =
          __mapply<__mfind_if<__is_convertible_error, __q<__mfront>>, __error_variant_t>;
        return __nothrow_constructible_from<__error_t, _Error>;
      }
      else
      {
        return false;
      }
    }

    template <class _Error>
    constexpr void __set_error(_Error&& __error) noexcept(__nothrow_error_conversion<_Error>())
    {
      using __is_convertible_error = __mbind_front<__qi<__mconvertible_to>, _Error>;
      constexpr auto __count =
        __mapply<__mcount_if<__is_convertible_error>, __error_variant_t>::value;
      static_assert(__count == 1,
                    "The error must be convertible to exactly one of the task's error types");
      if constexpr (__count == 1)
      {
        using __error_t =
          __mapply<__mfind_if<__is_convertible_error, __q<__mfront>>, __error_variant_t>;
        __state_->__errors_.template emplace<__error_t>(static_cast<_Error&&>(__error));
      }
    }

    template <class _Error>
    constexpr auto yield_value(with_error<_Error> __error)  //
      noexcept(noexcept(__set_error(std::move(__error).error))) -> __completed_awaiter
    {
      __set_error(std::move(__error).error);
      return __completed_awaiter{};
    }

    constexpr void __set_stopped() noexcept
    {
      __state_->__stopped_ = true;
    }

    constexpr auto yield_value(with_stopped) noexcept -> __completed_awaiter
    {
      __set_stopped();
      return __completed_awaiter{};
    }

    template <sender _Sender>
    constexpr auto await_transform(_Sender&& __sndr)
    {
      using __schedule_sndr_t = schedule_result_t<start_scheduler_type>;
      if constexpr (__completes_where_it_starts<set_value_t, env_of_t<__schedule_sndr_t>, __env>)
      {
        return STDEXEC::as_awaitable(static_cast<_Sender&&>(__sndr), *this);
      }
      else if constexpr (__task::__awaitable_of_reference<_Sender, __promise>)
      {
        // affine would save what the awaitable yields by value, and the
        // coroutine would get a copy. See __task::__affine_reference_awaiter.
        return __task::__affine_reference_awaiter<_Sender, __promise>(static_cast<_Sender&&>(
                                                                        __sndr),
                                                                      *this);
      }
      else
      {
        return STDEXEC::as_awaitable(STDEXEC::affine(static_cast<_Sender&&>(__sndr)), *this);
      }
    }

    [[nodiscard]]
    constexpr auto get_env() const & noexcept -> __env
    {
      return __env{this};
    }

    // the environment refers back to this object
    constexpr auto get_env() const && = delete;

    // When no allocator passed to the coroutine:
    static void* operator new(size_t __bytes)
    {
      return __promise::operator new(__bytes, std::allocator_arg, allocator_type());
    }

    static void operator delete(void* __ptr, size_t __bytes) noexcept
    {
      size_t const __promise_blocks = __task::__divmod(__bytes, sizeof(__task::__memblock));
      void* const  __alloc_loc      = static_cast<__task::__memblock*>(__ptr) + __promise_blocks;
      auto*        __alloc          = static_cast<__task::__any_alloc_base*>(__alloc_loc);
      __alloc->__deallocate_(__ptr, __bytes);
    }

    // When an allocator is passed to the coroutine:
    template <class _Alloc, class... _Args>
    static void* operator new(size_t __bytes, std::allocator_arg_t, _Alloc __alloc, _Args&&...)
    {
      using __palloc_t  = std::allocator_traits<_Alloc>::template rebind_alloc<__task::__memblock>;
      using __pointer_t = std::allocator_traits<__palloc_t>::pointer;
      static_assert(std::is_pointer_v<__pointer_t>, "Allocator pointer type must be a raw pointer");

      // the number of blocks needed to store an object of type __palloc_t:
      static constexpr size_t __alloc_blocks =
        __task::__divmod(sizeof(__task::__any_alloc<__palloc_t>), sizeof(__task::__memblock));
      size_t const __promise_blocks = __task::__divmod(__bytes, sizeof(__task::__memblock));

      __palloc_t  __palloc(__alloc);
      auto* const __ptr = std::allocator_traits<__palloc_t>::allocate(__palloc,
                                                                      __promise_blocks
                                                                        + __alloc_blocks);

      // construct the allocator in the blocks immediately following the promise
      // object:
      void* const __alloc_loc = __ptr + __promise_blocks;
      std::construct_at(static_cast<__task::__any_alloc<__palloc_t>*>(__alloc_loc),
                        std::move(__palloc));
      return __ptr;
    }

    template <class _Alloc, class... _Args>
    static void
    operator delete(void* __ptr, size_t __bytes, std::allocator_arg_t, _Alloc, _Args&&...) noexcept
    {
      __promise::operator delete(__ptr, __bytes);
    }

   private:
    template <class, bool>
    friend struct __awaiter;
    template <class>
    friend struct __opstate;
    friend struct __awaiter_base;

    // On MSVC prior to 14.50, the compiler stores the coroutine handle returned
    // from await_suspend in the suspended coroutine's frame, so when a
    // connected task's __opstate::__completed destroys that frame before
    // await_suspend returns, symmetric transfer would resume a use-after-free.
    // See
    // https://developercommunity.visualstudio.com/t/Incorrect-code-generation-for-symmetric-/1659260
    // Resume the continuation directly instead: a plain nested resume rather
    // than a tail call, at the cost of stack growth in deeply chained tasks.
    struct __completed_awaiter
    {
      static constexpr bool await_ready() noexcept
      {
        return false;
      }

      static constexpr auto await_suspend(__std::coroutine_handle<__promise> __coro) noexcept
      {
        auto const __continuation = __coro.promise().__state_->__completed();
#    ifdef STDEXEC_MSVC_CORO_DESTROY_BUG_WORKAROUND
        __continuation.resume();
#    else
        return __continuation;
#    endif
      }

      static constexpr void await_resume() noexcept {}
    };

    struct __env
    {
      template <__one_of<get_scheduler_t, get_start_scheduler_t> _Tag>
      [[nodiscard]]
      constexpr auto query(_Tag) const noexcept -> start_scheduler_type
      {
        return __promise_->__state_->__sch_;
      }

      [[nodiscard]]
      constexpr auto query(get_allocator_t) const noexcept -> allocator_type
      {
        return __promise_->__state_->__get_allocator();
      }

      [[nodiscard]]
      constexpr auto query(get_stop_token_t) const noexcept -> stop_token_type
      {
        if (__promise_->__stop_.index() == 0)
        {
          return __var::__get<0>(__promise_->__stop_).get_token();
        }
        else
        {
          return __var::__get<1>(__promise_->__stop_);
        }
      }

      template <class _Env2 = _TaskEnv, __forwarding_query _Query, class... _Args>
        requires __queryable_with<_Env2, _Query, _Args...>
      [[nodiscard]]
      constexpr auto query(_Query, _Args&&... __args) const
        noexcept(__nothrow_queryable_with<_Env2, _Query, _Args...>)
          -> __query_result_t<_Env2, _Query, _Args...>
      {
        return __promise_->__state_->__env_.query(_Query(), static_cast<_Args&&>(__args)...);
      }

      __promise const * __promise_;
    };

    __stop_variant_t __stop_{__no_init};
    __awaiter_base*  __state_ = nullptr;
  };
#  endif  // !STDEXEC_NO_STDCPP_COROUTINES()
}  // namespace STDEXEC

// NOLINTEND(bugprone-derived-method-shadowing-base-method)

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
