/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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

// The original idea is taken from libunifex and adapted to stdexec.

#include "../stdexec/execution.hpp"

#include "any_sender_of.hpp"
#include "completion_signatures.hpp"

#include <exception>
#include <tuple>

#if STDEXEC_APPLE_CLANG()
#  error                                                                                           \
    "at_coroutine_exit is not supported on Apple Clang due to a compiler bug that causes use-after-scope."
#endif

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace __at_coro_exit
  {
    using namespace STDEXEC;

    using __any_scheduler_t = any_scheduler<any_sender<any_receiver<
      completion_signatures<set_value_t(), set_error_t(std::exception_ptr), set_stopped_t()>>>>;

    struct __die_on_stop_t
    {
      template <class _Receiver>
      struct __receiver
      {
        using receiver_concept = STDEXEC::receiver_tag;

        template <class... _Args>
          requires __callable<set_value_t, _Receiver, _Args...>
        void set_value(_Args&&... __args) noexcept
        {
          STDEXEC::set_value(static_cast<_Receiver&&>(__rcvr_), static_cast<_Args&&>(__args)...);
        }

        template <class _Error>
          requires __callable<set_error_t, _Receiver, _Error>
        void set_error(_Error&& __err) noexcept
        {
          STDEXEC::set_error(static_cast<_Receiver&&>(__rcvr_), static_cast<_Error&&>(__err));
        }

        [[noreturn]]
        void set_stopped() noexcept
        {
          std::terminate();
        }

        auto get_env() const noexcept -> env_of_t<_Receiver>
        {
          return STDEXEC::get_env(__rcvr_);
        }

        _Receiver __rcvr_;
      };

      template <class _Sender>
      struct __sender
      {
        using sender_concept = STDEXEC::sender_tag;

        template <receiver _Receiver>
        auto connect(_Receiver __rcvr) &&  //
          noexcept(__nothrow_connectable<_Sender, __receiver<_Receiver>>)
            -> connect_result_t<_Sender, __receiver<_Receiver>>
        {
          return STDEXEC::connect(static_cast<_Sender&&>(__sender_),
                                  __receiver<_Receiver>{static_cast<_Receiver&&>(__rcvr)});
        }

        template <__same_as<__sender> _Self, class... _Env>
        static consteval auto get_completion_signatures()
        {
          return exec::transform_completion_signatures(
            STDEXEC::get_completion_signatures<_Sender, _Env...>(),
            {},
            {},
            exec::ignore_completion());
        }

        auto get_env() const & noexcept -> env_of_t<_Sender>
        {
          return STDEXEC::get_env(__sender_);
        }

        // if the sender's environment refers back to the sender, this one
        // refers back to us
        auto get_env() const &&
          requires(!STDEXEC::__detail::__has_get_env_member<_Sender const &&>)
        = delete;

        _Sender __sender_;
      };

      template <sender _Sender>
      auto operator()(_Sender&& __sndr) const noexcept(__nothrow_decay_copyable<_Sender>)
        -> __sender<__decay_t<_Sender>>
      {
        return __sender<__decay_t<_Sender>>{static_cast<_Sender&&>(__sndr)};
      }

      template <class _Value>
      auto operator()(_Value&& __value) const noexcept -> _Value&&
      {
        return static_cast<_Value&&>(__value);
      }
    };

    inline constexpr __die_on_stop_t __die_on_stop;

    template <class _Promise>
    concept __has_continuation = requires(_Promise& __promise, __coroutine_handle<> __c) {
      { __promise.continuation() } -> __std::convertible_to<__coroutine_handle<>>;
      { __promise.set_continuation(__c) };
    };

    template <class... _Ts>
    class [[nodiscard]] __task
    {
      struct __promise;
     public:
      using promise_type = __promise;

      explicit(!STDEXEC_EDG()) __task(__std::coroutine_handle<__promise> __coro) noexcept
        : __coro_(__coro)
      {}

      __task(__task&& __that) noexcept
        : __coro_(std::exchange(__that.__coro_, {}))
      {}

      ~__task()
      {
        if (__coro_)
          STDEXEC::__coroutine_destroy_nothrow(__coro_);
      }

      [[nodiscard]]
      static constexpr auto await_ready() noexcept -> bool
      {
        return false;
      }

      //! @brief Splice the cleanup action into the chain of continuations.
      //! @param __parent The coroutine that is registering an action to be
      //! performed at coroutine exit; i.e., the coroutine that is co_await-ing
      //! the result of calling at_coroutine_exit.
      template <__has_continuation _Promise>
      auto await_suspend(__std::coroutine_handle<_Promise> __parent) -> bool
      {
        // Set the cleanup task's scheduler to the parent coroutine's scheduler,
        // if present
        if constexpr (requires { get_start_scheduler(get_env(__parent.promise())); })
        {
          __coro_.promise().__scheduler_ = get_start_scheduler(get_env(__parent.promise()));
        }
        // This causes the parent to be resumed after the cleanup action is
        // performed.
        __coro_.promise().set_continuation(__parent.promise().continuation());
        // This causes the parent to invoke the cleanup action when it performs
        // the final suspend. Also, the parent is now responsible for destroying
        // the cleanup coroutine.
        __parent.promise().set_continuation(__coro_);
        return false;  // i.e., do not suspend, call await_resume immediately
      }

      auto await_resume() noexcept -> std::tuple<_Ts&...>
      {
        // Release the cleanup coroutine. It is now responsible for destroying
        // itself in its final suspend.
        return std::exchange(__coro_, {}).promise().__args_;
      }

     private:
      struct __final_awaiter
      {
        static constexpr auto await_ready() noexcept -> bool
        {
          return false;
        }

        //! @param __h The coroutine created by __co_impl below.
        static auto await_suspend(__std::coroutine_handle<__promise> __h) noexcept  //
          -> __std::coroutine_handle<>
        {
          auto __cont = __h.promise().continuation();
          auto __coro = __h.promise().__is_stopped_ ? __cont.unhandled_stopped() : __cont.handle();
          return STDEXEC::__coroutine_destroy_and_continue(__h, __coro);
        }

        static constexpr void await_resume() noexcept {}
      };

      struct __env
      {
        [[nodiscard]]
        auto query(get_start_scheduler_t) const noexcept -> __any_scheduler_t
        {
          return __promise_.__scheduler_;
        }

        __promise const & __promise_;
      };

      struct __promise : with_awaitable_senders<__promise>
      {
        template <class _Action>
        explicit(!STDEXEC_EDG()) __promise(_Action&&, _Ts&... __ts) noexcept
          : __args_{__ts...}
        {}

        [[nodiscard]]
        auto initial_suspend() noexcept -> __std::suspend_always
        {
          return {};
        }

        [[nodiscard]]
        auto final_suspend() noexcept -> __final_awaiter
        {
          return {};
        }

        void return_void() noexcept {}

        [[noreturn]]
        void unhandled_exception() noexcept
        {
          std::terminate();
        }

        [[nodiscard]]
        auto unhandled_stopped() noexcept -> __std::coroutine_handle<__promise>
        {
          __is_stopped_ = true;
          return __std::coroutine_handle<__promise>::from_promise(*this);
        }

        [[nodiscard]]
        auto get_return_object() noexcept -> __task
        {
          return __task(__std::coroutine_handle<__promise>::from_promise(*this));
        }

        template <class _Awaitable>
        [[nodiscard]]
        auto await_transform(_Awaitable&& __awaitable) noexcept -> decltype(auto)
        {
          return as_awaitable(__die_on_stop(static_cast<_Awaitable&&>(__awaitable)), *this);
        }

        [[nodiscard]]
        auto get_env() const & noexcept -> __env
        {
          return {*this};
        }

        // the environment refers back to this object
        auto get_env() const && = delete;

        bool                __is_stopped_{false};
        std::tuple<_Ts&...> __args_{};
        __any_scheduler_t   __scheduler_{STDEXEC::inline_scheduler{}};
      };

      // __coro_ refers to the coroutine created by __co_impl below
      __std::coroutine_handle<__promise> __coro_;
    };

    struct __at_coro_exit_t
    {
     private:
      template <class _Action, class... _Ts>
      static auto __co_impl(_Action __action, _Ts... __ts) -> __task<_Ts...>
      {
        co_await static_cast<_Action&&>(__action)(static_cast<_Ts&&>(__ts)...);
      }

     public:
      template <class _Action, class... _Ts>
        requires __callable<__decay_t<_Action>, __decay_t<_Ts>...>
      auto operator()(_Action&& __action, _Ts&&... __ts) const -> __task<__decay_t<_Ts>...>
      {
        return __co_impl(static_cast<_Action&&>(__action), static_cast<_Ts&&>(__ts)...);
      }
    };
  }  // namespace __at_coro_exit

  inline constexpr __at_coro_exit::__at_coro_exit_t at_coroutine_exit{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
