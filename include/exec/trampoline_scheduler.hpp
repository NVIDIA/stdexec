/*
 * Copyright (c) Facebook, Inc. and its affiliates.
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

#include "../stdexec/__detail/__config.hpp"

#include "completion_behavior.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)
import std;
import stdexec;
#else
#  include "../stdexec/__detail/__execution_fwd.hpp"

#  include "../stdexec/__detail/__concepts.hpp"
#  include "../stdexec/__detail/__domain.hpp"
#  include "../stdexec/__detail/__env.hpp"
#  include "../stdexec/__detail/__receivers.hpp"
#  include "../stdexec/stop_token.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <utility>
#  endif

#  include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace __trampoline
  {
    using namespace STDEXEC;
    class __scheduler;

    template <class _Operation>
    struct __state
    {
      static thread_local __state* __current_;

      constexpr __state(std::size_t __max_recursion_depth,
                        std::size_t __max_recursion_size) noexcept
        : __max_recursion_size_(__max_recursion_size)
        , __max_recursion_depth_(__max_recursion_depth)
      {
        __current_ = this;
      }

      constexpr ~__state()
      {
        __current_ = nullptr;
      }

      constexpr void __drain() noexcept;

      // these origin schedule frame limits will apply to all
      // nested trampoline instances on this thread
      std::size_t const __max_recursion_size_;
      std::size_t const __max_recursion_depth_;

      // track state of origin schedule frame
      std::intptr_t __recursion_origin_ = 0;
      std::size_t   __recursion_depth_  = 1;
      _Operation*   __head_             = nullptr;
      _Operation*   __tail_             = nullptr;
    };

    struct __attrs
    {
      // The operation completes where it started, however it completes.
      static constexpr bool __one_completion_scheduler = true;

      template <__one_of<set_value_t, set_stopped_t>    _Tag,
                __queryable_with<get_start_scheduler_t> _Env>
      [[nodiscard]]
      constexpr auto query(get_completion_scheduler_t<_Tag>, _Env const & __env) const noexcept
      {
        return get_start_scheduler(__env);
      }

      template <__one_of<set_value_t, set_stopped_t> _Tag, __queryable_with<get_domain_t> _Env>
      [[nodiscard]]
      constexpr auto query(get_completion_domain_t<_Tag>, _Env const &) const noexcept
      {
        return __domain_of_t<_Env>();
      }

      template <__one_of<set_value_t, set_stopped_t> _Tag>
      [[nodiscard]]
      constexpr auto query(exec::get_completion_behavior_t<_Tag>) const noexcept
      {
        return exec::completion_behavior::inline_completion
             | exec::completion_behavior::asynchronous_affine;
      }

      constexpr auto operator==(__attrs const &) const noexcept -> bool = default;

      std::size_t __max_recursion_depth_{4096};
    };

    class __scheduler : __attrs
    {
      std::size_t __max_recursion_size_;

     public:
      using scheduler_concept = scheduler_tag;

      constexpr __scheduler() noexcept
        : __attrs{16}
        , __max_recursion_size_(4096)
      {}

      constexpr explicit __scheduler(std::size_t __max_recursion_depth) noexcept
        : __attrs{__max_recursion_depth}
        , __max_recursion_size_(4096)
      {}

      constexpr explicit __scheduler(std::size_t __max_recursion_depth,
                                     std::size_t __max_recursion_size) noexcept
        : __attrs{__max_recursion_depth}
        , __max_recursion_size_(__max_recursion_size)
      {}

     private:
      struct __opstate_base
      {
        using __execute_fn = void(__opstate_base*) noexcept;

        constexpr explicit __opstate_base(__execute_fn* __exec_fn,
                                          std::size_t   __max_size,
                                          std::size_t   __max_depth) noexcept
          : __execute_(__exec_fn)
          , __max_recursion_size_(__max_size)
          , __max_recursion_depth_(__max_depth)
        {}

        constexpr void __execute() noexcept
        {
          __execute_(this);
        }

        void start() & noexcept
        {
          auto* __current_state = __state<__opstate_base>::__current_;

          if (__current_state == nullptr)
          {
            // origin schedule frame on this thread
            __state<__opstate_base> __state{__max_recursion_depth_, __max_recursion_size_};
            __state.__recursion_origin_ = reinterpret_cast<std::intptr_t>(&__state);
            __execute();
            __state.__drain();
          }
          else
          {
            // recursive schedule frame on this thread

            // calculate stack consumption for this schedule
            std::size_t __current_size = std::abs(reinterpret_cast<std::intptr_t>(&__current_state)
                                                  - __current_state->__recursion_origin_);

            if (__current_size < __current_state->__max_recursion_size_
                && __current_state->__recursion_depth_ < __current_state->__max_recursion_depth_)
            {
              // inline this recursive schedule
              ++__current_state->__recursion_depth_;
              __execute();
            }
            else
            {
              // Exceeded recursion limit.

              // GCC may warn that this stores the address of a local operation
              // state into thread-local storage. That is a false positive: an
              // enclosing origin schedule frame owns the state and drains the
              // queue before this operation state's lifetime ends.
              STDEXEC_PRAGMA_PUSH()
              STDEXEC_PRAGMA_IGNORE_GNU("-Wdangling-pointer")

              // push this recursive schedule to list tail
              __prev_ = std::exchange(__current_state->__tail_, static_cast<__opstate_base*>(this));
              if (__prev_ != nullptr)
              {
                // was not empty
                __prev_->__next_ = static_cast<__opstate_base*>(this);
              }
              else
              {
                // was empty
                __current_state->__head_ = static_cast<__opstate_base*>(this);
              }

              STDEXEC_PRAGMA_POP()
            }
          }
        }

        __opstate_base*   __prev_ = nullptr;
        __opstate_base*   __next_ = nullptr;
        __execute_fn*     __execute_;
        std::size_t const __max_recursion_size_;
        std::size_t const __max_recursion_depth_;
      };

      template <class _Receiver>
      struct __opstate : __opstate_base
      {
        constexpr explicit __opstate(_Receiver   __rcvr,
                                     std::size_t __max_size,
                                     std::size_t __max_depth) noexcept
          : __opstate_base(&__execute_impl, __max_size, __max_depth)
          , __rcvr_(static_cast<_Receiver&&>(__rcvr))
        {}

        static constexpr void __execute_impl(__opstate_base* __op) noexcept
        {
          auto& __self = *static_cast<__opstate*>(__op);
          if constexpr (STDEXEC::unstoppable_token<stop_token_of_t<env_of_t<_Receiver&>>>)
          {
            STDEXEC::set_value(static_cast<_Receiver&&>(__self.__rcvr_));
          }
          else
          {
            if (get_stop_token(get_env(__self.__rcvr_)).stop_requested())
            {
              STDEXEC::set_stopped(static_cast<_Receiver&&>(__self.__rcvr_));
            }
            else
            {
              STDEXEC::set_value(static_cast<_Receiver&&>(__self.__rcvr_));
            }
          }
        }

        STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
        _Receiver __rcvr_;
      };

      struct __sender
      {
        using sender_concept = STDEXEC::sender_tag;

        constexpr explicit __sender(std::size_t __max_size, std::size_t __max_depth) noexcept
          : __max_recursion_size_(__max_size)
          , __max_recursion_depth_(__max_depth)
        {}

        template <class, class _Env>
        static consteval auto get_completion_signatures() noexcept
        {
          if constexpr (unstoppable_token<stop_token_of_t<_Env>>)
          {
            return completion_signatures<set_value_t()>();
          }
          else
          {
            return completion_signatures<set_value_t(), set_stopped_t()>();
          }
        }

        template <class _Receiver>
        [[nodiscard]]
        constexpr auto connect(_Receiver __rcvr) const noexcept -> __opstate<_Receiver>
        {
          return __opstate<_Receiver>{static_cast<_Receiver&&>(__rcvr),
                                      __max_recursion_size_,
                                      __max_recursion_depth_};
        }

        [[nodiscard]]
        constexpr auto get_env() const noexcept -> __attrs
        {
          return __attrs{__max_recursion_depth_};
        }

        std::size_t const __max_recursion_size_;
        std::size_t const __max_recursion_depth_;
      };

     public:
      [[nodiscard]]
      constexpr auto schedule() const noexcept -> __sender
      {
        return __sender{__max_recursion_size_, __max_recursion_depth_};
      }

      constexpr auto operator==(__scheduler const &) const noexcept -> bool = default;

      using __attrs::query;
    };

    template <class _Operation>
    thread_local __state<_Operation>* __state<_Operation>::__current_ = nullptr;

    template <class _Operation>
    constexpr void __state<_Operation>::__drain() noexcept
    {
      while (__head_ != nullptr)
      {
        // pop the head of the list
#  if STDEXEC_NVHPC()
        // there appears to be a codegen bug in nvhpc where the optimizer does
        // not see the assign to __head_ that happens in the std::exchange call
        // below, causing it to erroneously optimize away the `if (__head_ !=
        // nullptr)` check later on.
        _Operation* __op = __head_;
        __head_          = __head_->__next_;
#  else
        _Operation* __op = std::exchange(__head_, __head_->__next_);
#  endif
        __op->__next_ = nullptr;
        __op->__prev_ = nullptr;
        if (__head_ != nullptr)
        {
          // is not empty
          __head_->__prev_ = nullptr;
        }
        else
        {
          // is empty
          __tail_ = nullptr;
        }

        // reset the origin schedule frame state
        __recursion_origin_ = reinterpret_cast<std::intptr_t>(&__op);
        __recursion_depth_  = 1;

        __op->__execute();
      }
    }
  }  // namespace __trampoline

  STDEXEC_MODULE_EXPORT
  using trampoline_scheduler = __trampoline::__scheduler;

}  // namespace experimental::execution

namespace exec = experimental::execution;

#  include "../stdexec/__detail/__epilogue.hpp"
#endif
