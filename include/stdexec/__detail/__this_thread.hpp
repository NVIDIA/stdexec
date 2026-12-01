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

// Thread identity and yielding without <thread>. On libstdc++ in C++20 mode,
// <thread> drags in <stop_token>, <semaphore>, <ostream>, <ios> and <locale>,
// which costs about 0.2s of parse time in every translation unit that includes
// <stdexec/execution.hpp>. On POSIX we get what we need from the C headers
// <pthread.h> and <sched.h>; everywhere else we fall back to <thread>.

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  if !STDEXEC_USE_MODULES()
// Define STDEXEC_DISABLE_POSIX_THREAD_ID to use std::thread::id
// unconditionally. Relacy needs this: it redefines pthread_t, and its atomics
// need to stream the values they hold.
#    if !defined(_WIN32) && !defined(STDEXEC_DISABLE_POSIX_THREAD_ID)                              \
      && __has_include(<pthread.h>) && __has_include(<sched.h>)
#      include <pthread.h>
#      include <sched.h>
#      define STDEXEC_HAS_POSIX_THREADS() 1
#    else
#      include <thread>
#      define STDEXEC_HAS_POSIX_THREADS() 0
#    endif
#  else
#    define STDEXEC_HAS_POSIX_THREADS() 0
#  endif

#  include "__prologue.hpp"

namespace STDEXEC::__this_thread
{
#  if STDEXEC_HAS_POSIX_THREADS()

  // A value-initialized __id compares unequal to the id of every thread.
  struct __id
  {
    pthread_t __t_{};

    [[nodiscard]]
    friend auto operator==(__id const & __lhs, __id const & __rhs) noexcept -> bool
    {
      return ::pthread_equal(__lhs.__t_, __rhs.__t_) != 0;
    }
  };

  [[nodiscard]]
  inline auto __get_id() noexcept -> __id
  {
    return __id{::pthread_self()};
  }

  inline void __yield() noexcept
  {
    ::sched_yield();
  }

#  else

  using __id = std::thread::id;

  [[nodiscard]]
  inline auto __get_id() noexcept -> __id
  {
    return std::this_thread::get_id();
  }

  inline void __yield() noexcept
  {
    std::this_thread::yield();
  }

#  endif
}  // namespace STDEXEC::__this_thread

#  include "__epilogue.hpp"

#endif
