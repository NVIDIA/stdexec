/*
 * Copyright (c) 2026 Robert Leahy. All rights reserved.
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

#include <stdexec/__detail/__config.hpp>

#if STDEXEC_USE_MODULES()
import std;
import stdexec;
#else
#  include <stdexec/execution.hpp>

#  include <utility>
#endif

// Whether operation states that point into themselves, as those of algorithms that
// connect nested operations do, can be connected and started in constant expressions.
// GCC before 15, in constant evaluation, copies an object that a member initializer
// initializes from a function's prvalue, which leaves such pointers dangling. Other
// compilers are untested.
#if !STDEXEC_EDG()                                                                                 \
  && ((STDEXEC_GCC() && STDEXEC_GCC_VERSION >= 1500)                                               \
      || (STDEXEC_CLANG() && !STDEXEC_CLANG_CL() && !STDEXEC_APPLE_CLANG()                         \
          && STDEXEC_CLANG_VERSION >= 1800))
#  define STDEXEC_TEST_CONSTEXPR_NESTED_OPERATIONS() 1
#else
#  define STDEXEC_TEST_CONSTEXPR_NESTED_OPERATIONS() 0
#endif

namespace
{
  // Records the int its sender completes with, or a negative number which identifies
  // its other completion: for use in constant expressions
  struct constexpr_receiver
  {
    using receiver_concept = STDEXEC::receiver_tag;

    constexpr void set_value(int i) && noexcept
    {
      result = i;
    }

    constexpr void set_value() && noexcept
    {
      result = -1;
    }

    template <class Error>
    constexpr void set_error(Error&&) && noexcept
    {
      result = -2;
    }

    constexpr void set_stopped() && noexcept
    {
      result = -3;
    }

    int& result;
  };

  // Connects sndr to a constexpr_receiver, starts the operation, and returns what the
  // receiver recorded
  template <class Sender>
  constexpr auto constexpr_connect_and_start(Sender&& sndr) -> int
  {
    int  result = 0;
    auto op     = STDEXEC::connect(std::forward<Sender>(sndr), constexpr_receiver{result});
    STDEXEC::start(op);
    return result;
  }
}  // namespace
