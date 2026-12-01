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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  if !STDEXEC_USE_MODULES()
// These are all deprecated aliases. libstdc++'s <ranges> costs a quarter
// second of parse time; the header that defines what we alias is much
// cheaper.
#    if defined(__GLIBCXX__) && __has_include(<bits/ranges_base.h>)
#      include <bits/ranges_base.h>  // IWYU pragma: keep
#    else
#      include <ranges>
#    endif
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  namespace [[deprecated("use std::ranges directly")]] ranges
  {
    using std::ranges::begin;
    using std::ranges::end;

    using std::ranges::range_value_t;
    using std::ranges::range_reference_t;
    using std::ranges::iterator_t;
    using std::ranges::sentinel_t;
  }  // namespace ranges
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
