/*
 * Copyright (c) 2022 NVIDIA Corporation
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

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)
import stdexec;
#else
#  include "../stdexec/__detail/__sender_introspection.hpp"

#  include "../stdexec/__detail/__prologue.hpp"

STDEXEC_MODULE_EXPORT
namespace experimental::execution
{
  template <class _Sender, class... _Tag>
  concept sender_for = STDEXEC::__sender_for<_Sender, _Tag...>;
}  // namespace experimental::execution

namespace exec = experimental::execution;

#  include "../stdexec/__detail/__epilogue.hpp"
#endif
