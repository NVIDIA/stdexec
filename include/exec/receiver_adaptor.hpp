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

#include "../stdexec/__detail/__receiver_adaptor.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  template <class _Derived, class _Base = STDEXEC::__adaptors::__not_a_receiver>
  using receiver_adaptor = STDEXEC::__receiver_adaptor<_Derived, _Base>;
}  // namespace experimental::execution

#include "../stdexec/__detail/__epilogue.hpp"
