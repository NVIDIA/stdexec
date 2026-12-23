/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2025 Robert Leahy. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * Licensed under the Apache License, Version 2.0 with LLVM Exceptions (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include "../stdexec/execution.hpp"
#include "enter_scope_sender.hpp"

#include <type_traits>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  template <class Object>
  concept object = STDEXEC::__movable_value<Object>
                && std::is_object_v<typename STDEXEC::__decay_t<Object>::type>
                && STDEXEC::__callable<Object, typename STDEXEC::__decay_t<Object>::type*>
                && enter_scope_sender<
                     STDEXEC::__call_result_t<Object, typename STDEXEC::__decay_t<Object>::type*>>;

  template <object Object>
  using type_of_object_t = STDEXEC::__decay_t<Object>::type;

  template <object Object>
  using enter_scope_sender_of_object_t =
    STDEXEC::__call_result_t<Object, type_of_object_t<Object>*>;

  template <class Object, class... Env>
  concept object_in = object<Object>
                   && enter_scope_sender_in<enter_scope_sender_of_object_t<Object>, Env...>;
}  // namespace experimental::execution

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
