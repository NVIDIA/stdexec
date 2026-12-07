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

#include <exec/object.hpp>

#include <catch2/catch_all.hpp>
#include <exec/sync_object.hpp>
#include <stdexec/execution.hpp>

#include <memory>
#include <type_traits>

namespace
{

  // An async object which constructs an int when the scope is entered, and destroys it when
  // the scope is exited
  struct int_object
  {
    using type = int;

    auto operator()(int* storage) const noexcept
    {
      return ::STDEXEC::just()
           | ::STDEXEC::then(
               [storage]() noexcept
               {
                 int* ptr = std::construct_at(storage, 5);
                 return ::STDEXEC::just()
                      | ::STDEXEC::then([ptr]() noexcept { std::destroy_at(ptr); });
               });
    }
  };

  static_assert(::exec::object<int_object>);
  static_assert(::exec::object<int_object const &>);
  static_assert(::exec::object_in<int_object, ::STDEXEC::env<>>);
  static_assert(::exec::object_in<int_object>);
  static_assert(std::is_same_v<::exec::type_of_object_t<int_object const &>, int>);
  static_assert(::exec::enter_scope_sender_in<::exec::enter_scope_sender_of_object_t<int_object>,
                                              ::STDEXEC::env<>>);

  // Not an object: it has no type
  struct no_type
  {
    auto operator()(int*) const noexcept
    {
      return ::STDEXEC::just(::STDEXEC::just());
    }
  };

  static_assert(::exec::object<::exec::sync_object<int>>);
  static_assert(::exec::object_in<::exec::sync_object<int>, ::STDEXEC::env<>>);

  static_assert(!::exec::object<no_type>);

  // Not an object: it can't be invoked with a pointer to storage for its type
  struct not_invocable
  {
    using type = int;
  };

  static_assert(!::exec::object<not_invocable>);

  // An object, but not in an environment in which it doesn't send an exit scope sender
  struct not_in_env
  {
    using type = int;

    auto operator()(int*) const noexcept
    {
      return ::STDEXEC::just(5);
    }
  };

  static_assert(::exec::object<not_in_env>);
  static_assert(!::exec::object_in<not_in_env, ::STDEXEC::env<>>);
  static_assert(!::exec::object_in<not_in_env>);

}  // unnamed namespace
