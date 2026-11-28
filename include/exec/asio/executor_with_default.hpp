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

#include <exec/asio/asio_config.hpp>

#include "../../stdexec/__detail/__prologue.hpp"

namespace experimental::execution::asio
{

  template <typename Executor, typename CompletionToken>
  struct executor_with_default : Executor
  {
    using default_completion_token_type = CompletionToken;
    executor_with_default(Executor const & ex) noexcept
      : Executor(ex)
    {}
  };

}  // namespace experimental::execution::asio

namespace exec = experimental::execution;

#include "../../stdexec/__detail/__epilogue.hpp"
