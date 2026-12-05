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

#include "../stdexec/__detail/__config.hpp"

#if STDEXEC_MSVC()
#  pragma message(                                                                                 \
    "WARNING: The header <exec/asio/use_sender.hpp> is deprecated. Please include <exec/asio/use_sender.hpp> instead.")
#else
#  warning                                                                                         \
    "The header <exec/asio/use_sender.hpp> is deprecated. Please include <exec/asio/use_sender.hpp> instead."
#endif

#include "../exec/asio/use_sender.hpp"  // IWYU pragma: export

#include "../stdexec/__detail/__prologue.hpp"

namespace asioexec
{
  using use_sender_t [[deprecated("asioexec::use_sender_t is deprecated. Please use "
                                  "exec::asio::use_sender_t "
                                  "instead.")]] = exec::asio::use_sender_t;

  using thread_unsafe_use_sender_t [[deprecated(
    "asioexec::thread_unsafe_use_sender_t is deprecated. Please use "
    "exec::asio::thread_unsafe_use_sender_t instead.")]] = exec::asio::thread_unsafe_use_sender_t;

  inline constexpr auto const & use_sender [[deprecated("asioexec::use_sender is deprecated. "
                                                        "Please use exec::asio::use_sender "
                                                        "instead.")]]
  = exec::asio::use_sender;

  inline constexpr auto const & thread_unsafe_use_sender [[deprecated("asioexec::thread_unsafe_use_"
                                                                      "sender is deprecated. "
                                                                      "Please use "
                                                                      "exec::asio::thread_unsafe_"
                                                                      "use_sender instead.")]]
  = exec::asio::thread_unsafe_use_sender;
}  // namespace asioexec

#include "../stdexec/__detail/__epilogue.hpp"
