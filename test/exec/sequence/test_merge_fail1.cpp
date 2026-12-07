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

#include <exec/sequence/ignore_all_values.hpp>
#include <exec/sequence/iterate.hpp>
#include <exec/sequence/merge.hpp>
#include <stdexec/execution.hpp>

#include <array>

namespace ex = STDEXEC;

auto main() -> int
{
  // An int is neither a sequence nor a sender.
  auto seq = exec::merge(exec::iterate(std::array{1}), 42);
  // build error: _UNRECOGNIZED_SEQUENCE_TYPE_
  // build error: _UNRECOGNIZED_SENDER_TYPE_
  ex::sync_wait(exec::ignore_all_values(seq));
}
