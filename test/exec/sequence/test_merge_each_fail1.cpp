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
#include <exec/sequence/merge_each.hpp>
#include <stdexec/execution.hpp>

#include <array>

namespace ex = STDEXEC;

auto main() -> int
{
  // The items of this sequence are ints, not sequences.
  auto seq = exec::merge_each(exec::iterate(std::array{1, 2}));
  // build error: _MERGE_WITH_REQUIRES_A_SEQUENCE_OF_SEQUENCES_
  ex::sync_wait(exec::ignore_all_values(seq));
}
