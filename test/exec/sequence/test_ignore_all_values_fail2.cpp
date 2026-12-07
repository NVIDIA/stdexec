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

#include <exec/sequence.hpp>
#include <exec/sequence/ignore_all_values.hpp>
#include <exec/sequence_senders.hpp>
#include <stdexec/execution.hpp>
namespace ex = STDEXEC;

struct my_sequence
{
  using sender_concept = exec::sequence_sender_tag;

  template <class Self, class... Env>
  static consteval auto get_completion_signatures()
  {
    return ex::completion_signatures<ex::set_value_t()>();
  }

  template <class Self, class... Env>
  static consteval auto get_item_types()
  {
    return 42;  // not an item_types
  }
};

auto main() -> int
{
  // build error: _SEQUENCE_GET_ITEM_TYPES_MUST_RETURN_ITEM_TYPES_
  ex::sync_wait(exec::ignore_all_values(my_sequence()));
}
