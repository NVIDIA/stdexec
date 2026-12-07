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

#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

// A type that claims to be a sender but provides no completion signatures
struct not_a_sender
{
  using sender_concept = ex::sender_tag;
};

auto main() -> int
{
  // build error: _UNRECOGNIZED_SENDER_TYPE_
  // build error: The sender type was not able to report its completion signatures
  ex::sync_wait(not_a_sender());
}
