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

#include <exec/sequence/iterate.hpp>
#include <exec/sequence/transform_each.hpp>
#include <stdexec/execution.hpp>

#include <array>

auto main() -> int
{
  // The adaptor must be a sender adaptor closure.
  // build error: does not satisfy '__sender_adaptor_closure'
  // build error: requires .*__sender_adaptor_closure<_Adaptor>
  // build error: concept "std::execution::__sender_adaptor_closure" not satisfied
  // build error: the concept 'stdexec::__sender_adaptor_closure<int>' evaluated to false
  auto seq = exec::transform_each(exec::iterate(std::array{1, 2}), 42);
}
