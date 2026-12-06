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

// Built with STDEXEC_ENABLE_EXTRA_TYPE_CHECKING, -Wsystem-headers and
// -Werror=deprecated-declarations.

// Built with -Werror=dangling (clang only).

#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

auto main() -> int
{
  ex::run_loop loop;
  auto         sch = loop.get_scheduler();

  // The environment of a facade sender refers back to the sender, but the
  // sender is a temporary that is destroyed at the end of this statement.
  // build error: temporary whose address is used as value of local variable 'env' will be destroyed
  auto env = ex::get_env(ex::then(ex::schedule(sch), [] {}));

  return ex::get_completion_scheduler<ex::set_value_t>(env, ex::env{}) == sch ? 0 : 1;
}
