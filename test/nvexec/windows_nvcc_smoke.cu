/*
 * Copyright (c) 2026 NVIDIA Corporation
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

#include <utility>

namespace ex = STDEXEC;

// Taking the addresses forces nvcc to emit both query objects in device code.
// This kernel is compiled but never launched.
__global__ void completion_query_addresses(void const ** addresses)
{
  addresses[0] = &ex::get_completion_scheduler<ex::set_value_t>;
  addresses[1] = &ex::get_completion_domain<ex::set_value_t>;
}

int main()
{
  auto sender  = ex::just(41) | ex::then([](int value) { return value + 1; });
  auto [value] = ex::sync_wait(std::move(sender)).value();
  return value == 42 ? 0 : 1;
}
