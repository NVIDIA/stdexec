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

#include <array>
#include <exec/sequence.hpp>
#include <exec/sequence/ignore_all_values.hpp>
#include <exec/sequence/iterate.hpp>
#include <exec/sequence/transform_each.hpp>
#include <stdexec/execution.hpp>
#include <string>
namespace ex = STDEXEC;

struct bad : ex::sender_adaptor_closure<bad>
{
  template <class S>
    requires(!ex::sender<S>)
  auto operator()(S) const -> S;
};

auto main() -> int
{
  // build error: _TRANSFORM_EACH_ADAPTOR_INVOCATION_FAILED_
  auto seq = exec::transform_each(exec::iterate(std::array{1, 2}), bad{});
  ex::sync_wait(exec::ignore_all_values(seq));
}
