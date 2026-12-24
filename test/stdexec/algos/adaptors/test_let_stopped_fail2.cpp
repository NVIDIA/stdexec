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

#include <utility>

namespace ex = STDEXEC;

// Declares only set_value_t(), but completes with set_stopped.
struct undeclared_stopped_sender
{
  using sender_concept        = ex::sender_t;
  using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

  template <class Rcvr>
  struct opstate
  {
    using operation_state_concept = ex::operation_state_t;

    void start() & noexcept
    {
      ex::set_stopped(std::move(rcvr_));
    }

    Rcvr rcvr_;
  };

  template <class Rcvr>
  auto connect(Rcvr rcvr) const -> opstate<Rcvr>
  {
    return {std::move(rcvr)};
  }
};

auto main() -> int
{
  // build error: _FUNCTION_DOES_NOT_RETURN_A_SENDER_
  ex::sync_wait(undeclared_stopped_sender{} | ex::let_stopped([] { return 42; }));
}
