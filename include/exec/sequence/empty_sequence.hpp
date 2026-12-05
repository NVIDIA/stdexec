/*
 * Copyright (c) 2023 Maikel Nadolski
 * Copyright (c) 2023 NVIDIA Corporation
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
#pragma once

#include "../../stdexec/execution.hpp"
#include "../sequence_senders.hpp"

#include "../../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  namespace __empty_sequence
  {

    using namespace STDEXEC;

    // empty_sequence(): completes with set_value() from start. It has no items.
    struct __algo : STDEXEC::__facade::__defaults
    {
      static constexpr bool __always_sequence  = true;
      static constexpr bool __supports_connect = false;

      template <class _Sender, class... _Env>
      static consteval auto __get_item_types() noexcept
      {
        return exec::item_types<>();
      }

      template <class _State, class _Children>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        return STDEXEC::__facade::__send(__state.__rcvr_, STDEXEC::set_value);
      }
    };

    struct empty_sequence_t
    {
      auto operator()() const noexcept;
    };

  }  // namespace __empty_sequence

  using __empty_sequence::empty_sequence_t;
  inline constexpr empty_sequence_t empty_sequence{};

}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::empty_sequence_t> : exec::__empty_sequence::__algo
  {};
}  // namespace STDEXEC

namespace experimental::execution::__empty_sequence
{
  struct empty_sequence_sender : STDEXEC::__facade::__sender<empty_sequence_t, STDEXEC::__>
  {};

  inline auto empty_sequence_t::operator()() const noexcept
  {
    return empty_sequence_sender{empty_sequence_t(), STDEXEC::__()};
  }
}  // namespace experimental::execution::__empty_sequence

#include "../../stdexec/__detail/__epilogue.hpp"
