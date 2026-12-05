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
#pragma once

#include "../stdexec/__detail/__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#include "../stdexec/__detail/__sender_adaptor_closure.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/__detail/__senders.hpp"
#include "../stdexec/__detail/__transform_sender.hpp"
#include "detail/shared.hpp"
#include "sender_for.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  //////////////////////////////////////////////////////////////////////////////
  namespace __ensure_started
  {
    using namespace __shared;

    // Is _Tag the tag of an ensure_started sender: one whose operation has started (which
    // ensure_started returns, or a domain's customization of it)? A domain that customizes
    // ensure_started with a sender of its own specializes this for that sender's tag, so
    // that ensure_started returns that sender as it is.
    template <class _Tag>
    inline constexpr bool __is_started_sender_tag_v = false;

    template <>
    inline constexpr bool __is_started_sender_tag_v<__shared::__sender_tag<ensure_started_t>> =
      true;

    // (A sender may be of a type derived from a facade sender: see shared_sender.)
    template <class _FacadeSender>
    inline constexpr bool __is_ensure_started_sender_v = false;

    template <class _Tag, class _Data>
    inline constexpr bool __is_ensure_started_sender_v<STDEXEC::__facade::__sender<_Tag, _Data>> =
      __is_started_sender_tag_v<_Tag>;

    template <class _CvSender>
    concept __is_ensure_started_sender =
      __is_ensure_started_sender_v<STDEXEC::__facade::__facade_sender_t<_CvSender>>;
  }  // namespace __ensure_started

  struct ensure_started_t
  {
    // Makes a sender that describes the ensure_started sender, which its domain customizes
    // (see __shared::__describe_algo).
    template <class _Env = STDEXEC::env<>, STDEXEC::sender_in<_Env> _CvSender>
    [[nodiscard]]
    auto
    operator()(_CvSender&& __sndr, _Env&& __env = {}) const -> STDEXEC::__well_formed_sender auto
    {
      if constexpr (__ensure_started::__is_ensure_started_sender<_CvSender>)
      {
        return static_cast<_CvSender&&>(__sndr);
      }
      else
      {
        return STDEXEC::transform_sender(
          __shared::describing_sender{ensure_started_t(),
                                      __shared::__env_copy(static_cast<_Env&&>(__env)),
                                      static_cast<_CvSender&&>(__sndr)},
          __env);
      }
    }

    [[nodiscard]]
    constexpr auto operator()() const noexcept
    {
      return STDEXEC::__closure(*this);
    }

    // The ensure_started sender, unless a domain customizes it. Its shared operation is
    // started now.
    template <class _CvSender>
    static constexpr auto
    transform_sender(STDEXEC::set_value_t, _CvSender&& __sndr, STDEXEC::__ignore)
    {
      static_assert(sender_for<_CvSender, ensure_started_t>);
      auto __result =
        __shared::__make_sender(ensure_started_t(),
                                STDEXEC::__facade::__get_child<0>(static_cast<_CvSender&&>(__sndr)),
                                STDEXEC::__facade::__get_data(static_cast<_CvSender&&>(__sndr)));
      // eagerly start the operation:
      STDEXEC::__facade::__get_data(__result).__sh_state_->__try_start();
      return __result;
    }
  };

  inline constexpr ensure_started_t ensure_started{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::ensure_started_t>
    : exec::__shared::__describe_algo<exec::ensure_started_t>
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
