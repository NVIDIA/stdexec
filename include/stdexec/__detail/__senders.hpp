/*
 * Copyright (c) 2021-2024 NVIDIA Corporation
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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "__completion_signatures.hpp"         // IWYU pragma: export
#  include "__connect.hpp"                       // IWYU pragma: export
#  include "__gather_completion_signatures.hpp"  //
#  include "__sender_concepts.hpp"               // IWYU pragma: export

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  //////////////////////////////////////////////////////////////////////////////
  // [exec.snd]
  namespace __detail
  {
    template <class _Sig>
    extern __undefined<_Sig> __signature_tag_v;

    template <class _Tag, class... _Args>
    extern _Tag __signature_tag_v<_Tag(_Args...)>;

    template <class _Tag, class... _Args>
    extern _Tag __signature_tag_v<_Tag (*)(_Args...)>;

    template <class _Error>
      requires false
    using __nofail_t = _Error;
  }  // namespace __detail

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Sig>
  using __signature_tag_t = decltype(__detail::__signature_tag_v<_Sig>);

  STDEXEC_MODULE_EXPORT
  template <class _Sender, class _SetSig, class... _Env>
  concept sender_of =
    sender_in<_Sender, _Env...>
    && __same_as<
      __mlist<_SetSig>,
      __gather_completion_signatures_t<__signature_tag_t<_SetSig>,
                                       __completion_signatures_of_t<_Sender, _Env...>,
                                       __mcompose<__qq<__mlist>, __qf<__signature_tag_t<_SetSig>>>,
                                       __mconcat<__qq<__mlist>>>>;

  template <class _Sender, class... _Env>
  concept __nofail_sender = __never_sends<set_error_t, _Sender, _Env...>;

  //////////////////////////////////////////////////////////////////////////////
  // early sender type-checking
  //! Checks that a sender is well-formed: that it type-checks on its own
  //! (`sender_in<_Sender>`) or that its completions depend on its environment
  //! (`dependent_sender<_Sender>`). A sender that is not well-formed is
  //! reported with a `static_assert` that names the reason. gcc truncates
  //! unsatisfied-constraint explanations at its default concepts diagnostics
  //! depth, so the `static_assert` is fired from the concept's own definition
  //! instead of leaving the reason at the end of a nested explanation.
  //!
  //! Using this as a deduced return type constraint, `-> __well_formed_sender auto`,
  //! checks the sender where it is built, without moving it.
  template <class _Sender>
  constexpr auto __is_well_formed() noexcept -> bool
  {
    if constexpr (!sender_in<_Sender> && !dependent_sender<_Sender>)
    {
      STDEXEC::__diagnose_sender_concept_failure<_Sender>();
    }
    return true;
  }

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Sender>
  concept __well_formed_sender = STDEXEC::__is_well_formed<_Sender>();
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
