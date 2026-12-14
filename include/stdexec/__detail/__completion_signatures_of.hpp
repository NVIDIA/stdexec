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
#  include "__debug.hpp"  // IWYU pragma: keep for STDEXEC::__debug_sender
#  include "__get_completion_signatures.hpp"
#  include "__sender_concepts.hpp"  // IWYU pragma: export

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
#  if STDEXEC_ENABLE_EXTRA_TYPE_CHECKING()
  // __checked_completion_signatures is for catching logic bugs in a sender's
  // metadata. If sender<S> and sender_in<S, Ctx> are both true, then they had
  // better report the same metadata. This completion signatures wrapper
  // enforces that at compile time.
  template <class _CvSender, class... _Env>
  auto __checked_completion_signatures(_CvSender &&__sndr, _Env &&...__env) noexcept
  {
    using __completions_t = __completion_signatures_of_t<_CvSender, _Env...>;
    STDEXEC::__debug_sender(static_cast<_CvSender &&>(__sndr), static_cast<_Env &&>(__env)...);
    return __completions_t{};
  }

  //! @brief The completion signatures of a sender in a given environment
  //! [exec.getcomplsigs].
  //!
  //! <tt>completion_signatures_of_t<Sndr, Env...></tt> is the type
  //! of <tt>get_completion_signatures<Sndr, Env...>()</tt>: the
  //! @ref stdexec::completion_signatures specialization that lists every way
  //! @c Sndr can complete when connected to a receiver whose environment is
  //! @c Env. It is ill-formed unless <tt>sender_in<Sndr, Env...></tt> is
  //! satisfied.
  //!
  //! @code{.cpp}
  //! using sigs_t = stdexec::completion_signatures_of_t<decltype(stdexec::just(42))>;
  //! static_assert(sigs_t{}
  //!               == stdexec::completion_signatures<stdexec::set_value_t(int)>{});
  //! @endcode
  //!
  //! @see stdexec::get_completion_signatures
  //! @see stdexec::sender_in
  STDEXEC_MODULE_EXPORT
  template <class _CvSender, class... _Env>
    requires sender_in<_CvSender, _Env...>
  using completion_signatures_of_t =
    decltype(STDEXEC::__checked_completion_signatures(__declval<_CvSender>(),
                                                      __declval<_Env>()...));
#  else
  //! @brief The completion signatures of a sender in a given environment
  //! [exec.getcomplsigs].
  //!
  //! <tt>completion_signatures_of_t<Sndr, Env...></tt> is the type
  //! of <tt>get_completion_signatures<Sndr, Env...>()</tt>: the
  //! @ref stdexec::completion_signatures specialization that lists every way
  //! @c Sndr can complete when connected to a receiver whose environment is
  //! @c Env. It is ill-formed unless <tt>sender_in<Sndr, Env...></tt> is
  //! satisfied.
  //!
  //! @code{.cpp}
  //! using sigs_t = stdexec::completion_signatures_of_t<decltype(stdexec::just(42))>;
  //! static_assert(sigs_t{}
  //!               == stdexec::completion_signatures<stdexec::set_value_t(int)>{});
  //! @endcode
  //!
  //! @see stdexec::get_completion_signatures
  //! @see stdexec::sender_in
  STDEXEC_MODULE_EXPORT
  template <class _CvSender, class... _Env>
    requires sender_in<_CvSender, _Env...>
  using completion_signatures_of_t = __completion_signatures_of_t<_CvSender, _Env...>;
#  endif
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
