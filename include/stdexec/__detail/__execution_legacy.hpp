/*
 * Copyright (c) 2025 Lucian Radu Teodorescu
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

// When building the module, std::execution's policies come from `import std;`.
#if !STDEXEC_NO_STDCPP_EXECUTION_POLICY() && !STDEXEC_USE_MODULES()
#  if __has_include(<execution_policy>)  // See https://wg21.link/P4470
#    include <execution_policy>          // IWYU pragma: keep
#  elif STDEXEC_NVHPC()
#    if defined(_NVHPC_STDEXEC_INCLUDE_IN_PROGRESS)
// This was included indirectly from NVHPC's <execution> or <stop_token>.
// Including <executon> will either be a no-op or will define the execution
// policies without re-including anything from stdexec.
#      include <execution>  // IWYU pragma: keep
#    else
// NVHPC's <execution> re-includes <stdexec/execution.hpp>. Including that from
// here, while headers such as __bulk.hpp are only partially parsed, creates an
// include cycle that leaves those headers' contents undefined for the headers
// pulled in by the cycle. Suppress NVHPC's stdexec include; it is still honored
// the next time <execution> is included.
#      define _NVHPC_STDEXEC_INCLUDE_IN_PROGRESS
#      include <execution>  // IWYU pragma: keep
#      undef _NVHPC_STDEXEC_INCLUDE_IN_PROGRESS
#    endif
#  elif defined(__GLIBCXX__) && __has_include(<pstl/execution_defs.h>)
// libstdc++'s <execution> drags in the entire parallel-algorithms machinery
// (about half a second of parse time). All we need are the policy types, which
// live in this small header. User code that wants std::execution::par to work
// with the standard algorithms must still include <execution>, as always; it
// will find the same policy types.
#    include <pstl/execution_defs.h>  // IWYU pragma: keep
// Until GCC 17 that header defines the policies in __pstl::execution. Since the
// oneDPL rebase it defines them directly in std::execution. Check its include
// guard rather than _GLIBCXX_RELEASE, as GCC 17 snapshots have had both.
#    if defined(_PSTL_EXECUTION_POLICY_DEFS_H)
#      define STDEXEC_PSTL_POLICIES_FROM_EXECUTION_DEFS 1
#    endif
#  else
#    include <execution>  // IWYU pragma: keep
#  endif
#endif

#include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{

#if !STDEXEC_NO_STDCPP_EXECUTION_POLICY()

  // Import the execution policies from std::execution. The __policy namespace
  // is used to avoid name clashes if the macro STDEXEC expands to
  // std::execution.
  namespace __policy
  {
#  if STDEXEC_PSTL_POLICIES_FROM_EXECUTION_DEFS
#    define STDEXEC_PSTL_NS ::__pstl::execution
#  else
#    define STDEXEC_PSTL_NS ::std::execution
#  endif
    using STDEXEC_PSTL_NS::sequenced_policy;
    using STDEXEC_PSTL_NS::parallel_policy;
    using STDEXEC_PSTL_NS::parallel_unsequenced_policy;

    using STDEXEC_PSTL_NS::seq;
    using STDEXEC_PSTL_NS::par;
    using STDEXEC_PSTL_NS::par_unseq;

#  if STDEXEC_PSTL_POLICIES_FROM_EXECUTION_DEFS
    using ::__pstl::execution::is_execution_policy_v;
    using ::__pstl::execution::is_execution_policy;
#  else
    using std::is_execution_policy_v;
    using std::is_execution_policy;
#  endif
#  undef STDEXEC_PSTL_NS
  }  // namespace __policy

  STDEXEC_MODULE_EXPORT
  using namespace __policy;

#else

  STDEXEC_MODULE_EXPORT
  struct sequenced_policy
  {};
  STDEXEC_MODULE_EXPORT
  struct parallel_policy
  {};
  STDEXEC_MODULE_EXPORT
  struct parallel_unsequenced_policy
  {};

  STDEXEC_MODULE_EXPORT
  STDEXEC_GLOBAL_CONSTANT sequenced_policy seq{};
  STDEXEC_MODULE_EXPORT
  STDEXEC_GLOBAL_CONSTANT parallel_policy par{};
  STDEXEC_MODULE_EXPORT
  STDEXEC_GLOBAL_CONSTANT parallel_unsequenced_policy par_unseq{};

  template <typename>
  inline constexpr bool is_execution_policy_v = false;

  template <>
  inline constexpr bool is_execution_policy_v<sequenced_policy> = true;

  template <>
  inline constexpr bool is_execution_policy_v<parallel_policy> = true;

  template <>
  inline constexpr bool is_execution_policy_v<parallel_unsequenced_policy> = true;

  template <class _T>
  struct is_execution_policy : std::bool_constant<is_execution_policy_v<_T>>
  {};

#endif

#if !STDEXEC_NO_STDCPP_UNSEQUENCED_EXECUTION_POLICY()

  namespace __policy
  {
#  if STDEXEC_PSTL_POLICIES_FROM_EXECUTION_DEFS
    using ::__pstl::execution::unsequenced_policy;
    using ::__pstl::execution::unseq;
#  else
    using std::execution::unsequenced_policy;
    using std::execution::unseq;
#  endif
  }  // namespace __policy

  using namespace __policy;

#else

  struct unsequenced_policy
  {};

  STDEXEC_MODULE_EXPORT_AUTHORING
  STDEXEC_GLOBAL_CONSTANT unsequenced_policy unseq{};

  template <>
  inline constexpr bool is_execution_policy_v<unsequenced_policy> = true;

#endif

}  // namespace STDEXEC

#include "__epilogue.hpp"
