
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

// NO include guard or `#pragma once` here (this file is included multiple
// times)

#if defined(STDEXEC_PROLOGUE_INCLUDED)
#  error                                                                                           \
    "<stdexec/__detail/__epilogue.hpp> must be included before <stdexec/__detail/__prologue.hpp> is included again"
#endif
#define STDEXEC_PROLOGUE_INCLUDED() 1

#include <stdexec/__detail/__config.hpp>

STDEXEC_PRAGMA_PUSH()

// we have some templates with internal linkage that may or may not be used; don't
// warn the user spuriously
STDEXEC_PRAGMA_IGNORE_GNU("-Wunused-template")

// Don't warn about C++23 and C++26 extensions
STDEXEC_PRAGMA_IGNORE_GNU("-Wc++23-extensions")
STDEXEC_PRAGMA_IGNORE_GNU("-Wc++26-extensions")

// Don't warn about missing braces during brace initialization in GNU compilers
STDEXEC_PRAGMA_IGNORE_GNU("-Wmissing-braces")

// STDEXEC_ASSERT in non-constexpr context trips these warnings on EDG-based compilers
STDEXEC_PRAGMA_IGNORE_EDG(is_constant_evaluated_in_nonconstexpr_context)
STDEXEC_PRAGMA_IGNORE_EDG(if_consteval_in_nonconstexpr_function)

// Ignore warnings about expressions that have no effect on EDG-based compilers
STDEXEC_PRAGMA_IGNORE_EDG(expr_has_no_effect)

// Ignore warnings about CUDA compilation with nvc++
STDEXEC_PRAGMA_IGNORE_EDG(cuda_compile)

// Ignore warnings about unused template function parameters on EDG-based compilers
// (E.g., []<class T>(/*T not used here*/) {})
STDEXEC_PRAGMA_IGNORE_EDG(not_used_in_template_function_params)

#if STDEXEC_NVCC()
// nvcc warns about every instantiation of a __host__ __device__ function template that
// calls a __host__ function, which stdexec's generic code does whenever it is used with
// host-only types. The call matters only if device code makes it (it traps).
STDEXEC_PRAGMA_IGNORE_EDG(20011)  // calling a __host__ function("f") from a __host__
                                  // __device__ function("g") is not allowed
STDEXEC_PRAGMA_IGNORE_EDG(20013)  // calling a constexpr __host__ function("f") from a
                                  // __host__ __device__ function("g") is not allowed
STDEXEC_PRAGMA_IGNORE_EDG(20014)  // calling a __host__ function from a __host__ __device__
                                  // function is not allowed
#endif

STDEXEC_PRAGMA_IGNORE_MSVC(4714)  // marked as __forceinline not inlined

// Windows.h macros:

#if defined(interface)
#  pragma push_macro("interface")
#  undef interface
#  define STDEXEC_POP_MACRO_interface
#endif  // defined(interface)

#if defined(min)
#  pragma push_macro("min")
#  undef min
#  define STDEXEC_POP_MACRO_min
#endif  // defined(min)

#if defined(max)
#  pragma push_macro("max")
#  undef max
#  define STDEXEC_POP_MACRO_max
#endif  // defined(max)

// sal.h on Windows

#if defined(__valid)
#  pragma push_macro("__valid")
#  undef __valid
#  define STDEXEC_POP_MACRO___valid
#endif  // defined(__valid)

#if defined(__callback)
#  pragma push_macro("__callback")
#  undef __callback
#  define STDEXEC_POP_MACRO___callback
#endif  // defined(__callback)
