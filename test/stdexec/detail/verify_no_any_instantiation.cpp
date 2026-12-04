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

// `__any<_Interface>` is expensive to instantiate (tens of milliseconds each),
// so merely including <stdexec/execution.hpp> must not instantiate one. This
// translation unit turns any such instantiation into a hard error via a
// static_assert in the body of `__any`. It is compile-only and is not linked
// into any test executable; see the verify_no_any_instantiation OBJECT library
// in test/CMakeLists.txt.
//
// If this fails, a non-template class (or a non-dependent base class or
// member) names an `__any` specialization. Make the type a nested class of a
// class template with a dependent base, and expose it through an alias.

// Header-only mode (which the test build enables for every target) compiles the
// default parallel-scheduler implementation into the including TU. That
// implementation legitimately instantiates __any specializations, so check the
// normal mode, where it is built separately.
#undef STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY

#define STDEXEC_FORBID_ANY_INSTANTIATION
#include <stdexec/execution.hpp>
