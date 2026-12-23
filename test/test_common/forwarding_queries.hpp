/*
 * Copyright (c) 2026 NVIDIA Corporation
 *
 * Licensed under the Apache License, Version 2.0 with LLVM Exceptions
 * (the "License"); you may not use this file except in compliance with
 * the License. You may obtain a copy of the License at
 *
 *   https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <stdexec/execution.hpp>

namespace test_common
{
  namespace ex = STDEXEC;

  // A query that is forwarded to children, and one that is not
  struct fwd_query_t
    : ex::__query<fwd_query_t>
    , ex::forwarding_query_t
  {
    using ex::__query<fwd_query_t>::operator();
  };

  struct local_query_t : ex::__query<local_query_t>
  {
    using ex::__query<local_query_t>::operator();
  };

  inline constexpr fwd_query_t   fwd_query{};
  inline constexpr local_query_t local_query{};

  // An environment that answers both
  using fwd_and_local_env_t = ex::env<ex::prop<fwd_query_t, int>, ex::prop<local_query_t, int>>;
}  // namespace test_common
