/*
 * Copyright (c) 2023 Ben FrantzDale
 * Copyright (c) 2021-2023 Facebook, Inc. and its affiliates.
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

#include <exec/asio/asio_config.hpp>

#include "noexcept_boost_throw.hpp"  // IWYU pragma: keep

#include "../thread_pool_base.hpp"

#include "../../stdexec/__detail/__prologue.hpp"

namespace experimental::execution::asio
{
  class asio_thread_pool : public exec::thread_pool_base<asio_thread_pool>
  {
   public:
    asio_thread_pool()
      : pool_()
      , executor_(pool_.executor())
    {}

    explicit asio_thread_pool(uint32_t num_threads)
      : pool_(num_threads)
      , executor_(pool_.executor())
    {}

    ~asio_thread_pool() = default;

    // NOLINTNEXTLINE(bugprone-derived-method-shadowing-base-method)
    [[nodiscard]]
    auto available_parallelism() const -> std::uint32_t
    {
      return static_cast<std::uint32_t>(
        asio_impl::query(executor_, asio_impl::execution::occupancy));
    }

    [[nodiscard]]
    auto get_executor() const
    {
      return executor_;
    }

   private:
    friend struct ::exec::thread_pool_base<asio_thread_pool>;
    friend struct ::exec::thread_pool_access;

    [[nodiscard]]
    static constexpr auto forward_progress_guarantee() -> STDEXEC::forward_progress_guarantee
    {
      return STDEXEC::forward_progress_guarantee::parallel;
    }

    void enqueue(exec::_pool::_task_base* task, std::uint32_t tid = 0) noexcept
    {
      asio_impl::post(pool_, [task, tid] { task->execute_(task, /*tid=*/tid); });
    }

    asio_impl::thread_pool pool_;
    // Need to store implicitly the executor, thread_pool::executor() is not
    // const
    asio_impl::thread_pool::executor_type executor_;
  };
}  // namespace experimental::execution::asio

namespace exec = experimental::execution;

#include "../../stdexec/__detail/__epilogue.hpp"
