/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *
 * Licensed under the Apache License, Version 2.0 with LLVM Exceptions (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#pragma once

#include <stdexec/execution.hpp>

#include <concepts>
#include <utility>

#include "schedulers.hpp"
#include "type_helpers.hpp"

// Put all the test utilities in an anonymous namespace to avoid ODR violations
namespace
{
  // A query that is not a forwarding query, so an adaptor does not pass it
  // on to the senders it connects
  struct private_query_t : ex::__query<private_query_t>
  {
    using ex::__query<private_query_t>::operator();
  };

  inline constexpr private_query_t private_query{};

  // What the environment of an operation said when it was started
  struct start_env_report
  {
    bool started             = false;
    bool has_start_scheduler = false;
    int  start_scheduler_id  = -1;  // -2: a start scheduler that is not a runtime_id_scheduler
    bool has_private_query   = false;
  };

  // A sender that completes inline with set_value(), after reporting what its
  // environment says about where it is started. (It can be an exit scope
  // sender.)
  struct start_env_probe
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    template <class Receiver>
    struct opstate : immovable
    {
      void start() & noexcept
      {
        auto&& env       = ex::get_env(rcvr_);
        using env_t      = decltype(env);
        report_->started = true;
        if constexpr (ex::__callable<ex::get_start_scheduler_t, env_t>)
        {
          auto sch                     = ex::get_start_scheduler(env);
          report_->has_start_scheduler = true;
          report_->start_scheduler_id  = -2;
          if constexpr (std::same_as<decltype(sch), runtime_id_scheduler>)
            report_->start_scheduler_id = sch.id_;
        }
        report_->has_private_query = ex::__callable<private_query_t, env_t>;
        ex::set_value(static_cast<Receiver&&>(rcvr_));
      }

      Receiver          rcvr_;
      start_env_report* report_;
    };

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver rcvr) const noexcept -> opstate<Receiver>
    {
      return {{}, static_cast<Receiver&&>(rcvr), report_};
    }

    start_env_report* report_;
  };

  // Completes inline with set_value(), and says that it completes on the
  // runtime_id_scheduler with the id. Connecting it does not throw.
  struct completes_on_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver rcvr) const noexcept -> runtime_id_scheduler_opstate<Receiver>
    {
      return {{}, static_cast<Receiver&&>(rcvr)};
    }

    [[nodiscard]]
    auto get_env() const noexcept -> runtime_id_scheduler_attrs
    {
      return {id_};
    }

    int id_;
  };

  inline auto completes_on(int id) -> completes_on_sender
  {
    return {id};
  }

  // Completes as the sender it adapts does, but says nothing about where
  template <class Sender>
  struct elsewhere_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures_of_t<Sender>;

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver rcvr) && noexcept(ex::__nothrow_connectable<Sender, Receiver>)
      -> ex::connect_result_t<Sender, Receiver>
    {
      return ex::connect(static_cast<Sender&&>(sndr_), static_cast<Receiver&&>(rcvr));
    }

    template <class Receiver>
    [[nodiscard]]
    auto
    connect(Receiver rcvr) const & noexcept(ex::__nothrow_connectable<Sender const &, Receiver>)
      -> ex::connect_result_t<Sender const &, Receiver>
    {
      return ex::connect(sndr_, static_cast<Receiver&&>(rcvr));
    }

    Sender sndr_;
  };

  template <class Sender>
  auto elsewhere(Sender sndr) -> elsewhere_sender<Sender>
  {
    return {std::move(sndr)};
  }

  // The environment of a receiver that is started on the runtime_id_scheduler
  // with the id
  inline auto start_env(int id)
  {
    return ex::prop{ex::get_start_scheduler, runtime_id_scheduler{id}};
  }

  // start_env(id), plus the private_query. This is built from a named prop on
  // purpose: clang 16 miscompiles env{prop{private_query, 7}, start_env(id)}
  // at -O0. It emits a getelementptr that uses its own result as its operand,
  // and then crashes in FastISel ("SmallVector unable to grow").
  inline auto start_env_with_private_query(int id)
  {
    auto query_prop = ex::prop{private_query, 7};
    return ex::env{query_prop, start_env(id)};
  }
}  // namespace
