/*
 * Copyright (c) 2026 University of Liège
 * Copyright (c) 2026 NVIDIA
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

#include <stdexec/execution.hpp>

namespace ex = STDEXEC;

namespace
{
  struct domain_a
  {};

  struct domain_b
  {};

  // A scheduler in Domain that completes where it is started.
  template <class Domain>
  struct scheduler_in
  {
    using scheduler_concept = ex::scheduler_tag;

    struct attrs
    {
      [[nodiscard]]
      constexpr auto
      query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> scheduler_in
      {
        return {};
      }
    };

    template <class Receiver>
    struct opstate
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept
      {
        ex::set_value(std::move(rcvr_));
      }

      Receiver rcvr_;
    };

    struct sender
    {
      using sender_concept        = ex::sender_tag;
      using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

      template <class Receiver>
      [[nodiscard]]
      constexpr auto connect(Receiver rcvr) const -> opstate<Receiver>
      {
        return {std::move(rcvr)};
      }

      [[nodiscard]]
      constexpr auto get_env() const noexcept -> attrs
      {
        return {};
      }
    };

    [[nodiscard]]
    constexpr auto schedule() const noexcept -> sender
    {
      return {};
    }

    [[nodiscard]]
    constexpr auto query(ex::get_completion_domain_t<ex::set_value_t>) const noexcept -> Domain
    {
      return {};
    }

    auto operator==(scheduler_in const &) const noexcept -> bool = default;
  };
}  // namespace

auto main() -> int
{
  // The environment names a start scheduler in domain_a, and domain_b as its
  // domain.
  auto env = ex::env{ex::prop(ex::get_start_scheduler, scheduler_in<domain_a>()),
                     ex::prop(ex::get_domain, domain_b())};

  // build error: the environment's domain is not the domain of its start scheduler
  [[maybe_unused]]
  auto domain = ex::get_domain(env);
}
