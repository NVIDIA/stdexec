/*
 * Copyright (c) 2022 Lucian Radu Teodorescu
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
#include <catch2/catch_all.hpp>

#include <stdexec/execution.hpp>

#include <test_common/receivers.hpp>

namespace ex = STDEXEC;

namespace
{
  struct gpu_domain
  {};

  struct thread_pool_domain : ex::default_domain
  {};

  struct parallel_runtime_domain : ex::default_domain
  {};

  template <class... Domains>
  using common_domain_t = ex::__common_domain_t<Domains...>;

  TEST_CASE("finding common domains", "[detail][domain]")
  {
    using common1 = common_domain_t<gpu_domain, gpu_domain>;
    STATIC_REQUIRE(std::same_as<common1, gpu_domain>);

    using common2 = common_domain_t<thread_pool_domain, parallel_runtime_domain>;
    STATIC_REQUIRE(std::same_as<common2, ex::default_domain>);

    using common3 = common_domain_t<gpu_domain, thread_pool_domain>;
    STATIC_REQUIRE(
      std::same_as<common3, ex::indeterminate_domain<gpu_domain, thread_pool_domain>>
      || std::same_as<common3, ex::indeterminate_domain<thread_pool_domain, gpu_domain>>);
  }

  struct domain_a
  {};

  struct domain_b
  {};

  struct domain_c
  {};

  // The domain that stands for a set of domains is the same type however the
  // set was put together.
  TEST_CASE("the common domain does not depend on the order of the domains", "[detail][domain]")
  {
    using expected_t = common_domain_t<domain_a, domain_b, domain_c>;
    STATIC_REQUIRE(ex::__is_instance_of<expected_t, ex::indeterminate_domain>);

    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<domain_a, domain_c, domain_b>>);
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<domain_b, domain_a, domain_c>>);
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<domain_c, domain_b, domain_a>>);
    STATIC_REQUIRE(
      std::same_as<expected_t, common_domain_t<domain_c, domain_a, domain_b, domain_a>>);
  }

  TEST_CASE("the common domain does not depend on how the domains are grouped", "[detail][domain]")
  {
    using expected_t = common_domain_t<domain_a, domain_b, domain_c>;
    using c_t        = ex::indeterminate_domain<domain_c>;
    using bc_t       = ex::indeterminate_domain<domain_b, domain_c>;
    using cb_t       = ex::indeterminate_domain<domain_c, domain_b>;

    // The fold of std::common_type finds a common type at each step here:
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<domain_a, c_t, domain_b>>);
    // and here it does not, at the first step:
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<domain_a, domain_b, c_t>>);

    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<domain_a, bc_t>>);
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<cb_t, domain_a>>);
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<bc_t, cb_t, domain_a>>);

    // An indeterminate_domain is never an argument of another.
    using nested_t = ex::indeterminate_domain<domain_a, ex::indeterminate_domain<domain_b, c_t>>;
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<nested_t, nested_t>>);
    STATIC_REQUIRE(std::same_as<expected_t, common_domain_t<nested_t, domain_a>>);
  }

  TEST_CASE("indeterminate_domain<> says that nothing is known, and absorbs other domains",
            "[detail][domain]")
  {
    STATIC_REQUIRE(std::same_as<ex::indeterminate_domain<>, ex::__detail::__make_domain_t<>>);
    STATIC_REQUIRE(std::same_as<ex::indeterminate_domain<>,
                                common_domain_t<domain_a, ex::indeterminate_domain<>, domain_b>>);
  }

  TEST_CASE("indeterminate_domains that name the same domains are the same domain",
            "[detail][domain]")
  {
    using ab_t = ex::indeterminate_domain<domain_a, domain_b>;
    using ba_t = ex::indeterminate_domain<domain_b, domain_a>;
    using ac_t = ex::indeterminate_domain<domain_a, domain_c>;

    STATIC_REQUIRE(ex::__detail::__same_domain_as<ab_t, ab_t>);
    STATIC_REQUIRE(ex::__detail::__same_domain_as<ab_t, ba_t>);
    STATIC_REQUIRE(!ex::__detail::__same_domain_as<ab_t, ac_t>);
    // A domain and the indeterminate_domain that names only it dispatch
    // differently, so they stay distinct.
    STATIC_REQUIRE(!ex::__detail::__same_domain_as<domain_a, ex::indeterminate_domain<domain_a>>);
  }

  // A scheduler whose domain is Domain.
  template <class Domain>
  struct domain_scheduler
  {
    using scheduler_concept = ex::scheduler_tag;

    struct attrs
    {
      [[nodiscard]]
      constexpr auto
      query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> domain_scheduler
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

    auto operator==(domain_scheduler const &) const noexcept -> bool = default;
  };

  TEST_CASE("when_all's completion domain does not depend on the order of its children",
            "[detail][domain]")
  {
    auto a = ex::schedule(domain_scheduler<domain_a>());
    auto b = ex::schedule(domain_scheduler<domain_b>());
    auto c = ex::schedule(domain_scheduler<domain_c>());

    using abc_t =
      ex::__completion_domain_of_t<ex::set_value_t, decltype(ex::when_all(a, b, c)), ex::env<>>;
    using cab_t =
      ex::__completion_domain_of_t<ex::set_value_t, decltype(ex::when_all(c, a, b)), ex::env<>>;
    using nested_t = ex::__completion_domain_of_t<ex::set_value_t,
                                                  decltype(ex::when_all(b, ex::when_all(c, a))),
                                                  ex::env<>>;
    STATIC_REQUIRE(ex::__is_instance_of<abc_t, ex::indeterminate_domain>);
    STATIC_REQUIRE(std::same_as<abc_t, cab_t>);
    STATIC_REQUIRE(std::same_as<abc_t, nested_t>);
  }
}  // namespace
