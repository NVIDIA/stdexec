/*
 * Copyright (c) 2021-2022 NVIDIA Corporation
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

#include <exec/env.hpp>
#include <stdexec/execution.hpp>
#include <test_common/catch2.hpp>
#include <test_common/schedulers.hpp>

#include <type_traits>
#include <utility>

namespace
{
#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  struct missing_query : STDEXEC::__query<missing_query>
  {
    using STDEXEC::__query<missing_query>::operator();
  };

  struct default_move_error
  {};

  struct throwing_default
  {
    explicit throwing_default(bool* throw_on_move) noexcept
      : throw_on_move_{throw_on_move}
    {}

    throwing_default(throwing_default const &) noexcept = default;

    throwing_default(throwing_default&& other)  // NOLINT(bugprone-exception-escape)
      : throw_on_move_{other.throw_on_move_}
    {
      if (*throw_on_move_)
      {
        throw default_move_error{};  // NOLINT(bugprone-std-exception-baseclass)
      }
    }

    bool* throw_on_move_;
  };

  struct read_with_default_receiver
  {
    using receiver_concept = STDEXEC::receiver_tag;

    template <class _Value>
    [[maybe_unused]]
    void set_value(_Value&&) noexcept
    {}

    void set_error(std::exception_ptr) noexcept {}
    void set_stopped() noexcept {}

    [[nodiscard]]
    auto get_env() const noexcept -> STDEXEC::env<>
    {
      return {};
    }
  };
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  // Two dummy properties:
  constexpr struct Foo
    : STDEXEC::__query<Foo>
    , STDEXEC::forwarding_query_t
  {
    using STDEXEC::__query<Foo>::operator();
  } foo{};

  constexpr struct Bar : STDEXEC::__query<Bar>
  {
    static constexpr auto query(STDEXEC::forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  } bar{};

  TEST_CASE("Test make_env works", "[env]")
  {
    auto e = STDEXEC::prop{foo, 42};
    CHECK(foo(e) == 42);

    auto e2 = exec::make_env(e, STDEXEC::prop{bar, 43});
    CHECK(foo(e2) == 42);
    CHECK(bar(e2) == 43);

    auto e3 = exec::make_env(e2, STDEXEC::prop{foo, 44});
    CHECK(foo(e3) == 44);
    CHECK(bar(e3) == 43);

    auto e4 = exec::without(e3, foo);
    STATIC_REQUIRE(!std::invocable<Foo, decltype(e4)>);
    CHECK(bar(e4) == 43);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("read_with_default connect propagates default move exceptions", "[env]")
  {
    bool throw_on_move = false;
    auto sndr          = exec::read_with_default(missing_query{}, throwing_default{&throw_on_move});
    throw_on_move      = true;

    STATIC_REQUIRE_FALSE(noexcept(std::move(sndr).connect(read_with_default_receiver{})));
    // NOLINTNEXTLINE(bugprone-unused-return-value)
    CHECK_THROWS_AS(std::move(sndr).connect(read_with_default_receiver{}), default_move_error);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("without propagates environment move exceptions", "[env]")
  {
    struct missing_query : STDEXEC::__query<missing_query>
    {
      using STDEXEC::__query<missing_query>::operator();
    };

    struct without_move_error
    {};

    struct throwing_env
    {
      explicit throwing_env(bool* throw_on_move) noexcept
        : throw_on_move_{throw_on_move}
      {}

      throwing_env(throwing_env const & other) noexcept = default;

      throwing_env(throwing_env&& other)  // NOLINT(bugprone-exception-escape)
        : throw_on_move_{other.throw_on_move_}
      {
#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
        if (*throw_on_move_)
        {
          throw without_move_error{};  // NOLINT(bugprone-std-exception-baseclass)
        }
#endif
      }

      [[nodiscard]]
      int query(Foo) const noexcept
      {
        return 42;
      }

      bool* throw_on_move_;
    };

    bool         throw_on_move = false;
    throwing_env missing_env{&throw_on_move};
    throwing_env queried_env{&throw_on_move};

    STATIC_REQUIRE_FALSE(noexcept(exec::without(std::move(missing_env), missing_query{})));
    STATIC_REQUIRE_FALSE(noexcept(exec::without(std::move(queried_env), foo)));
    STATIC_REQUIRE(noexcept(exec::without(missing_env, missing_query{})));
    STATIC_REQUIRE(noexcept(exec::without(queried_env, foo)));

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
    throw_on_move = true;
    CHECK_THROWS_AS(exec::without(std::move(missing_env), missing_query{}), without_move_error);
    CHECK_THROWS_AS(exec::without(std::move(queried_env), foo), without_move_error);
#endif

    struct throwing_copy_error
    {};

    struct throwing_copy_env
    {
      explicit throwing_copy_env(bool* throw_on_copy) noexcept
        : throw_on_copy_{throw_on_copy}
      {}

      throwing_copy_env(throwing_copy_env const & other)
        : throw_on_copy_{other.throw_on_copy_}
      {
#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
        if (*throw_on_copy_)
        {
          throw throwing_copy_error{};  // NOLINT(bugprone-std-exception-baseclass)
        }
#endif
      }

      throwing_copy_env(throwing_copy_env&&) noexcept = default;

      bool* throw_on_copy_;
    };

    bool              throw_on_copy = false;
    throwing_copy_env copy_env{&throw_on_copy};

    STATIC_REQUIRE(
      std::is_same_v<decltype(exec::without(copy_env, missing_query{})), throwing_copy_env&>);
    STATIC_REQUIRE(noexcept(exec::without(copy_env, missing_query{})));

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
    throw_on_copy = true;
    auto&& result = exec::without(copy_env, missing_query{});
    CHECK(&result == &copy_env);
#endif
  }
  struct domain_a
  {};

  struct domain_b
  {};

  TEST_CASE("write_attrs overrides the attributes it inherits", "[env]")
  {
    using namespace STDEXEC;
    using sched_a_t = basic_inline_scheduler<domain_a>;
    using sched_b_t = basic_inline_scheduler<domain_b>;

    auto child = just(42) | continues_on(sched_a_t());

    // (A scheduler and its domain agree, as a sender's must)
    auto proclaimed = env{
      prop{get_completion_scheduler<set_value_t>, sched_b_t()},
      prop{   get_completion_domain<set_value_t>,  domain_b()}
    };

    SECTION("an attribute that is given replaces the child's")
    {
      auto sndr  = exec::write_attrs(child, proclaimed);
      auto attrs = get_env(sndr);
      static_assert(
        std::same_as<decltype(get_completion_scheduler<set_value_t>(attrs, env<>())), sched_b_t>);
      static_assert(
        std::same_as<decltype(get_completion_domain<set_value_t>(attrs, env<>())), domain_b>);
    }

    SECTION("an attribute that is not given is the child's")
    {
      auto sndr = exec::write_attrs(child, proclaimed);
      static_assert(__get_completion_behavior<set_value_t, decltype(sndr), env<>>()
                    == __get_completion_behavior<set_value_t, decltype(child), env<>>());
    }

    SECTION("a query of its own is answered by the attributes")
    {
      auto sndr = exec::write_attrs(child, prop{foo, 7});
      CHECK(foo(get_env(sndr)) == 7);
    }

    SECTION("the completions are the child's")
    {
      auto sndr = exec::write_attrs(child, prop{foo, 7});
      static_assert(set_equivalent<completion_signatures_of_t<decltype(sndr), env<>>,
                                   completion_signatures_of_t<decltype(child), env<>>>);
      auto [i] = *sync_wait(std::move(sndr));
      CHECK(i == 42);
    }

    SECTION("the closure form")
    {
      auto sndr = child | exec::write_attrs(prop{foo, 7});
      CHECK(foo(get_env(sndr)) == 7);
    }
  }

  TEST_CASE("read_with_default reads the environment, or sends the default", "[env]")
  {
    using namespace STDEXEC;

    auto sndr = exec::read_with_default(foo, std::string("default"));

    SECTION("the environment has an answer")
    {
      using env_t = env<prop<Foo, int>>;
      static_assert(set_equivalent<completion_signatures_of_t<decltype(sndr), env_t>,
                                   completion_signatures<set_value_t(int const &)>>);
      auto [i] = *sync_wait(write_env(sndr, prop{foo, 42}));
      CHECK(i == 42);
    }

    SECTION("the environment has none")
    {
      static_assert(set_equivalent<completion_signatures_of_t<decltype(sndr), env<>>,
                                   completion_signatures<set_value_t(std::string)>>);
      auto [s] = *sync_wait(std::move(sndr));
      CHECK(s == "default");
    }

    SECTION("it depends on the environment")
    {
      static_assert(!sender_in<decltype(sndr)>);
    }
  }

}  // namespace
