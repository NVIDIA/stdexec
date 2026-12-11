/*
 * Copyright (c) 2024 NVIDIA Corporation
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

#include <exec/sequence.hpp>
#include <exec/sequence/ignore_all_values.hpp>
#include <exec/sequence/iterate.hpp>
#include <exec/sequence/transform_each.hpp>
#include <exec/sequence_senders.hpp>
#include <exec/static_thread_pool.hpp>
#include <test_common/non_completion_query.hpp>
#include <test_common/receivers.hpp>
#include <test_common/type_helpers.hpp>

#include <array>
#include <ranges>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <exception>
#  include <memory>
#endif

namespace
{
  struct big
  {
    std::unique_ptr<int[]> p{new int[1000]};

    big() = default;

    auto operator==(big const &) const noexcept -> bool
    {
      return true;
    }
  };

  struct connect_exception : std::exception
  {
    connect_exception() = default;

    [[nodiscard]]
    auto what() const noexcept -> char const * override
    {
      return "connect";
    }
  };

  struct throwing_connect
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    struct op
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept {}
    };

    [[nodiscard]]
    auto connect(ex::__ignore) const -> op
    {
      STDEXEC_THROW(connect_exception{});
    }
  };
}  // namespace

TEST_CASE("sequence produces a sender", "[sequence]")
{
  // The sequence algorithm with no arguments is equivalent to just().
  STATIC_REQUIRE(ex::sender_of<ex::__result_of<exec::sequence>, ex::set_value_t()>);

  auto s0 = exec::sequence(ex::just(42));
  static_assert(ex::__nothrow_connectable<decltype(s0), ex::__receiver_archetype<ex::env<>>>);
  STATIC_REQUIRE(ex::sender<decltype(s0)>);
  STATIC_REQUIRE(ex::sender_in<decltype(s0)>);
  check_val_types<ex::__mset<pack<int>>>(s0);
  // sequence with one argument doesn't add an exception_ptr error completion
  check_err_types<ex::__mset<>>(s0);
  check_sends_stopped<false>(s0);

  using env_t = ex::prop<ex::get_allocator_t, std::allocator<int>>;
  auto s1     = exec::sequence(ex::just_error(42), ex::read_env(ex::get_allocator));
  STATIC_REQUIRE(ex::sender<decltype(s1)>);
  STATIC_REQUIRE(ex::dependent_sender<decltype(s1)>);
  STATIC_REQUIRE(!ex::sender_in<decltype(s1)>);
  STATIC_REQUIRE(ex::sender_in<decltype(s1), env_t>);
  check_val_types<ex::__mset<>, env_t>(s1);
  check_err_types<ex::__mset<int>, env_t>(s1);
  check_sends_stopped<false, env_t>(s1);

  auto s2 = exec::sequence(ex::just(), ex::just(42));
  STATIC_REQUIRE(ex::sender<decltype(s2)>);
  STATIC_REQUIRE(!ex::sender_in<decltype(s2)>);
  STATIC_REQUIRE(ex::sender_in<decltype(s2), ex::env<>>);
  check_val_types<ex::__mset<pack<int>>>(s2);
  check_err_types<ex::__mset<>>(s2);
  check_sends_stopped<false>(s2);

  auto s3 = exec::sequence(ex::just(true), ex::just(42));
  STATIC_REQUIRE(ex::sender<decltype(s3)>);
  STATIC_REQUIRE(!ex::sender_in<decltype(s3)>);
  STATIC_REQUIRE(!ex::sender_in<decltype(s3), ex::env<>>);
}

TEST_CASE("sequence with one argument works", "[sequence]")
{
  SECTION("value completion")
  {
    auto sndr = exec::sequence(ex::just(42));
    auto op   = ex::connect(std::move(sndr), expect_value_receiver{42});
    ex::start(op);
  }
  SECTION("error completion")
  {
    auto sndr = exec::sequence(ex::just_error(42));
    auto op   = ex::connect(std::move(sndr), expect_error_receiver{42});
    ex::start(op);
  }
  SECTION("stopped completion")
  {
    auto sndr = exec::sequence(ex::just_stopped());
    auto op   = ex::connect(std::move(sndr), expect_stopped_receiver{});
    ex::start(op);
  }
}

TEST_CASE("sequence with two arguments works", "[sequence]")
{
  SECTION("value completion")
  {
    auto sndr = exec::sequence(ex::just(), ex::just(big{}, 4, 6, 8));
    auto op   = ex::connect(std::move(sndr), expect_value_receiver{big{}, 4, 6, 8});
    ex::start(op);
  }
  SECTION("error completion 1")
  {
    auto sndr = exec::sequence(ex::just_error(big{}), ex::just(big{}, 4, 6, 8));
    auto op   = ex::connect(std::move(sndr), expect_error_receiver{big{}});
    ex::start(op);
  }
  SECTION("error completion 2")
  {
    auto sndr = exec::sequence(ex::just(), ex::just_error(big{}));
    auto op   = ex::connect(std::move(sndr), expect_error_receiver{big{}});
    ex::start(op);
  }
  SECTION("stopped completion 1")
  {
    auto stop = ex::just(big{}) | ex::let_value([](auto &) { return ex::just_stopped(); });
    auto sndr = exec::sequence(std::move(stop), ex::just(big{}, 4, 6, 8));
    auto op   = ex::connect(std::move(sndr), expect_stopped_receiver{});
    ex::start(op);
  }
  SECTION("stopped completion 2")
  {
    auto stop = ex::just(big{}) | ex::let_value([](auto &) { return ex::just_stopped(); });
    auto sndr = exec::sequence(ex::just(), std::move(stop));
    auto op   = ex::connect(std::move(sndr), expect_stopped_receiver{});
    ex::start(op);
  }
}

namespace
{
  //! A value whose copy constructor may throw, but whose move constructor
  //! can't
  struct throwing_copy
  {
    throwing_copy() = default;

    // NOLINTNEXTLINE(modernize-use-equals-default)
    throwing_copy(throwing_copy const &) noexcept(false) {}

    throwing_copy(throwing_copy &&) noexcept = default;
  };
}  // namespace

TEST_CASE("connecting a sequence is noexcept unless moving or copying its children can throw",
          "[sequence]")
{
  using receiver_t = ex::__receiver_archetype<ex::env<>>;

  auto nothrow = exec::sequence(ex::just(), ex::just(42));
  STATIC_REQUIRE(ex::__nothrow_connectable<decltype(nothrow), receiver_t>);

  // Connecting the sequence stores its later senders: moved from an rvalue sequence, and
  // copied from an lvalue one.
  auto throwing = exec::sequence(ex::just(), ex::just(throwing_copy{}));
  STATIC_REQUIRE(ex::__nothrow_connectable<decltype(throwing), receiver_t>);
  STATIC_REQUIRE(!ex::__nothrow_connectable<decltype(throwing) const &, receiver_t>);
}

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
TEST_CASE("sequence with sender with throwing connect", "[sequence]")
{
  auto err  = std::make_exception_ptr(connect_exception{});
  auto sndr = exec::sequence(ex::just(), throwing_connect{}, ex::just(big{}, 42));
  check_err_types<ex::__mset<std::exception_ptr>, ex::env<>>(std::move(sndr));
  auto op = ex::connect(std::move(sndr), expect_error_receiver{err});
  ex::start(op);
}

TEST_CASE("sequence with sender with only first sender with throwing connect", "[sequence]")
{
  auto err  = std::make_exception_ptr(connect_exception{});
  auto sndr = exec::sequence(throwing_connect{}, ex::just());
  check_err_types<ex::__mset<>, ex::env<>>(sndr);
  CHECK_THROWS(ex::connect(std::move(sndr), empty_recv::recv0{}));
}
#endif  // !STDEXEC_NO_STD_EXCEPTIONS()

TEST_CASE("completion domain of a sequence of one sender", "[sequence]")
{
  exec::static_thread_pool pool{1};

  unsigned short int value = 0;

  auto sndr = exec::sequence(STDEXEC::schedule(pool.get_scheduler())
                             | STDEXEC::then([&]() noexcept { value = 42; }));

  static_assert(
    std::same_as<
      STDEXEC::__completion_domain_of_t<STDEXEC::set_value_t, decltype(sndr), STDEXEC::env<>>,
      experimental::execution::static_thread_pool::domain>);

  STDEXEC::sync_wait(std::move(sndr));

  CHECK(value == 42);
}

TEST_CASE("completion domain of a sequence of two senders", "[sequence]")
{
  exec::static_thread_pool pool{1};

  unsigned short int value_A = 0, value_B = 0;

  auto sndr = exec::sequence(STDEXEC::schedule(pool.get_scheduler())
                               | STDEXEC::then([&]() noexcept { value_A = 42; }),
                             STDEXEC::schedule(pool.get_scheduler())
                               | STDEXEC::then([&]() noexcept { value_B = 42; }));

  static_assert(
    std::same_as<
      STDEXEC::__completion_domain_of_t<STDEXEC::set_value_t, decltype(sndr), STDEXEC::env<>>,
      experimental::execution::static_thread_pool::domain>);

  STDEXEC::sync_wait(std::move(sndr));

  CHECK(value_A == 42);
  CHECK(value_B == 42);
}

namespace
{
  // A sender that says nothing about where it completes
  struct opaque_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    template <class Rcvr>
    struct op
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept
      {
        ex::set_value(static_cast<Rcvr &&>(rcvr_));
      }

      Rcvr rcvr_;
    };

    template <class Rcvr>
    auto connect(Rcvr rcvr) const -> op<Rcvr>
    {
      return op<Rcvr>{static_cast<Rcvr &&>(rcvr)};
    }
  };

  // A sender that completes with whether its receiver's environment says where it starts
  struct start_scheduler_probe
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t(bool)>;

    template <class Rcvr>
    struct op
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept
      {
        constexpr bool sees_start_scheduler = requires(ex::env_of_t<Rcvr> const &env) {
          ex::get_start_scheduler(env);
        };
        ex::set_value(static_cast<Rcvr &&>(rcvr_), bool{sees_start_scheduler});
      }

      Rcvr rcvr_;
    };

    template <class Rcvr>
    auto connect(Rcvr rcvr) const -> op<Rcvr>
    {
      return op<Rcvr>{static_cast<Rcvr &&>(rcvr)};
    }
  };

  template <class Sndr, class Env>
  concept has_value_completion_scheduler = requires(Sndr const &sndr, Env const &env) {
    ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(sndr), env);
  };
}  // namespace

// A sender in a sequence starts where the sender before it completed, which is where the
// sequence started only if the senders before it all complete where they start.
TEST_CASE("a sequence hides the receiver's start scheduler from a sender that may not start there",
          "[sequence]")
{
  ex::run_loop loop;
  auto         env = ex::prop{ex::get_start_scheduler, loop.get_scheduler()};
  using env_t      = decltype(env);

  // just() completes where it starts, which is not known after opaque_sender{}.
  static_assert(
    !has_value_completion_scheduler<decltype(exec::sequence(opaque_sender{}, ex::just())), env_t>);
  static_assert(!has_value_completion_scheduler<
                decltype(exec::sequence(opaque_sender{}, ex::just(), ex::just())),
                env_t>);
  static_assert(!has_value_completion_scheduler<
                decltype(exec::sequence(ex::just(), opaque_sender{}, ex::just())),
                env_t>);

  // After senders that complete where they start, it is where the sequence started.
  auto sndr = exec::sequence(ex::just(), ex::just(), ex::just());
  CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(sndr), env)
        == loop.get_scheduler());

  // At run time, the receiver's start scheduler is hidden from such a sender.
  auto [after_opaque] =
    ex::sync_wait(exec::sequence(opaque_sender{}, start_scheduler_probe{})).value();
  CHECK_FALSE(after_opaque);

  auto [after_opaque_and_just] =
    ex::sync_wait(exec::sequence(opaque_sender{}, ex::just(), start_scheduler_probe{})).value();
  CHECK_FALSE(after_opaque_and_just);

  auto [after_just] = ex::sync_wait(exec::sequence(ex::just(), start_scheduler_probe{})).value();
  CHECK(after_just);
}

TEST_CASE("sequence forwards non-completion queries to its last sender", "[sequence]")
{
  auto last = exec::sequence(ex::just(), test_common::non_completion_query_sender{});
  CHECK(test_common::non_completion_query(ex::get_env(last), 41) == 42);

  // The other senders do not answer them.
  auto first = exec::sequence(test_common::non_completion_query_sender{}, ex::just());
  STATIC_REQUIRE(
    !ex::__callable<test_common::non_completion_query_t, ex::env_of_t<decltype(first)>, int>);
}

TEST_CASE("a sequence whose last sender is a sequence sender is a sequence sender", "[sequence]")
{
  std::array values{1, 2, 3};

  // The last sender is the sequence's item source: its items are the
  // sequence's, and it is subscribed when the sequence is.
  auto seq = exec::sequence(ex::just(), exec::iterate(std::views::all(values)));
  STATIC_REQUIRE(exec::sequence_sender<decltype(seq)>);

  int sum = 0;
  ex::sync_wait(exec::ignore_all_values(
    exec::transform_each(std::move(seq), ex::then([&](int value) noexcept { sum += value; }))));
  CHECK(sum == 6);

  // A sequence whose last sender is not one is a plain sender.
  STATIC_REQUIRE(!ex::__sequence_sender_tagged<decltype(exec::sequence(ex::just(), ex::just()))>);
}
