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

#include <exec/sender_for.hpp>
#include <exec/start_detached.hpp>
#include <exec/static_thread_pool.hpp>
#include <test_common/constexpr.hpp>
#include <test_common/forwarding_queries.hpp>
#include <test_common/non_completion_query.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/type_helpers.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <chrono>  // IWYU pragma: keep for std::chrono_literals
#  include <exception>
#  include <stdexcept>
#endif

namespace ex = STDEXEC;

using namespace std::chrono_literals;

STDEXEC_PRAGMA_PUSH()
STDEXEC_PRAGMA_IGNORE_GNU("-Wunused-function")
STDEXEC_PRAGMA_IGNORE_GNU("-Wunneeded-internal-declaration")

namespace
{
#if STDEXEC_TEST_CONSTEXPR_NESTED_OPERATIONS()
  // starts_on's schedule operation completes through a receiver that points into the
  // starts_on operation
  static_assert(constexpr_connect_and_start(ex::starts_on(ex::inline_scheduler{}, ex::just(3)))
                == 3);
#endif

  TEST_CASE("starts_on returns a sender", "[adaptors][starts_on]")
  {
    auto snd = ex::starts_on(inline_scheduler{}, ex::just(13));
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("starts_on forwards non-completion queries", "[adaptors][starts_on]")
  {
    auto snd = ex::starts_on(inline_scheduler{}, test_common::non_completion_query_sender{});
    CHECK(test_common::non_completion_query(ex::get_env(snd), 41) == 42);
  }

  TEST_CASE("starts_on with environment returns a sender", "[adaptors][starts_on]")
  {
    auto snd = ex::starts_on(inline_scheduler{}, ex::just(13));
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("starts_on simple example", "[adaptors][starts_on]")
  {
    auto snd = ex::starts_on(inline_scheduler{}, ex::just(13));
    auto op  = ex::connect(std::move(snd), expect_value_receiver{13});
    ex::start(op);
    // The receiver checks if we receive the right value
  }

  TEST_CASE("starts_on calls the receiver when the scheduler dictates", "[adaptors][starts_on]")
  {
    int               recv_value{0};
    impulse_scheduler sched;
    auto              snd = ex::starts_on(sched, ex::just(13));
    auto              op  = ex::connect(std::move(snd), expect_value_receiver_ex{recv_value});
    ex::start(op);
    // Up until this point, the scheduler didn't start any task; no effect
    // expected
    CHECK(recv_value == 0);

    // Tell the scheduler to start executing one task
    sched.start_next();
    CHECK(recv_value == 13);
  }

  TEST_CASE("starts_on calls the given sender when the scheduler dictates", "[adaptors][starts_on]")
  {
    bool called{false};
    auto snd_base = ex::just()
                  | ex::then(
                      [&]() -> int
                      {
                        called = true;
                        return 19;
                      });

    int               recv_value{0};
    impulse_scheduler sched;
    auto              snd = ex::starts_on(sched, std::move(snd_base));
    auto              op  = ex::connect(std::move(snd), expect_value_receiver_ex{recv_value});
    ex::start(op);
    // Up until this point, the scheduler didn't start any task
    // The base sender shouldn't be started
    CHECK_FALSE(called);

    // Tell the scheduler to start executing one task
    sched.start_next();

    // Now the base sender is called, and a value is sent to the receiver
    CHECK(called);
    CHECK(recv_value == 19);
  }

  TEST_CASE("starts_on works when changing threads", "[adaptors][starts_on]")
  {
    exec::static_thread_pool pool{2};
    std::atomic<bool>        called{false};
    {
      // lunch some work on the thread pool
      ex::sender auto snd = ex::starts_on(pool.get_scheduler(), ex::just())
                          | ex::then([&] { called.store(true); });
      exec::start_detached(std::move(snd));
    }
    // wait for the work to be executed, with timeout
    // perform a poor-man's sync
    // NOTE: it's a shame that the `join` method in static_thread_pool is not public
    for (int i = 0; i < 1000 && !called.load(); i++)
      std::this_thread::sleep_for(1ms);
    // the work should be executed
    REQUIRE(called);
  }

  TEST_CASE("starts_on can be called with rvalue ref scheduler", "[adaptors][starts_on]")
  {
    auto snd = ex::starts_on(inline_scheduler{}, ex::just(13));
    auto op  = ex::connect(std::move(snd), expect_value_receiver{13});
    ex::start(op);
    // The receiver checks if we receive the right value
  }

  TEST_CASE("starts_on can be called with const ref scheduler", "[adaptors][starts_on]")
  {
    inline_scheduler const sched;
    auto                   snd = ex::starts_on(sched, ex::just(13));
    auto                   op  = ex::connect(std::move(snd), expect_value_receiver{13});
    ex::start(op);
    // The receiver checks if we receive the right value
  }

  TEST_CASE("starts_on can be called with ref scheduler", "[adaptors][starts_on]")
  {
    inline_scheduler sched;
    auto             snd = ex::starts_on(sched, ex::just(13));
    auto             op  = ex::connect(std::move(snd), expect_value_receiver{13});
    ex::start(op);
    // The receiver checks if we receive the right value
  }

  TEST_CASE("starts_on forwards set_error calls", "[adaptors][starts_on]")
  {
    error_scheduler<std::exception_ptr> sched{std::exception_ptr{}};
    auto                                snd = ex::starts_on(sched, ex::just(13));
    auto                                op  = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
    // The receiver checks if we receive an error
  }

  TEST_CASE("starts_on forwards set_error calls of other types", "[adaptors][starts_on]")
  {
    error_scheduler<std::string> sched{std::string{"error"}};
    auto                         snd = ex::starts_on(sched, ex::just(13));
    auto op = ex::connect(std::move(snd), expect_error_receiver{std::string{"error"}});
    ex::start(op);
    // The receiver checks if we receive an error
  }

  TEST_CASE("starts_on forwards set_stopped calls", "[adaptors][starts_on]")
  {
    stopped_scheduler sched{};
    auto              snd = ex::starts_on(sched, ex::just(13));
    auto              op  = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
    // The receiver checks if we receive the stopped signal
  }

  TEST_CASE("starts_on has the values_type corresponding to the given values",
            "[adaptors][starts_on]")
  {
    inline_scheduler sched{};

    check_val_types<ex::__mset<pack<int>>>(ex::starts_on(sched, ex::just(1)));
    check_val_types<ex::__mset<pack<int, double>>>(ex::starts_on(sched, ex::just(3, 0.14)));
    check_val_types<ex::__mset<pack<int, double, std::string>>>(
      ex::starts_on(sched, ex::just(3, 0.14, std::string{"pi"})));
  }

  TEST_CASE("starts_on keeps error_types from scheduler's sender", "[adaptors][starts_on]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{43};

    check_err_types<ex::__mset<>>(ex::starts_on(sched1, ex::just(1)));
    check_err_types<ex::__mset<std::exception_ptr>>(ex::starts_on(sched2, ex::just(2)));
    check_err_types<ex::__mset<int>>(ex::starts_on(sched3, ex::just(3)));
  }

  TEST_CASE("starts_on keeps sends_stopped from scheduler's sender", "[adaptors][starts_on]")
  {
    inline_scheduler  sched1{};
    error_scheduler   sched2{};
    stopped_scheduler sched3{};

    check_sends_stopped<false>(ex::starts_on(sched1, ex::just(1)));
    check_sends_stopped<true>(ex::starts_on(sched2, ex::just(2)));
    check_sends_stopped<true>(ex::starts_on(sched3, ex::just(3)));
  }

  // Return a different sender when we invoke this custom defined starts_on
  // implementation
  struct starts_on_test_domain
  {
    template <exec::sender_for<ex::starts_on_t> Sender>
    static auto transform_sender(STDEXEC::set_value_t, Sender &&, auto const &...)
    {
      return ex::just(std::string{"Hello, world!"});
    }
  };

  TEST_CASE("starts_on can be customized", "[adaptors][starts_on]")
  {
    // The customization will return a different value
    basic_inline_scheduler<starts_on_test_domain> sched;
    auto        snd = ex::starts_on(sched, ex::just(std::string{"world"}));
    std::string res;
    auto        op = ex::connect(std::move(snd), expect_value_receiver_ex{res});
    ex::start(op);
    REQUIRE(res == "Hello, world!");
  }

  struct move_checker
  {
    move_checker() noexcept = default;

    move_checker(move_checker const &other) noexcept
    {
      REQUIRE(other.valid);
      valid = true;
    }

    auto operator=(move_checker const &other) noexcept -> move_checker &
    {
      REQUIRE(other.valid);
      valid = true;
      return *this;
    }

    move_checker(move_checker &&other) noexcept
    {
      other.valid = false;
      valid       = true;
    }

    auto operator=(move_checker &&other) noexcept -> move_checker &
    {
      other.valid = false;
      valid       = true;
      return *this;
    }

   private:
    bool valid{true};
  };

  struct move_checking_inline_scheduler
  {
    using scheduler_concept = STDEXEC::scheduler_tag;

    [[nodiscard]]
    auto schedule() const noexcept
    {
      return sender{};
    }

    auto operator==(move_checking_inline_scheduler const &) const noexcept -> bool
    {
      return true;
    }

   private:
    template <typename Receiver>
    struct opstate : immovable
    {
      void start() & noexcept
      {
        ex::set_value(static_cast<Receiver &&>(rcvr_));
      }

      Receiver rcvr_;
    };

    struct sender
    {
      using sender_concept        = STDEXEC::sender_tag;
      using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

      template <typename Receiver>
      [[nodiscard]]
      auto connect(Receiver rcvr) const -> opstate<Receiver>
      {
        return {{}, static_cast<Receiver &&>(rcvr)};
      }

      [[nodiscard]]
      auto get_env() const noexcept
      {
        return sched_attrs(move_checking_inline_scheduler(), ex::set_value);
      }
    };

    move_checker mc_;
  };

  TEST_CASE("starts_on does not reference a moved-from scheduler", "[adaptors][starts_on]")
  {
    move_checking_inline_scheduler is;
    ex::sender auto                snd = ex::starts_on(is, ex::just()) | ex::then([] {});
    ex::sync_wait(std::move(snd));
  }

  // A sender that completes asynchronously on the same execution context that started it
  struct affine_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    struct attrs
    {
      template <class Tag, class... Env>
      static auto query(ex::__get_completion_behavior_t<Tag>, Env &&...) noexcept
      {
        return ex::__completion_behavior::__asynchronous_affine;
      }
    };

    template <class Receiver>
    static auto connect(Receiver rcvr) -> ex::connect_result_t<decltype(ex::just()), Receiver>
    {
      return ex::connect(ex::just(), static_cast<Receiver &&>(rcvr));
    }

    [[nodiscard]]
    static auto get_env() noexcept -> attrs
    {
      return {};
    }
  };

  TEST_CASE("starts_on completion domain agrees with its completion scheduler when the child "
            "completes where it starts",
            "[adaptors][starts_on]")
  {
    exec::static_thread_pool pool{1};
    auto                     sched = pool.get_scheduler();
    using sched_t                  = decltype(sched);
    using sched_domain_t =
      ex::__call_result_t<ex::get_completion_domain_t<ex::set_value_t>, sched_t, ex::env<>>;

    auto snd      = ex::starts_on(sched, affine_sender{});
    using attrs_t = ex::env_of_t<decltype(snd)>;

    using cmpl_sched_t =
      ex::__call_result_t<ex::get_completion_scheduler_t<ex::set_value_t>, attrs_t, ex::env<>>;
    using cmpl_domain_t =
      ex::__call_result_t<ex::get_completion_domain_t<ex::set_value_t>, attrs_t, ex::env<>>;
    STATIC_REQUIRE(std::same_as<cmpl_sched_t, sched_t>);
    STATIC_REQUIRE(std::same_as<cmpl_domain_t, sched_domain_t>);
    CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd), ex::env<>{}) == sched);

    ex::sync_wait(std::move(snd));
  }

  struct starts_on_attrs_domain
  {};

  struct id_scheduler;

  struct id_scheduler_attrs
  {
    [[nodiscard]]
    auto query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> id_scheduler;

    [[nodiscard]]
    auto
    query(ex::get_completion_domain_t<ex::set_value_t>) const noexcept -> starts_on_attrs_domain
    {
      return {};
    }

    int id_;
  };

  template <class Receiver>
  struct id_scheduler_opstate : immovable
  {
    void start() & noexcept
    {
      ex::set_value(static_cast<Receiver &&>(rcvr_));
    }

    Receiver rcvr_;
  };

  struct id_scheduler_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    template <class Receiver>
    [[nodiscard]]
    auto connect(Receiver rcvr) const -> id_scheduler_opstate<Receiver>
    {
      return {{}, static_cast<Receiver &&>(rcvr)};
    }

    [[nodiscard]]
    auto get_env() const noexcept -> id_scheduler_attrs
    {
      return {id_};
    }

    int id_;
  };

  //! A scheduler with a runtime identity. Its schedule sender's attributes
  //! mirror the scheduler's completion queries.
  struct id_scheduler
  {
    using scheduler_concept = ex::scheduler_tag;

    int id_;

    auto operator==(id_scheduler const &) const noexcept -> bool = default;

    [[nodiscard]]
    auto query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> id_scheduler
    {
      return *this;
    }

    [[nodiscard]]
    auto
    query(ex::get_completion_domain_t<ex::set_value_t>) const noexcept -> starts_on_attrs_domain
    {
      return {};
    }

    [[nodiscard]]
    auto schedule() const noexcept -> id_scheduler_sender
    {
      return {id_};
    }
  };

  inline auto
  id_scheduler_attrs::query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept
    -> id_scheduler
  {
    return id_scheduler{id_};
  }

  template <class Sender, class Tag>
  concept has_completion_scheduler = requires(Sender const &snd) {
    ex::get_completion_scheduler<Tag>(ex::get_env(snd));
  };

  template <class Sender, class Tag>
  concept has_completion_scheduler_with_env = requires(Sender const &snd) {
    ex::get_completion_scheduler<Tag>(ex::get_env(snd), ex::env<>{});
  };

  template <class Sender, class Tag>
  concept has_completion_domain = requires(Sender const &snd) {
    ex::get_env(snd).query(ex::get_completion_domain<Tag>);
  };

  TEST_CASE("starts_on's child sees the scheduler as its start scheduler", "[adaptors][starts_on]")
  {
    id_scheduler sched{42};
    auto [seen] =
      ex::sync_wait(ex::starts_on(sched, ex::read_env(ex::get_start_scheduler))).value();
    static_assert(std::same_as<decltype(seen), id_scheduler>);
    CHECK(seen.id_ == 42);
  }

  TEST_CASE("starts_on completion attributes can be queried without an environment",
            "[adaptors][starts_on]")
  {
    // These senders complete wherever they are started, so their completion
    // scheduler and domain come from the start scheduler that starts_on provides.
    // That must work whether or not an environment is passed to the query.
    id_scheduler sched{42};

    auto value   = ex::starts_on(sched, ex::just(1));
    auto error   = ex::starts_on(sched, ex::just_error(1));
    auto stopped = ex::starts_on(sched, ex::just_stopped());

    static_assert(has_completion_scheduler<decltype(value), ex::set_value_t>);
    static_assert(has_completion_scheduler<decltype(error), ex::set_error_t>);
    static_assert(has_completion_scheduler<decltype(stopped), ex::set_stopped_t>);
    static_assert(has_completion_scheduler_with_env<decltype(error), ex::set_error_t>);
    static_assert(has_completion_domain<decltype(value), ex::set_value_t>);
    static_assert(has_completion_domain<decltype(error), ex::set_error_t>);
    static_assert(has_completion_domain<decltype(stopped), ex::set_stopped_t>);

    CHECK(ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(value)).id_ == 42);
    CHECK(ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(error)).id_ == 42);
    CHECK(ex::get_completion_scheduler<ex::set_stopped_t>(ex::get_env(stopped)).id_ == 42);
    CHECK(ex::get_completion_scheduler<ex::set_error_t>(ex::get_env(error), ex::env<>{}).id_ == 42);

    auto domain = ex::get_env(error).query(ex::get_completion_domain<ex::set_error_t>);
    static_assert(std::same_as<decltype(domain), starts_on_attrs_domain>);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  struct throws_on_connect
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    template <class Receiver>
    auto connect(Receiver) const -> ex::connect_result_t<decltype(ex::just()), Receiver>
    {
      throw std::logic_error("connect");
    }
  };

  TEST_CASE("starts_on - connecting can throw if connecting the child can", "[adaptors][starts_on]")
  {
    // (The function is noexcept, so the exception can come only from connecting.)
    auto fn = []() noexcept
    {
      return ex::starts_on(inline_scheduler{}, throws_on_connect{});
    };
    using Sender = decltype(fn());
    STATIC_REQUIRE(!ex::__nothrow_connectable<Sender, ex::__receiver_archetype<ex::env<>>>);

    // So an algorithm that connects it when another sender completes reports the exception.
    using Let = decltype(ex::let_value(ex::just(), fn));
    STATIC_REQUIRE(ex::__mapply<ex::__mcontains<ex::set_error_t(std::exception_ptr)>,
                                ex::completion_signatures_of_t<Let, ex::env<>>>::value);
    CHECK_THROWS_AS(ex::sync_wait(ex::let_value(ex::just(), fn)), std::logic_error);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("starts_on gives its child the receiver's environment forwarded",
            "[adaptors][starts_on]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::starts_on(ex::inline_scheduler{}, ex::read_env(fwd_query));
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::starts_on(ex::inline_scheduler{}, ex::read_env(local_query));
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }
}  // namespace

STDEXEC_PRAGMA_POP()
