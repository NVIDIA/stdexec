/*
 * Copyright (c) 2022 Lucian Radu Teodorescu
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

#include <exec/ensure_started.hpp>
#include <exec/sender_for.hpp>
#include <exec/split.hpp>
#include <exec/static_thread_pool.hpp>
#include <stdexec/execution.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#include <test_common/catch2.hpp>

#include <memory>
#if __has_include(<stop_token>)
#  include <stop_token>
#endif

namespace ex = STDEXEC;

// a sender that type-checks on its own, or whose completions depend on its environment
template <class Sndr>
inline constexpr bool is_well_formed_v = ex::sender_in<Sndr> || ex::dependent_sender<Sndr>;

using namespace std::chrono_literals;

namespace
{

  // A query whose answer a move of the environment takes away
  struct get_probe_t
  {
    template <class Env>
      requires ex::__queryable_with<Env, get_probe_t>
    auto operator()(Env const &env) const noexcept
    {
      return env.query(*this);
    }
  };

  inline constexpr get_probe_t get_probe{};

  // A domain that records what the environment says when it customizes the sender that
  // split or ensure_started makes
  struct probe_domain : ex::default_domain
  {
    template <class Sender, class Env>
      requires exec::sender_for<Sender, exec::split_t>
            || exec::sender_for<Sender, exec::ensure_started_t>
    static auto transform_sender(ex::set_value_t, Sender &&sndr, Env const &env)
    {
      auto const probe = get_probe(env);
      seen             = probe ? *probe : -1;
      return ex::tag_of_t<Sender>::transform_sender(ex::set_value,
                                                    static_cast<Sender &&>(sndr),
                                                    env);
    }

    using ex::default_domain::transform_sender;

    inline static int seen = 0;
  };

  // Completes with no values, in probe_domain
  struct probe_sender
  {
    using sender_concept        = ex::sender_tag;
    using completion_signatures = ex::completion_signatures<ex::set_value_t()>;

    struct attrs
    {
      [[nodiscard]]
      static constexpr auto
      query(ex::get_completion_domain_t<ex::set_value_t>) noexcept -> probe_domain
      {
        return {};
      }
    };

    template <class Receiver>
    struct operation
    {
      Receiver rcvr_;

      void start() & noexcept
      {
        ex::set_value(static_cast<Receiver &&>(rcvr_));
      }
    };

    template <class Receiver>
    auto connect(Receiver rcvr) const noexcept -> operation<Receiver>
    {
      return {static_cast<Receiver &&>(rcvr)};
    }

    [[nodiscard]]
    auto get_env() const noexcept -> attrs
    {
      return {};
    }
  };

  TEST_CASE("split and ensure_started give transform_sender the environment they get",
            "[adaptors][split][ensure_started]")
  {
    probe_domain::seen = 0;
    auto snd1 = exec::split(probe_sender{}, ex::prop{get_probe, std::make_shared<int>(42)});
    CHECK(probe_domain::seen == 42);
    auto op1 = ex::connect(std::move(snd1), expect_void_receiver{});
    ex::start(op1);

    probe_domain::seen = 0;
    auto snd2          = exec::ensure_started(probe_sender{},
                                     ex::prop{get_probe, std::make_shared<int>(42)});
    CHECK(probe_domain::seen == 42);
    auto op2 = ex::connect(std::move(snd2), expect_void_receiver{});
    ex::start(op2);
  }

  // Completes with a value in value_domain, or with an error in error_domain. Copying its
  // value can throw.
  struct value_domain : ex::default_domain
  {};

  struct error_domain
  {};

  struct throwing_copy
  {
    throwing_copy() = default;

    throwing_copy(throwing_copy const &) noexcept(false) {}
  };

  struct two_domain_sender
  {
    using sender_concept = ex::sender_tag;
    using completion_signatures =
      ex::completion_signatures<ex::set_value_t(throwing_copy), ex::set_error_t(int)>;

    struct attrs
    {
      [[nodiscard]]
      static constexpr auto
      query(ex::get_completion_domain_t<ex::set_value_t>) noexcept -> value_domain
      {
        return {};
      }

      [[nodiscard]]
      static constexpr auto
      query(ex::get_completion_domain_t<ex::set_error_t>) noexcept -> error_domain
      {
        return {};
      }
    };

    template <class Receiver>
    struct operation
    {
      Receiver rcvr_;

      void start() & noexcept
      {
        ex::set_value(static_cast<Receiver &&>(rcvr_), throwing_copy{});
      }
    };

    template <class Receiver>
    auto connect(Receiver rcvr) const noexcept -> operation<Receiver>
    {
      return {static_cast<Receiver &&>(rcvr)};
    }

    [[nodiscard]]
    auto get_env() const noexcept -> attrs
    {
      return {};
    }
  };

  template <class Domain, class Domains>
  constexpr bool has_domain = std::same_as<Domain, Domains>;

  template <class Domain, class... Domains>
  constexpr bool has_domain<Domain, ex::indeterminate_domain<Domains...>> =
    (std::same_as<Domain, Domains> || ...);

  TEST_CASE("split's errors can complete where its child completes with a value",
            "[adaptors][split]")
  {
    // An operation that waits for the shared operation receives an exception from copying
    // the child's value where the child completes with the value. So the errors of split
    // can complete in the child's value domain, not only in its error domain.
    auto snd     = exec::split(two_domain_sender{});
    using env_t  = ex::prop<ex::get_stop_token_t, ex::inplace_stop_token>;
    using domain = decltype(ex::get_completion_domain<ex::set_error_t>(ex::get_env(snd), env_t{}));
    STATIC_REQUIRE(has_domain<error_domain, domain>);
    STATIC_REQUIRE(has_domain<value_domain, domain>);
  }

  TEST_CASE("split returns a sender", "[adaptors][split]")
  {
    auto snd  = exec::split(ex::just(19));
    using Snd = decltype(snd);
    static_assert(ex::enable_sender<Snd>);
    static_assert(ex::sender<Snd>);
    (void) snd;
  }

  TEST_CASE("split with environment returns a sender", "[adaptors][split]")
  {
    auto snd  = exec::split(ex::just(19));
    using Snd = decltype(snd);
    static_assert(ex::enable_sender<Snd>);
    static_assert(ex::sender_in<Snd, ex::env<>>);
    (void) snd;
  }

  TEST_CASE("split simple example", "[adaptors][split]")
  {
    auto snd = exec::split(ex::just(19));
    auto op1 = ex::connect(snd, expect_value_receiver{19});
    auto op2 = ex::connect(snd, expect_value_receiver{19});
    ex::start(op1);
    ex::start(op2);
    // The receiver will ensure that the right value is produced
  }

  TEST_CASE("split executes predecessor sender once", "[adaptors][split]")
  {
    SECTION("when parameters are passed")
    {
      int  counter{};
      auto snd = exec::split(ex::just()
                             | ex::then(
                               [&]
                               {
                                 counter++;
                                 return counter;
                               }));
      auto op1 = ex::connect(snd, expect_value_receiver{1});
      auto op2 = ex::connect(snd, expect_value_receiver{1});
      REQUIRE(counter == 0);
      ex::start(op1);
      REQUIRE(counter == 1);
      ex::start(op2);
      // The receiver will ensure that the right value is produced
      REQUIRE(counter == 1);
    }

    SECTION("without parameters")
    {
      int  counter{};
      auto snd = exec::split(ex::just() | ex::then([&] { counter++; }));
      ex::sync_wait(snd | ex::then([] {}));
      ex::sync_wait(snd | ex::then([] {}));
      REQUIRE(counter == 1);
    }
  }

  TEST_CASE("split passes lvalue references", "[adaptors][split]")
  {
    auto split    = exec::split(ex::just(42));
    using split_t = decltype(split);
    using value_t = ex::value_types_of_t<split_t, ex::env<>, pack, ex::__mmake_set>;
    static_assert(ex::__mset_eq<value_t, ex::__mset<pack<int const &>>>);

    auto then = split
              | ex::then(
                  [](int const &cval)
                  {
                    int      &val      = const_cast<int &>(cval);
                    int const prev_val = val;
                    val /= 2;
                    return prev_val;
                  });

    auto op1 = ex::connect(std::move(then), expect_value_receiver{42});
    auto op2 = ex::connect(split, expect_value_receiver{21});
    ex::start(op1);
    ex::start(op2);
    // The receiver will ensure that the right value is produced
  }

  TEST_CASE("split forwards errors", "[adaptors][split]")
  {
    SECTION("of exception_ptr type")
    {
      auto split    = exec::split(ex::just_error(std::exception_ptr{}));
      using split_t = decltype(split);
      using error_t = ex::error_types_of_t<split_t, ex::env<>, ex::__mmake_set>;
      static_assert(ex::__mset_eq<error_t, ex::__mset<std::exception_ptr const &>>);

      auto op = ex::connect(split, expect_error_receiver{});
      ex::start(op);
      // The receiver will ensure that the right value is produced
    }

    SECTION("of any type")
    {
      auto split    = exec::split(ex::just_error(42));
      using split_t = decltype(split);
      using error_t = ex::error_types_of_t<split_t, ex::env<>, ex::__mmake_set>;
      static_assert(ex::__mset_eq<error_t, ex::__mset<std::exception_ptr const &, int const &>>);

      auto op = ex::connect(split, expect_error_receiver<int>{});
      ex::start(op);
    }
  }

  TEST_CASE("split forwards stop signal", "[adaptors][split]")
  {
    auto split    = exec::split(ex::just_stopped());
    using split_t = decltype(split);
    static_assert(ex::sends_stopped<split_t, ex::env<>>);

    auto op = ex::connect(split, expect_stopped_receiver{});
    ex::start(op);
    // The receiver will ensure that the right value is produced
  }

  TEST_CASE("split forwards external stop signal (1)", "[adaptors][split]")
  {
    ex::inplace_stop_source ssource;
    bool                    called = false;
    int                     counter{};
    auto                    split = exec::split(ex::just() | ex::then([&] { called = true; }));
    auto                    sndr  = ex::write_env(ex::upon_stopped(std::move(split),
                                               [&]
                                               {
                                                 ++counter;
                                                 return 42;
                                               }),
                              ex::prop{ex::get_stop_token, ssource.get_token()});
    auto                    op1   = ex::connect(sndr, expect_value_receiver{42});
    auto                    op2   = ex::connect(std::move(sndr), expect_value_receiver{42});
    ssource.request_stop();
    CHECK(counter == 0);
    ex::start(op1);
    CHECK(counter == 1);
    CHECK(!called);
    ex::start(op2);
    CHECK(counter == 2);
    CHECK(!called);
  }

  TEST_CASE("split forwards external stop signal (2)", "[adaptors][split]")
  {
    ex::inplace_stop_source ssource;
    bool                    called = false;
    int                     counter{};
    auto                    split = exec::split(ex::just()
                             | ex::then(
                               [&]
                               {
                                 called = true;
                                 return 7;
                               }));
    auto                    sndr  = ex::write_env(ex::upon_stopped(std::move(split),
                                               [&]
                                               {
                                                 ++counter;
                                                 return 42;
                                               }),
                              ex::prop{ex::get_stop_token, ssource.get_token()});
    auto                    op1   = ex::connect(sndr, expect_value_receiver{7});
    auto                    op2   = ex::connect(sndr, expect_value_receiver{42});
    REQUIRE(counter == 0);
    ex::start(op1);  // operation starts and finishes.
    REQUIRE(counter == 0);
    REQUIRE(called);
    ssource.request_stop();
    ex::start(op2);  // operation completes immediately with stopped.
    REQUIRE(counter == 1);
  }

  TEST_CASE("split forwards external stop signal (3)", "[adaptors][split]")
  {
    impulse_scheduler       sched;
    ex::inplace_stop_source ssource;
    bool                    called = false;
    int                     counter{};
    auto                    split = exec::split(ex::starts_on(sched,
                                           ex::just()
                                             | ex::then(
                                               [&]
                                               {
                                                 called = true;
                                                 return 7;
                                               })));
    auto                    sndr  = ex::write_env(ex::upon_stopped(std::move(split),
                                               [&]
                                               {
                                                 ++counter;
                                                 return 42;
                                               }),
                              ex::prop{ex::get_stop_token, ssource.get_token()});
    auto                    op1   = ex::connect(sndr, expect_value_receiver{42});
    auto                    op2   = ex::connect(std::move(sndr), expect_value_receiver{42});
    REQUIRE(counter == 0);
    ex::start(op1);  // puts a unit of work on the impulse_scheduler and
                     // op1 into the list of waiting operations.
    REQUIRE(counter == 0);
    REQUIRE(!called);
    ssource.request_stop();  // This executes op1's stop callback, which
                             // completes op1 with "stopped". counter == 1
    REQUIRE(counter == 1);
    ex::start(op2);  // Should immediately call set_stopped without getting
                     // added to the list of waiting operations. counter == 2
    REQUIRE(counter == 2);
    REQUIRE(!called);
    sched.start_next();  // Impulse scheduler notices stop has been requested
                         // and completes the underlying operation
                         // (just | then(...)) with "stopped".
    REQUIRE(counter == 2);
    REQUIRE(!called);
  }

  TEST_CASE("split forwards external stop signal (4)", "[adaptors][split]")
  {
    impulse_scheduler       sched;
    ex::inplace_stop_source ssource;
    bool                    called = false;
    int                     counter{};
    auto                    split = exec::split(ex::just()
                             | ex::then(
                               [&]
                               {
                                 called = true;
                                 return 7;
                               }));
    auto                    sndr1 = ex::starts_on(
      sched,
      ex::upon_stopped(ex::write_env(split, ex::prop{ex::get_stop_token, ssource.get_token()}),
                       [&]
                       {
                         ++counter;
                         return 42;
                       }));
    auto sndr2 = ex::write_env(ex::starts_on(sched,
                                             ex::upon_stopped(std::move(split),
                                                              [&]
                                                              {
                                                                ++counter;
                                                                return 42;
                                                              })),
                               ex::prop{ex::get_stop_token, ssource.get_token()});
    auto op1   = ex::connect(std::move(sndr1), expect_value_receiver{7});
    auto op2   = ex::connect(std::move(sndr2), expect_stopped_receiver{});
    REQUIRE(counter == 0);
    ex::start(op1);  // puts a unit of work on the impulse_scheduler.
    REQUIRE(counter == 0);
    REQUIRE(!called);
    sched.start_next();  // Impulse scheduler starts split sender, which
                         // completes with 7.
    REQUIRE(counter == 0);
    REQUIRE(called);
    ex::start(op2);  // puts another unit of work on the impulse_scheduler
    REQUIRE(counter == 0);
    ssource.request_stop();
    sched.start_next();  // Impulse scheduler notices stop has been
                         // requested and "stops" the work.
    REQUIRE(counter == 0);
  }

  TEST_CASE("split forwards results from a different thread", "[adaptors][split]")
  {
    exec::static_thread_pool pool{1};
    auto                     split = ex::schedule(pool.get_scheduler())
               | ex::then(
                   []
                   {
                     std::this_thread::sleep_for(1ms);
                     return 42;
                   })
               | exec::split();

    auto [val] = ex::sync_wait(split).value();
    REQUIRE(val == 42);
  }

  TEST_CASE("split is thread-safe", "[adaptors][split]")
  {
    exec::static_thread_pool pool{1};

    std::mt19937_64                 eng{std::random_device{}()};  // or seed however you want
    std::uniform_int_distribution<> dist{0, 1000};

    auto split = ex::just(std::chrono::microseconds{dist(eng)})
               | ex::continues_on(pool.get_scheduler())
               | ex::then(
                   [](std::chrono::microseconds delay)
                   {
                     std::this_thread::sleep_for(delay);
                     return 42;
                   })
               | exec::split();

    unsigned const                               n_threads = std::thread::hardware_concurrency();
    std::vector<std::thread>                     threads(n_threads);
    std::vector<int>                             thread_results(n_threads, 0);
    std::vector<std::chrono::microseconds> const delays = [&]
    {
      std::vector<std::chrono::microseconds> thread_delay(n_threads);
      for (unsigned tid = 0; tid < n_threads; tid++)
      {
        thread_delay[tid] = std::chrono::microseconds{dist(eng)};
      }
      return thread_delay;
    }();
    for (unsigned tid = 0; tid < n_threads; tid++)
    {
      threads[tid] = std::thread(
        [&split, &delays, &thread_results, tid]
        {
          inline_scheduler scheduler{};

          std::this_thread::sleep_for(delays[tid]);
          auto [val] = ex::sync_wait(split | ex::continues_on(scheduler)
                                     | ex::then([](int v) { return v; }))
                         .value();
          thread_results[tid] = val;
        });
    }
    for (unsigned tid = 0; tid < n_threads; tid++)
    {
      threads[tid].join();
      REQUIRE(thread_results[tid] == 42);
    }
  }

  TEST_CASE("split can be an rvalue", "[adaptors][split]")
  {
    auto [val] =
      ex::sync_wait(ex::just(42) | exec::split() | ex::then([](int v) { return v; })).value();

    REQUIRE(val == 42);
  }

  struct move_only_type
  {
    move_only_type()
      : val(0)
    {}

    move_only_type(int v)
      : val(v)
    {}

    move_only_type(move_only_type &&) = default;
    int val;
  };

  struct copy_and_movable_type
  {
    copy_and_movable_type(int v)
      : val(v)
    {}

    int val;
  };

  TEST_CASE("split into then", "[adaptors][split]")
  {
    SECTION("split with move only input sender of temporary")
    {
      auto snd = exec::split(ex::just(move_only_type{0})) | ex::then([](move_only_type const &) {});
      ex::sync_wait(std::move(snd));
    }

    SECTION("split with move only input sender by moving in")
    {
      auto snd0 = ex::just(move_only_type{});
      auto snd  = exec::split(std::move(snd0)) | ex::then([](move_only_type const &) {});
      ex::sync_wait(snd);
    }

    SECTION("split with copyable rvalue input sender")
    {
      auto snd = exec::split(ex::just(copy_and_movable_type{0}))
               | ex::then([](copy_and_movable_type const &) {});
      ex::sync_wait(snd);
    }

    SECTION("split with copyable lvalue input sender")
    {
      auto snd0 = ex::just(copy_and_movable_type{0});
      auto snd  = exec::split(snd0) | ex::then([](copy_and_movable_type const &) {});
      ex::sync_wait(snd);
    }

    SECTION("lvalue split move only sender")
    {
      auto multishot = exec::split(ex::just(move_only_type{0}));
      auto snd       = multishot | ex::then([](move_only_type const &) {});

      REQUIRE(ex::sender_of<decltype(multishot), ex::set_value_t(move_only_type const &)>);
      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(move_only_type)>);
      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(move_only_type &)>);
      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(move_only_type &&)>);

      ex::sync_wait(snd);
    }

    SECTION("lvalue split copyable sender")
    {
      auto multishot = exec::split(ex::just(copy_and_movable_type{0}));
      (void) ex::get_completion_signatures(multishot, ex::env<>{});
      auto snd = multishot | ex::then([](copy_and_movable_type const &) {});

      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(copy_and_movable_type)>);
      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(copy_and_movable_type const)>);
      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(copy_and_movable_type &)>);
      REQUIRE(ex::sender_of<decltype(multishot), ex::set_value_t(copy_and_movable_type const &)>);
      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(copy_and_movable_type &&)>);
      REQUIRE(!ex::sender_of<decltype(multishot), ex::set_value_t(copy_and_movable_type const &&)>);

      ex::sync_wait(snd);
    }
  }

  TEMPLATE_TEST_CASE("split move-only and copyable senders",
                     "[adaptors][split]",
                     move_only_type,
                     copy_and_movable_type)
  {
    int  called    = 0;
    auto multishot = ex::just(TestType(10))
                   | ex::then(
                       [&](TestType obj)
                       {
                         ++called;
                         return TestType(obj.val + 1);
                       })
                   | exec::split();
    auto wa = ex::when_all(ex::then(multishot, [](TestType const &obj) { return obj.val; }),
                           ex::then(multishot, [](TestType const &obj) { return obj.val * 2; }),
                           ex::then(multishot, [](TestType const &obj) { return obj.val * 3; }));

    auto [v1, v2, v3] = ex::sync_wait(std::move(wa)).value();

    REQUIRE(called == 1);
    REQUIRE(v1 == 11);
    REQUIRE(v2 == 22);
    REQUIRE(v3 == 33);
  }

  template <class T>
  concept can_split_lvalue_of = requires(T t) { exec::split(t); };

  TEST_CASE("split can only accept copyable lvalue input senders", "[adaptors][split]")
  {
    static_assert(!can_split_lvalue_of<decltype(ex::just(move_only_type{0}))>);
    static_assert(can_split_lvalue_of<decltype(ex::just(copy_and_movable_type{0}))>);
  }

  TEST_CASE("split into when_all", "[adaptors][split]")
  {
    int  counter{};
    auto snd = exec::split(ex::just()
                           | ex::then(
                             [&]
                             {
                               counter++;
                               return counter;
                             }));
    auto wa  = ex::when_all(snd | ex::then([](auto) { return 10; }),
                           snd | ex::then([](auto) { return 20; }));
    REQUIRE(counter == 0);
    auto [v1, v2] = ex::sync_wait(std::move(wa)).value();
    REQUIRE(counter == 1);
    REQUIRE(v1 == 10);
    REQUIRE(v2 == 20);
  }

  TEST_CASE("split can nest", "[adaptors][split]")
  {
    auto split_1 = ex::just(42) | exec::split();
    auto split_2 = split_1 | exec::split();

    auto [v1] = ex::sync_wait(split_1
                              | ex::then(
                                [](int const &cv)
                                {
                                  int &v   = const_cast<int &>(cv);
                                  return v = 1;
                                }))
                  .value();

    auto [v2] = ex::sync_wait(split_2
                              | ex::then(
                                [](int const &cv)
                                {
                                  int &v   = const_cast<int &>(cv);
                                  return v = 2;
                                }))
                  .value();

    auto [v3] = ex::sync_wait(split_1).value();

    REQUIRE(v1 == 1);
    REQUIRE(v2 == 2);
    REQUIRE(v3 == 1);
  }

  TEST_CASE("split doesn't advertise completion scheduler", "[adaptors][split]")
  {
    inline_scheduler sched;

    auto snd    = ex::just(42) | ex::continues_on(sched) | exec::split();
    using snd_t = decltype(snd);
    static_assert(!ex::__callable<ex::get_completion_scheduler_t<ex::set_value_t>, snd_t>);
    static_assert(!ex::__callable<ex::get_completion_scheduler_t<ex::set_error_t>, snd_t>);
    static_assert(!ex::__callable<ex::get_completion_scheduler_t<ex::set_stopped_t>, snd_t>);
    (void) snd;
  }

  TEST_CASE("split's completion attributes are honest", "[adaptors][split]")
  {
    // An operation that starts after the shared operation completes completes where it
    // starts, and one that waits for the shared operation completes where that does. Here
    // the start scheduler and the child's differ, so there is no value completion
    // scheduler. Customizations of split are found where the child completes.
    exec::static_thread_pool pool{1};
    ex::run_loop             loop;
    auto                     snd = ex::schedule(pool.get_scheduler()) | exec::split();
    auto                     env = ex::prop{ex::get_start_scheduler, loop.get_scheduler()};
    using attrs_t                = ex::env_of_t<decltype(snd)>;
    using env_t                  = decltype(env);
    using pool_domain_t          = ex::__call_result_t<ex::get_completion_domain_t<ex::set_value_t>,
                                                       decltype(pool.get_scheduler()),
                                                       env_t>;
    static_assert(!ex::__callable<ex::get_completion_scheduler_t<ex::set_value_t>, attrs_t, env_t>);
    static_assert(std::same_as<ex::__call_result_t<ex::get_completion_domain_t<>, attrs_t, env_t>,
                               pool_domain_t>);
    (void) snd;
  }

  struct my_sender
  {
    using sender_concept = ex::sender_tag;
    using is_sender      = void;

    using completion_signatures = ex::completion_signatures_of_t<decltype(ex::just())>;

    template <class Recv>
    auto connect(Recv &&recv) const
    {
      return ex::connect(ex::just(), std::forward<Recv>(recv));
    }
  };

  TEST_CASE("split accepts a custom sender", "[adaptors][split]")
  {
    auto snd1 = my_sender();
    auto snd2 = exec::split(std::move(snd1));
    static_assert(is_well_formed_v<decltype(snd1)>);
    static_assert(is_well_formed_v<decltype(snd2)>);
    using Snd = decltype(snd2);
    static_assert(ex::enable_sender<Snd>);
    static_assert(ex::sender<Snd>);
    (void) snd1;
    (void) snd2;
  }

#if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
  struct std_stop_token_receiver
  {
    using receiver_concept = ex::receiver_tag;

    void set_value(int value) && noexcept
    {
      *value_ = value;
    }

    void set_error(std::exception_ptr) && noexcept
    {
      FAIL("unexpected error");
    }

    void set_stopped() && noexcept
    {
      *stopped_ = true;
    }

    [[nodiscard]]
    auto get_env() const noexcept
    {
      return ex::prop{ex::get_stop_token, token_};
    }

    int            *value_;
    bool           *stopped_;
    std::stop_token token_;
  };

  TEST_CASE("split works with a std::stop_token receiver", "[adaptors][split]")
  {
    std::stop_source source;
    int              value   = 0;
    bool             stopped = false;
    auto             op      = ex::connect(exec::split(ex::just(42)),
                          std_stop_token_receiver{&value, &stopped, source.get_token()});
    ex::start(op);
    REQUIRE(value == 42);
    REQUIRE(!stopped);
  }

  TEST_CASE("split with a std::stop_token receiver stops if stop was requested",
            "[adaptors][split]")
  {
    std::stop_source source;
    source.request_stop();
    int  value   = 0;
    bool stopped = false;
    auto op      = ex::connect(exec::split(ex::just(42)),
                          std_stop_token_receiver{&value, &stopped, source.get_token()});
    ex::start(op);
    REQUIRE(value == 0);
    REQUIRE(stopped);
  }
#endif

}  // namespace
