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

#define STDEXEC_PARALLEL_SCHEDULER_HEADER_ONLY 1
#include <stdexec/execution.hpp>

#include <exec/env.hpp>
#include <exec/sender_for.hpp>
#include <exec/split.hpp>
#include <exec/start_detached.hpp>
#include <exec/static_thread_pool.hpp>
#include <test_common/forwarding_queries.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <chrono>  // IWYU pragma: keep for chrono_literals
#endif

namespace ex = STDEXEC;

using namespace std::chrono_literals;

namespace
{

  TEST_CASE("let_error returns a sender", "[adaptors][let_error]")
  {
    auto snd = ex::let_error(ex::just(), [](std::exception_ptr) { return ex::just(); });
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("let_error with environment returns a sender", "[adaptors][let_error]")
  {
    auto snd = ex::let_error(ex::just(), [](std::exception_ptr) { return ex::just(); });
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("let_error simple example", "[adaptors][let_error]")
  {
    bool called{false};
    auto snd = ex::let_error(ex::just_error(std::exception_ptr{}),
                             [&](std::exception_ptr)
                             {
                               called = true;
                               return ex::just();
                             });
    auto op  = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
    // The receiver checks that it's called
    // we also check that the function was invoked
    CHECK(called);
  }

  TEST_CASE("let_error simple example reference", "[adaptors][let_error]")
  {
    bool called{false};
    auto snd = ex::let_error(exec::split(ex::just_error(std::exception_ptr{})),
                             [&](std::exception_ptr)
                             {
                               called = true;
                               return ex::just();
                             });
    auto op  = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
    // The receiver checks that it's called
    // we also check that the function was invoked
    CHECK(called);
  }

  TEST_CASE("let_error can be piped", "[adaptors][let_error]")
  {
    ex::sender auto snd = ex::just() | ex::let_error([](std::exception_ptr) { return ex::just(); });
    (void) snd;
  }

  TEST_CASE("let_error returning void can be waited on (error annihilation)",
            "[adaptors][let_error]")
  {
    ex::sender auto snd = ex::just_error(std::exception_ptr{})
                        | ex::let_error([](std::exception_ptr) { return ex::just(); });
    STDEXEC::sync_wait(std::move(snd));
  }

  TEST_CASE("let_error can be followed by upon_error", "[adaptors][let_error]")
  {
    auto snd = ex::just_error(2)
             | ex::let_error([](int n) noexcept { return ex::just_error(n * 10); })
             | ex::upon_error([](int n) noexcept { return n + 3; });
    auto opt = ex::sync_wait(std::move(snd));
    REQUIRE(opt.has_value());
    CHECK(std::get<0>(*opt) == 23);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("let_error can be used to produce values (error to value)", "[adaptors][let_error]")
  {
    ex::sender auto snd = ex::just() | ex::then([]() -> std::string {
      throw std::logic_error{"error description"};
                          })
                        | ex::let_error([](std::exception_ptr eptr) {
      STDEXEC_TRY
      {
        std::rethrow_exception(eptr);
      }
      STDEXEC_CATCH(std::exception const & e)
      {
        return ex::just(std::string{e.what()});
      }
    STDEXEC_CATCH_FALLTHROUGH
                          });
    wait_for_value(std::move(snd), std::string{"error description"});
    (void) snd;
  }

  TEST_CASE("let_error can be used to transform errors", "[adaptors][let_error]") {
    ex::sender auto snd = ex::just_error(1)
                        | ex::let_error(
                            [](int error_code) -> decltype(ex::just_error(std::exception_ptr{})) {
                              char buf[20];
                              std::snprintf(buf, 20, "%d", error_code);
                              throw std::logic_error(buf);
                            });

    auto op = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
  }

  TEST_CASE("let_error can throw, and yield a different error type", "[adaptors][let_error]") {
    auto snd = ex::just_error(13) | ex::let_error([](int x) {
                 if (x % 2 == 0)
                   throw std::logic_error{"err"};
                 return ex::just_error(x);
               });
    auto op = ex::connect(std::move(snd), expect_error_receiver{13});
    ex::start(op);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("let_error can be used with just_stopped", "[adaptors][let_error]")
  {
    ex::sender auto snd = ex::just_stopped()
                        | ex::let_error([](std::exception_ptr) { return ex::just(17); });
    auto op = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
  }

  TEST_CASE("let_error function is not called on regular flow", "[adaptors][let_error]")
  {
    bool            called{false};
    error_scheduler sched;
    ex::sender auto snd = ex::just() | ex::then([] { return 13; })
                        | ex::let_error(
                            [&](std::exception_ptr)
                            {
                              called = true;
                              return ex::just(0);
                            });
    auto op = ex::connect(std::move(snd), expect_value_receiver{13});
    ex::start(op);
    CHECK_FALSE(called);
  }

  TEST_CASE("let_error function is not called when cancelled", "[adaptors][let_error]")
  {
    bool              called{false};
    stopped_scheduler sched;
    ex::sender auto   snd = ex::just(13) | ex::continues_on(sched)
                        | ex::let_error(
                            [&](std::exception_ptr)
                            {
                              called = true;
                              return ex::just(0);
                            });
    auto op = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
    CHECK_FALSE(called);
  }

  // Type that sets into a received boolean when the dtor is called
  struct my_type
  {
    bool* p_called_{nullptr};

    explicit my_type(bool* p_called)
      : p_called_(p_called)
    {}

    my_type(my_type&& rhs)
      : p_called_(rhs.p_called_)
    {
      rhs.p_called_ = nullptr;
    }

    auto operator=(my_type&& rhs) -> my_type&
    {
      if (p_called_)
        *p_called_ = true;
      p_called_     = rhs.p_called_;
      rhs.p_called_ = nullptr;
      return *this;
    }

    ~my_type()
    {
      if (p_called_)
        *p_called_ = true;
    }
  };

  TEST_CASE("let_error of just_error with custom type", "[adaptors][let_error]")
  {
    bool            param_destructed{false};
    ex::sender auto snd = ex::just_error(my_type(&param_destructed))
                        | ex::let_error([&](my_type const &) { return ex::just(13); });

    {
      auto op = ex::connect(std::move(snd), expect_value_receiver{13});
      CHECK_FALSE(param_destructed);
      ex::start(op);
      CHECK_FALSE(param_destructed);
    }
    // the parameter is destructed once the operation_state object is destructed
    CHECK(param_destructed);
  }

  TEST_CASE("let_error exposes a parameter that is destructed when the main operation is "
            "destructed ",
            "[adaptors][let_error]")
  {
    bool              param_destructed{false};
    bool              fun_called{false};
    impulse_scheduler sched;

    ex::sender auto s1  = ex::just_error(my_type(&param_destructed));
    ex::sender auto snd = ex::just_error(my_type(&param_destructed))
                        | ex::let_error(
                            [&](my_type const &)
                            {
                              CHECK_FALSE(param_destructed);
                              fun_called = true;
                              return ex::just(13) | ex::continues_on(sched);
                            });
    int res{0};
    {
      auto op = ex::connect(std::move(snd), expect_value_receiver_ex{res});
      ex::start(op);
      // The function is called immediately after starting the operation
      CHECK(fun_called);
      // As the returned sender didn't complete yet, the parameter must still be
      // alive
      CHECK_FALSE(param_destructed);
      CHECK(res == 0);

      // Now, tell the scheduler to execute the final operation
      sched.start_next();

      // As the main operation is still valid, the parameter is not yet
      // destructed
      CHECK_FALSE(param_destructed);
    }

    // At this point everything can be destructed
    CHECK(param_destructed);
    CHECK(res == 13);
  }

  struct int_err_transform
  {
    auto operator()(std::exception_ptr ep) const -> fallible_just<int>
    {
      std::rethrow_exception(ep);
      return fallible_just{0};
    }

    auto operator()(int x) const -> fallible_just<int>
    {
      return fallible_just{x * 2 - 1};
    }
  };

  TEST_CASE("let_error works when changing threads", "[adaptors][let_error]")
  {
    exec::static_thread_pool pool{2};
    std::atomic<bool>        called{false};
    {
      // lunch some work on the thread pool
      ex::sender auto snd = ex::starts_on(pool.get_scheduler(), ex::just_error(7))
                          | ex::let_error(int_err_transform{})
                          | ex::then(
                              [&](auto x) -> void
                              {
                                CHECK(x == 13);
                                called.store(true);
                              });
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

  TEST_CASE("let_error has the values_type from the input sender if returning error",
            "[adaptors][let_error]")
  {
    check_val_types<ex::__mset<pack<int>>>(
      fallible_just{7} | ex::let_error([](std::exception_ptr) { return ex::just_error(0); }));
    check_val_types<ex::__mset<pack<double>>>(
      fallible_just{3.14} | ex::let_error([](std::exception_ptr) { return ex::just_error(0); }));
    check_val_types<ex::__mset<pack<std::string>>>(
      fallible_just{std::string{"hello"}}
      | ex::let_error([](std::exception_ptr) { return ex::just_error(0); }));
  }

  TEST_CASE("let_error adds to values_type the value types of the returned sender",
            "[adaptors][let_error]")
  {
    check_val_types<ex::__mset<pack<int>>>(
      fallible_just{1} | ex::let_error([](std::exception_ptr) { return ex::just(11); }));
    check_val_types<ex::__mset<pack<int>, pack<double>>>(
      fallible_just{1} | ex::let_error([](std::exception_ptr) { return ex::just(3.14); }));
    check_val_types<ex::__mset<pack<int>, pack<std::string>>>(
      fallible_just{1}
      | ex::let_error([](std::exception_ptr) { return ex::just(std::string{"hello"}); }));
  }

  TEST_CASE("let_error overrides error_types from input sender (and adds std::exception_ptr)",
            "[adaptors][let_error]")
  {
    inline_scheduler     sched1{};
    error_scheduler      sched2{};
    error_scheduler<int> sched3{43};

    // Returning ex::just_error
    check_err_types<ex::__mset<>>(
      ex::just() | ex::continues_on(sched1)
      | ex::let_error([](std::exception_ptr) { return ex::just_error(std::string{"err"}); }));
    check_err_types<ex::__mset<std::exception_ptr, std::string>>(
      ex::just() | ex::continues_on(sched2)
      | ex::let_error([](std::exception_ptr) { return ex::just_error(std::string{"err"}); }));
    check_err_types<ex::__mset<std::exception_ptr, std::string>>(
      ex::just() | ex::continues_on(sched3)
      | ex::let_error([](ex::__one_of<int, std::exception_ptr> auto)
                      { return ex::just_error(std::string{"err"}); }));

    // Returning ex::just
    check_err_types<ex::__mset<>>(ex::just() | ex::continues_on(sched1)
                                  | ex::let_error([](std::exception_ptr) { return ex::just(); }));
    check_err_types<ex::__mset<std::exception_ptr>>(
      ex::just() | ex::continues_on(sched2)
      | ex::let_error([](std::exception_ptr) { return ex::just(); }));
    check_err_types<ex::__mset<std::exception_ptr>>(
      ex::just() | ex::continues_on(sched3)
      | ex::let_error([](ex::__one_of<int, std::exception_ptr> auto) { return ex::just(); }));
  }

  TEST_CASE("let_error keeps sends_stopped from input sender", "[adaptors][let_error]")
  {
    inline_scheduler  sched1{};
    error_scheduler   sched2{};
    stopped_scheduler sched3{};

    check_sends_stopped<false>(ex::just() | ex::continues_on(sched1)
                               | ex::let_error([](std::exception_ptr) { return ex::just(); }));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched2)
                              | ex::let_error([](std::exception_ptr) { return ex::just(); }));
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched3)
                              | ex::let_error([](std::exception_ptr) { return ex::just(); }));
  }

  // Return a different sender when we invoke this custom defined let_error
  // implementation
  struct let_error_test_domain
  {
    template <exec::sender_for<ex::let_error_t> Sender>
    static auto transform_sender(STDEXEC::set_value_t, Sender&&, auto&&...)
    {
      return ex::just(std::string{"what error?"});
    }
  };

  TEST_CASE("let_error can be customized", "[adaptors][let_error]")
  {
    auto attrs = ex::prop{ex::get_completion_domain<ex::set_error_t>, let_error_test_domain{}};

    // The customization will return a different stopped
    auto snd = ex::schedule(ex::get_parallel_scheduler())  //
             | exec::write_attrs(attrs)                    //
             | ex::let_error([](std::exception_ptr) { return ex::just(std::string{"stopped"}); });
    wait_for_value(std::move(snd), std::string{"what error?"});
  }

  struct let_error_value_domain
  {};

  TEST_CASE("let_error has a value completion domain", "[adaptors][let_error]")
  {
    // The value completions of a let_error sender are the predecessor's value completions,
    // passed through, plus the value completions of the secondary senders. They all
    // complete on sch, so that is the domain of the let_error sender's value channel.
    basic_inline_scheduler<let_error_value_domain> sch{};
    auto                                           pred = ex::continues_on(ex::just(1), sch);
    auto snd    = ex::let_error(pred, [sch](auto) { return ex::continues_on(ex::just(1), sch); });
    auto domain = ex::get_env(snd).query(ex::get_completion_domain<ex::set_value_t>, ex::env<>{});
    static_assert(std::same_as<decltype(domain), let_error_value_domain>);
  }

  TEST_CASE("let_error value completion domain includes the secondary senders'",
            "[adaptors][let_error]")
  {
    // Here the predecessor can complete with the let_error tag, so the secondary senders
    // can be invoked and also contribute value completions.
    basic_inline_scheduler<let_error_value_domain> sch{};
    auto                                           pred = ex::continues_on(ex::just_error(1), sch);
    auto snd    = ex::let_error(pred, [sch](auto) { return ex::continues_on(ex::just(1), sch); });
    auto domain = ex::get_env(snd).query(ex::get_completion_domain<ex::set_value_t>, ex::env<>{});
    static_assert(std::same_as<decltype(domain), let_error_value_domain>);
  }

  TEST_CASE("let_error reports the predecessor's value scheduler when the secondary senders "
            "complete inline and the predecessor never completes with the let_error tag",
            "[adaptors][let_error]")
  {
    runtime_id_scheduler sch{42};
    auto                 snd = ex::let_error(ex::continues_on(ex::just(1), sch),
                             [](auto) noexcept { return ex::just(2); });
    auto csch = ex::get_completion_scheduler<ex::set_value_t>(ex::get_env(snd), ex::env<>{});
    CHECK(csch.id_ == 42);
  }

  TEST_CASE("let_error secondary senders are started in the environment of the predecessor's "
            "let_error completion",
            "[adaptors][let_error]")
  {
    // The predecessor has no value completions. just(2) is started from the predecessor's
    // let_error completion, which happens on sch, so its (and the let_error sender's) value
    // domain is sch's domain.
    basic_inline_scheduler<let_error_value_domain> sch{};
    auto snd    = ex::let_error(ex::continues_on(ex::just_error(1), sch),
                             [](auto) noexcept { return ex::just(2); });
    auto domain = ex::get_env(snd).query(ex::get_completion_domain<ex::set_value_t>, ex::env<>{});
    static_assert(std::same_as<decltype(domain), let_error_value_domain>);
  }

  TEST_CASE("let_error gives its child the receiver's environment forwarded",
            "[adaptors][let_error]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::let_error(ex::read_env(fwd_query), [](auto&&) { return ex::just(0); });
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::let_error(ex::read_env(local_query), [](auto&&) { return ex::just(0); });
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }

  TEST_CASE("let_error gives the sender that the function returns the receiver's environment "
            "forwarded",
            "[adaptors][let_error]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The sender that the function returns sees the queries that are forwarded to children...
    auto fwd = ex::let_error(ex::just_error(0), [](int) { return ex::read_env(fwd_query); });
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::let_error(ex::just_error(0), [](int) { return ex::read_env(local_query); });
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }

  // A predecessor's completions on one channel can happen in several places: an error of a
  // sender can be one that its child sent, on the child's error scheduler, or an exception
  // that its function threw, on the child's value scheduler. Then the channel has no
  // completion scheduler. But the function of let_error is called with one error, and the
  // sender it returns starts where that error was sent, so its environment says where
  // whenever every error of that type is sent from one place.
  namespace per_signature
  {
    struct val_domain
    {};
    struct err_domain
    {};
    struct stop_domain
    {};

    using val_sched_t  = basic_inline_scheduler<val_domain>;
    using err_sched_t  = basic_inline_scheduler<err_domain>;
    using stop_sched_t = basic_inline_scheduler<stop_domain>;

    // Completes with set_value(42) on val_sched_t, with set_error(13) on err_sched_t, or
    // with set_stopped() on stop_sched_t.
    auto source(completion_channel channel)
    {
      return make_per_channel_scheduler_sender(val_sched_t{},
                                               err_sched_t{},
                                               stop_sched_t{},
                                               channel);
    }

    // Sends an error of another type where its predecessor completed with a value. So the
    // errors of the resulting sender are that one, a double, and its predecessor's own,
    // which can be sent in different places.
    auto value_as_error()
    {
      return ex::let_value([](int) noexcept { return ex::just_error(1.5); });
    }

    // The function of a let_error whose sender says where it starts. It does not compile
    // unless a double and an exception_ptr come with val_sched_t as the start scheduler,
    // and an int with err_sched_t.
    struct handler_t
    {
      auto operator()(double) const
      {
        return ex::read_env(ex::get_start_scheduler) | ex::then([](val_sched_t) { return 1; });
      }

      auto operator()(int) const
      {
        return ex::read_env(ex::get_start_scheduler) | ex::then([](err_sched_t) { return 2; });
      }

      auto operator()(std::exception_ptr) const
      {
        return ex::read_env(ex::get_start_scheduler) | ex::then([](val_sched_t) { return 3; });
      }
    };

    // A sender that completes with a value where it starts, and with an error on
    // err_sched_t
    struct inline_value_sender
    {
      using sender_concept = ex::sender_tag;
      using completion_signatures =
        ex::completion_signatures<ex::set_value_t(int), ex::set_error_t(int)>;

      struct attrs
      {
        [[nodiscard]]
        static constexpr auto query(exec::get_completion_behavior_t<ex::set_value_t>) noexcept
        {
          return exec::completion_behavior::inline_completion;
        }

        [[nodiscard]]
        auto query(ex::get_completion_scheduler_t<ex::set_error_t>) const noexcept -> err_sched_t
        {
          return {};
        }
      };

      template <class Receiver>
      struct operation
      {
        void start() & noexcept
        {
          ex::set_value(static_cast<Receiver&&>(rcvr_), 42);
        }

        Receiver rcvr_;
      };

      template <class Receiver>
      auto connect(Receiver rcvr) const -> operation<Receiver>
      {
        return {static_cast<Receiver&&>(rcvr)};
      }

      [[nodiscard]]
      auto get_env() const noexcept -> attrs
      {
        return {};
      }
    };

    // A domain that customizes bulk, as the domain of an execution resource would
    template <char Id>
    struct bulk_domain
    {
      template <exec::sender_for<ex::bulk_t> Sender, class... Env>
      static auto transform_sender(STDEXEC::set_value_t, Sender&&, Env const &...)
      {
        return ex::just(Id);
      }
    };
  }  // namespace per_signature

  TEST_CASE("let_error tells each secondary sender on which scheduler its error was sent",
            "[adaptors][let_error]")
  {
    using namespace per_signature;

    auto make = [](completion_channel channel)
    {
      return source(channel) | value_as_error();
    };

    // set_error_t(double) is sent on val_sched_t and set_error_t(int) on err_sched_t, so
    // the error channel has no completion scheduler.
    STATIC_REQUIRE(!has_completion_scheduler<ex::set_error_t,
                                             decltype(make(completion_channel::value)),
                                             ex::env<>>);

    auto snd = ex::let_error(make(completion_channel::value), handler_t{});
    STATIC_REQUIRE(ex::sender_in<decltype(snd), ex::env<>>);

    // The double is sent where the predecessor completed with a value.
    wait_for_value(ex::let_error(make(completion_channel::value), handler_t{}), 1);
    // The predecessor's own error is sent on its error scheduler.
    wait_for_value(ex::let_error(make(completion_channel::error), handler_t{}), 2);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("let_error tells the secondary sender of an exception on which scheduler it was "
            "thrown",
            "[adaptors][let_error]")
  {
    using namespace per_signature;

    auto make = [](completion_channel channel)
    {
      return source(channel) | ex::then([](int) -> int { throw std::runtime_error("boom"); });
    };

    // set_error_t(std::exception_ptr) is sent on val_sched_t and set_error_t(int) on
    // err_sched_t, so the error channel has no completion scheduler.
    STATIC_REQUIRE(!has_completion_scheduler<ex::set_error_t,
                                             decltype(make(completion_channel::value)),
                                             ex::env<>>);

    // The exception is thrown where the predecessor completed with a value.
    wait_for_value(ex::let_error(make(completion_channel::value), handler_t{}), 3);
    // The predecessor's own error is sent on its error scheduler.
    wait_for_value(ex::let_error(make(completion_channel::error), handler_t{}), 2);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("let_error does not tell a secondary sender where it starts when its error is sent "
            "on several schedulers",
            "[adaptors][let_error]")
  {
    using namespace per_signature;

    // set_error_t(int) is sent on err_sched_t by the source, and on val_sched_t by the
    // sender that the function of let_value returns.
    auto pred = source(completion_channel::error)
              | ex::let_value([](int) noexcept { return ex::just_error(7); });
    STATIC_REQUIRE(!has_completion_scheduler<ex::set_error_t, decltype(pred), ex::env<>>);

    auto local = ex::let_error(pred,
                               [](int) noexcept { return ex::read_env(ex::get_start_scheduler); });
    STATIC_REQUIRE(!ex::sender_in<decltype(local), ex::env<>>);

    // The secondary sender still starts, without that knowledge.
    wait_for_value(ex::let_error(pred, [](int i) noexcept { return ex::just(i); }), 13);
  }

  TEST_CASE("let_error resolves the scheduler on which one error is sent as a completion "
            "scheduler is resolved",
            "[adaptors][let_error]")
  {
    using namespace per_signature;

    // The double is sent where the operation starts, and the int on err_sched_t.
    auto pred = inline_value_sender{} | value_as_error();

    // The operation starts on a scheduler whose operations complete on another scheduler,
    // which is where get_completion_scheduler says the sender completes.
    using landing_sched_t = basic_inline_scheduler<>;
    using takeoff_sched_t = relaying_inline_scheduler<landing_sched_t>;
    using env_t           = ex::prop<ex::get_start_scheduler_t, takeoff_sched_t>;
    STATIC_REQUIRE(!has_completion_scheduler<ex::set_error_t, decltype(pred), env_t>);
    STATIC_REQUIRE(
      std::same_as<ex::__completion_scheduler_of_t<ex::set_value_t, decltype(ex::just()), env_t>,
                   landing_sched_t>);

    struct handler_t
    {
      auto operator()(double) const
      {
        return ex::read_env(ex::get_start_scheduler) | ex::then([](landing_sched_t) { return 1; });
      }

      auto operator()(int) const
      {
        return ex::read_env(ex::get_start_scheduler) | ex::then([](err_sched_t) { return 2; });
      }
    };

    auto snd = ex::let_error(pred, handler_t{});
    STATIC_REQUIRE(ex::sender_in<decltype(snd), env_t>);
  }

  TEST_CASE("let_error lets the domain in which one error is sent customize the secondary "
            "sender",
            "[adaptors][let_error]")
  {
    using namespace per_signature;

    using val_sched_t = basic_inline_scheduler<bulk_domain<'v'>>;
    using err_sched_t = basic_inline_scheduler<bulk_domain<'e'>>;

    auto make = [](completion_channel channel)
    {
      return make_per_channel_scheduler_sender(val_sched_t{},
                                               err_sched_t{},
                                               stop_sched_t{},
                                               channel)
           | value_as_error()
           | ex::let_error([](auto) noexcept
                           { return ex::just() | ex::bulk(ex::par, 1, [](int) noexcept {}); });
    };

    // Both domains customize bulk, so the secondary sender type-checks only if it is known
    // in which of the two it starts.
    wait_for_value(make(completion_channel::value), 'v');
    wait_for_value(make(completion_channel::error), 'e');
  }
}  // namespace
