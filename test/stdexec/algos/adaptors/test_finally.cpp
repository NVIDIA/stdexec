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

#include "exec/finally.hpp"
#include "test_common/constexpr.hpp"
#include "test_common/receivers.hpp"
#include "test_common/schedulers.hpp"
#include "test_common/senders.hpp"
#include "test_common/type_helpers.hpp"

#include <functional>

using namespace STDEXEC;

namespace
{
#if STDEXEC_TEST_CONSTEXPR_NESTED_OPERATIONS()
  // finally's operations complete through receivers that point into the finally
  // operation, and are stored in an __optional
  static_assert(constexpr_connect_and_start(exec::finally(just(5), just())) == 5);
#endif

  // A query that is forwarded to children, and one that is not
  struct fwd_query_t
    : __query<fwd_query_t>
    , forwarding_query_t
  {
    using __query<fwd_query_t>::operator();
  };

  struct local_query_t : __query<local_query_t>
  {
    using __query<local_query_t>::operator();
  };

  inline constexpr fwd_query_t   fwd_query{};
  inline constexpr local_query_t local_query{};

  TEST_CASE("finally is a sender", "[adaptors][finally]")
  {
    auto s = exec::finally(just(), just());
    STATIC_REQUIRE(sender<decltype(s)>);
  }

  TEST_CASE("finally with pipe syntax is a sender", "[adaptors][finally]")
  {
    auto s = just() | exec::finally(just());
    STATIC_REQUIRE(sender<decltype(s)>);
  }

  TEST_CASE("finally is a sender in empty env", "[adaptors][finally]")
  {
    auto s = exec::finally(just(), just());
    STATIC_REQUIRE(sender_in<decltype(s), ex::env<>>);
    STATIC_REQUIRE(set_equivalent<completion_signatures_of_t<decltype(s), ex::env<>>,
                                  completion_signatures<set_value_t()>>);
  }

  TEST_CASE("finally executes the final action", "[adaptors][finally]")
  {
    bool called = false;
    auto s      = exec::finally(just(), just() | then([&called]() noexcept { called = true; }));
    STATIC_REQUIRE(set_equivalent<completion_signatures_of_t<decltype(s), ex::env<>>,
                                  completion_signatures<set_value_t()>>);
    sync_wait(s);
    CHECK(called);
  }

  TEST_CASE("finally executes the final action and returns integer", "[adaptors][finally]")
  {
    bool called = false;
    auto s      = exec::finally(just(42), just() | then([&called]() noexcept { called = true; }));
    STATIC_REQUIRE(set_equivalent<completion_signatures_of_t<decltype(s), ex::env<>>,
                                  completion_signatures<set_value_t(int)>>);
    auto [i] = *sync_wait(s);
    CHECK(called);
    CHECK(i == 42);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("finally does not execute the final action and throws integer", "[adaptors][finally]")
  {
    bool called = false;

    auto s = exec::finally(just(21) | then([](int) -> int { throw 42; }),
                           just() | then([&called]() noexcept(false) { called = true; }));
    STATIC_REQUIRE(
      set_equivalent<completion_signatures_of_t<decltype(s), ex::env<>>,
                     completion_signatures<set_error_t(std::exception_ptr), set_value_t(int)>>);
    CHECK_THROWS_AS(sync_wait(s), int);
    CHECK(called);
  }

  struct copy_throws
  {
    copy_throws() = default;

    copy_throws(copy_throws const &)
    {
      throw 42;
    }
  };

  TEST_CASE("finally executes the final action when saving the result throws",
            "[adaptors][finally]")
  {
    bool        called = false;
    copy_throws value;

    // The initial sender sends an lvalue, which finally must copy to save it:
    auto s = exec::finally(just(std::ref(value))
                             | then(
                               [](std::reference_wrapper<copy_throws> ref) noexcept -> copy_throws &
                               { return ref.get(); }),
                           just() | then([&called]() noexcept { called = true; }));
    CHECK_THROWS_AS(sync_wait(std::move(s)), int);
    CHECK(called);
  }

  struct throws_on_connect
  {
    using sender_concept        = sender_tag;
    using completion_signatures = STDEXEC::completion_signatures<set_value_t()>;

    template <class Receiver>
    auto connect(Receiver) const -> connect_result_t<decltype(just()), Receiver>
    {
      throw 42;
    }
  };

  TEST_CASE("finally - connecting can throw if connecting either sender can", "[adaptors][finally]")
  {
    // (The functions are noexcept, so the exception can come only from connecting.)
    auto initial_throws = []() noexcept
    {
      return exec::finally(throws_on_connect{}, just());
    };
    auto final_throws = []() noexcept
    {
      return exec::finally(just(), throws_on_connect{});
    };
    using Rcvr = __receiver_archetype<ex::env<>>;
    STATIC_REQUIRE(!__nothrow_connectable<decltype(initial_throws()), Rcvr>);
    STATIC_REQUIRE(!__nothrow_connectable<decltype(final_throws()), Rcvr>);

    // So an algorithm that connects it when another sender completes reports the exception.
    using Let = decltype(let_value(just(), final_throws));
    STATIC_REQUIRE(__mapply<__mcontains<set_error_t(std::exception_ptr)>,
                            completion_signatures_of_t<Let, ex::env<>>>::value);
    CHECK_THROWS_AS(sync_wait(let_value(just(), initial_throws)), int);
    CHECK_THROWS_AS(sync_wait(let_value(just(), final_throws)), int);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("finally completes where the final action completes", "[adaptors][finally]")
  {
    // The results are sent when the final action completes with a value:
    run_loop loop;
    auto     s = exec::finally(just(42), schedule(loop.get_scheduler()));
    CHECK(get_completion_scheduler<set_value_t>(get_env(s), ex::env<>{}) == loop.get_scheduler());

    auto s2 = read_env(get_scheduler)
            | let_value([](auto sch) { return exec::finally(just(42), schedule(sch)); });
    auto [i] = *sync_wait(std::move(s2));
    CHECK(i == 42);
  }

  TEST_CASE("finally includes the error types of the final action", "[adaptors][finally]")
  {
    auto s = exec::finally(just(), just_error(42));
    STATIC_REQUIRE(set_equivalent<completion_signatures_of_t<decltype(s), ex::env<>>,
                                  completion_signatures<set_error_t(int)>>);
  }

  TEST_CASE("finally includes the stopped signal of the final action", "[adaptors][finally]")
  {
    auto s = exec::finally(just(), just_stopped());
    STATIC_REQUIRE(set_equivalent<completion_signatures_of_t<decltype(s), ex::env<>>,
                                  completion_signatures<set_stopped_t()>>);
  }

  TEST_CASE("finally tells the final action that it starts on the initial sender's completion "
            "scheduler when the initial sender's completions all come from one scheduler",
            "[adaptors][finally]")
  {
    using scheduler_t = basic_inline_scheduler<>;

    // The initial sender completes with a value or, because the function given
    // to bulk can throw, with an error. Either way it completes on the same
    // scheduler, so that is where the final action starts.
    auto s = exec::finally(schedule(scheduler_t{}) | bulk(par, 1, [](int) noexcept(false) {}),
                           read_env(get_start_scheduler)
                             | then([]<class T>(T)
                                    { STATIC_CHECK(std::same_as<T, scheduler_t>); }));

    auto op = ex::connect(std::move(s), expect_void_receiver{});
    ex::start(op);
  }

  TEST_CASE("finally does not tell the final action where it starts when the initial sender's "
            "completions come from different schedulers",
            "[adaptors][finally]")
  {
    // The initial sender completes on a different scheduler for each kind of
    // completion, and the final action starts from whichever completion it
    // was. So there is no one scheduler on which it starts.
    auto initial = make_per_channel_scheduler_sender(basic_inline_scheduler<>{},
                                                     basic_inline_scheduler<>{},
                                                     basic_inline_scheduler<>{})
                 | then([](int x) { return x + 1; });

    // A final action that asks where it starts does not type-check.
    auto asks = exec::finally(initial, read_env(get_start_scheduler) | then([](auto) noexcept {}));
    STATIC_REQUIRE(!sender_in<decltype(asks), ex::env<>>);

    // One that does not ask does.
    auto does_not_ask = exec::finally(initial, just());
    STATIC_REQUIRE(sender_in<decltype(does_not_ask), ex::env<>>);
  }

  TEST_CASE("finally gives the initial sender the receiver's environment forwarded",
            "[adaptors][finally]")
  {
    using env_t = ex::env<ex::prop<fwd_query_t, int>, ex::prop<local_query_t, int>>;

    // The initial sender sees the queries that are forwarded to children...
    auto fwd = exec::finally(read_env(fwd_query), just());
    STATIC_REQUIRE(sender_in<decltype(fwd), env_t>);

    // ...and not the others.
    auto local = exec::finally(read_env(local_query), just());
    STATIC_REQUIRE(!sender_in<decltype(local), env_t>);
  }
}  // namespace
