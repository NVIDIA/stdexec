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

#include <test_common/forwarding_queries.hpp>
#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>
#include <test_common/senders.hpp>
#include <test_common/type_helpers.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <numbers>
#endif

namespace ex = STDEXEC;

namespace
{
  // A sender that is not dependent, and that reports fewer value completions in
  // an environment than it does without one. [exec.getcomplsigs] allows that:
  // what a non-dependent sender reports without an environment has to be a
  // superset of what it reports in any environment.
  struct fewer_values_in_env_sender
  {
    using sender_concept = ex::sender_tag;

    template <class Self, class... Env>
    static consteval auto get_completion_signatures()
    {
      if constexpr (sizeof...(Env) == 0)
      {
        return ex::completion_signatures<ex::set_value_t(), ex::set_value_t(int)>();
      }
      else
      {
        return ex::completion_signatures<ex::set_value_t()>();
      }
    }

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

    template <class Receiver>
    auto connect(Receiver rcvr) const -> opstate<Receiver>
    {
      return {std::move(rcvr)};
    }
  };

  TEST_CASE("into_variant returns a sender", "[adaptors][into_variant]")
  {
    auto snd = ex::into_variant(ex::just(11));
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
  }

  TEST_CASE("into_variant with environment returns a sender", "[adaptors][into_variant]")
  {
    auto snd = ex::into_variant(ex::just(11));
    static_assert(ex::sender_in<decltype(snd), ex::env<>>);
    (void) snd;
  }

  TEST_CASE("into_variant simple example", "[adaptors][into_variant]")
  {
    bool called{false};
    auto snd = ex::into_variant(ex::just(11))
             | ex::then(
                 [&](std::variant<std::tuple<int>> x)
                 {
                   called = true;
                   CHECK(std::get<0>(std::get<0>(x)) == 11);
                 });
    auto op = ex::connect(std::move(snd), expect_void_receiver{});
    ex::start(op);
    CHECK(called);
  }

  TEST_CASE("into_variant returning void can we waited on", "[adaptors][into_variant]")
  {
    ex::sender auto snd = ex::just(11) | ex::into_variant();
    wait_for_value(std::move(snd), std::variant<std::tuple<int>>{11});
  }

  TEST_CASE("into_variant with senders that sends multiple values at once",
            "[adaptors][into_variant]")
  {
    ex::sender auto snd = ex::just(3, 0.1415) | ex::into_variant();
    wait_for_value(std::move(snd),
                   std::variant<std::tuple<int, double>>{std::make_tuple(3, 0.1415)});
  }

  TEST_CASE("into_variant with senders that have multiple alternatives", "[adaptors][into_variant]")
  {
    ex::sender auto in_snd = fallible_just{13}
                           | ex::let_error([](std::exception_ptr)
                                           { return ex::just(std::string{"err"}); });
    check_val_types<ex::__mset<pack<int>, pack<std::string>>>(std::move(in_snd));

    ex::sender auto snd = std::move(in_snd) | ex::into_variant();

    using variant_t =
      ex::__mcall<ex::__msort<ex::__q<std::variant>>, std::tuple<int>, std::tuple<std::string>>;
    wait_for_value(std::move(snd), variant_t{std::make_tuple(13)});
  }

  TEST_CASE("into_variant can be used with just_error", "[adaptors][into_variant]")
  {
    ex::sender auto snd = ex::just_error(std::string{"err"}) | ex::into_variant();
    auto            op  = ex::connect(std::move(snd), expect_error_receiver{std::string{"err"}});
    ex::start(op);
  }

  TEST_CASE("into_variant can be used with just_stopped", "[adaptors][into_variant]")
  {
    ex::sender auto snd = ex::just_stopped() | ex::into_variant();
    auto            op  = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
  }

  TEST_CASE("into_variant forwards errors", "[adaptors][into_variant]")
  {
    error_scheduler sched;
    ex::sender auto snd = ex::just(13) | ex::continues_on(sched) | ex::into_variant();
    auto            op  = ex::connect(std::move(snd), expect_error_receiver{});
    ex::start(op);
  }

  TEST_CASE("into_variant forwards cancellation", "[adaptors][into_variant]")
  {
    stopped_scheduler sched;
    ex::sender auto   snd = ex::just(13) | ex::continues_on(sched) | ex::into_variant();
    auto              op  = ex::connect(std::move(snd), expect_stopped_receiver{});
    ex::start(op);
  }

  TEST_CASE("into_variant has the values_type corresponding to the given values",
            "[adaptors][into_variant]")
  {
    check_val_types<ex::__mset<pack<std::variant<std::tuple<>>>>>(ex::just() | ex::into_variant());
    check_val_types<ex::__mset<pack<std::variant<std::tuple<int>>>>>(ex::just(23)
                                                                     | ex::into_variant());
    check_val_types<ex::__mset<pack<std::variant<std::tuple<double>>>>>(ex::just(std::numbers::pi)
                                                                        | ex::into_variant());

    check_val_types<ex::__mset<pack<std::variant<std::tuple<int, double>>>>>(ex::just(3, 0.1415)
                                                                             | ex::into_variant());

    using variant_t =
      ex::__mcall<ex::__msort<ex::__q<std::variant>>, std::tuple<int>, std::tuple<std::string>>;
    check_val_types<ex::__mset<pack<variant_t>>>(
      fallible_just{13}
      | ex::let_error([](std::exception_ptr) { return ex::just(std::string{"err"}); })
      // sender here can send either `int` or `std::string`
      | ex::into_variant());
  }

  TEST_CASE("into_variant keeps error_types from input sender", "[adaptors][into_variant]")
  {
    inline_scheduler sched1{};
    error_scheduler  sched2{};

    check_err_types<ex::__mset<std::exception_ptr>>(ex::just() | ex::continues_on(sched1)
                                                    | ex::into_variant());
    check_err_types<ex::__mset<std::exception_ptr>>(ex::just() | ex::continues_on(sched2)
                                                    | ex::into_variant());
    check_err_types<ex::__mset<std::exception_ptr, int>>(ex::just_error(-1) | ex::into_variant());
  }

  TEST_CASE("into_variant keeps sends_stopped from input sender", "[adaptors][into_variant]")
  {
    inline_scheduler sched1{};
    error_scheduler  sched2{};

    check_sends_stopped<false>(ex::just() | ex::continues_on(sched1) | ex::into_variant());
    check_sends_stopped<true>(ex::just() | ex::continues_on(sched2) | ex::into_variant());
    check_sends_stopped<true>(ex::just_stopped() | ex::into_variant());
  }

  // The variant is made from the completions that a non-dependent child
  // reports without an environment, in every environment. Made from the
  // completions in the environment, it would be a different type there, and
  // into_variant would report a value completion in the environment that it
  // does not report without one.
  TEST_CASE("into_variant sends the same variant in every environment if its child is not "
            "dependent",
            "[adaptors][into_variant]")
  {
    using child_t = fewer_values_in_env_sender;
    STATIC_REQUIRE(!ex::dependent_sender<child_t>);
    STATIC_REQUIRE(ex::__mset_eq<ex::__mset<ex::set_value_t()>,
                                 ex::completion_signatures_of_t<child_t, ex::env<>>>);

    using sndr_t    = decltype(ex::into_variant(child_t()));
    using variant_t = std::variant<std::tuple<>, std::tuple<int>>;
    using sigs_t    = ex::__mset<ex::set_value_t(variant_t), ex::set_error_t(std::exception_ptr)>;

    STATIC_REQUIRE(!ex::dependent_sender<sndr_t>);
    STATIC_REQUIRE(ex::__mset_eq<sigs_t, ex::completion_signatures_of_t<sndr_t>>);
    STATIC_REQUIRE(ex::__mset_eq<sigs_t, ex::completion_signatures_of_t<sndr_t, ex::env<>>>);

    // The operation sends that variant, holding the alternative for the value
    // completion that happened.
    wait_for_value(ex::into_variant(child_t()), variant_t{std::tuple<>{}});
  }

  TEST_CASE("into_variant makes the variant from the completions in the environment if its "
            "child is dependent",
            "[adaptors][into_variant]")
  {
    using sndr_t    = decltype(ex::into_variant(ex::read_env(ex::get_stop_token)));
    using env_t     = ex::prop<ex::get_stop_token_t, ex::inplace_stop_token>;
    using variant_t = std::variant<std::tuple<ex::inplace_stop_token>>;

    STATIC_REQUIRE(ex::dependent_sender<sndr_t>);
    STATIC_REQUIRE(
      ex::__mset_eq<ex::__mset<ex::set_value_t(variant_t), ex::set_error_t(std::exception_ptr)>,
                    ex::completion_signatures_of_t<sndr_t, env_t>>);
  }

  // [exec.adapt.obj]/4: a pipeable sender adaptor object that accepts only one
  // argument is a pipeable sender adaptor closure object.
  TEST_CASE("into_variant is a sender adaptor closure object", "[adaptors][into_variant]")
  {
    STATIC_REQUIRE(ex::__sender_adaptor_closure<ex::into_variant_t>);
    STATIC_REQUIRE(std::same_as<decltype(ex::into_variant()), ex::into_variant_t>);

    ex::sender auto snd = ex::just(11) | ex::into_variant;
    wait_for_value(std::move(snd), std::variant<std::tuple<int>>{11});
  }

  TEST_CASE("into_variant composes with other closures without parentheses",
            "[adaptors][into_variant]")
  {
    auto            clsur = ex::into_variant | ex::then([](auto var) { return var.index(); });
    ex::sender auto snd   = ex::just(3, 0.1415) | clsur;
    wait_for_value(std::move(snd), std::size_t{0});
  }

  TEST_CASE("into_variant gives its child the receiver's environment forwarded",
            "[adaptors][into_variant]")
  {
    using test_common::fwd_and_local_env_t;
    using test_common::fwd_query;
    using test_common::local_query;

    // The child sees the queries that are forwarded to children...
    auto fwd = ex::into_variant(ex::read_env(fwd_query));
    STATIC_REQUIRE(ex::sender_in<decltype(fwd), fwd_and_local_env_t>);

    // ...and not the others.
    auto local = ex::into_variant(ex::read_env(local_query));
    STATIC_REQUIRE(!ex::sender_in<decltype(local), fwd_and_local_env_t>);
  }
}  // namespace
