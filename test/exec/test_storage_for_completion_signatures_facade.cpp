/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *                         Copyright (c) 2026 Robert Leahy. All rights reserved.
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

// Catch2 must come before any potential import statements
#include <catch2/catch_all.hpp>

#include <exec/storage_for_completion_signatures.hpp>
#include <stdexec/__detail/__sender_facade.hpp>
#include <stdexec/execution.hpp>

#include <exception>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>

namespace ex = STDEXEC;

namespace
{
  template <class Algo>
  struct test_tag
  {};
}  // namespace

template <class Algo>
struct STDEXEC::__facade::__algorithm<test_tag<Algo>> : Algo
{};

namespace
{
  template <class Sndr, class... Sigs>
  inline constexpr bool has_sigs_v =
    ex::__mset_eq<ex::__mapply<ex::__q<ex::__mset>, ex::completion_signatures_of_t<Sndr>>,
                  ex::__mset<Sigs...>>;

  // A sender that completes with a reference to an int that it holds, or with an error
  template <bool Error>
  struct ref_sender
  {
    using sender_concept = ex::sender_tag;
    using completion_signatures =
      ex::completion_signatures<ex::set_value_t(int &), ex::set_error_t(std::exception_ptr)>;

    template <class Receiver>
    struct opstate
    {
      using operation_state_concept = ex::operation_state_tag;

      void start() & noexcept
      {
        // std::make_exception_ptr aborts when exceptions are disabled
        if constexpr (Error)
#if STDEXEC_NO_STDCPP_EXCEPTIONS()
          ex::set_error(std::move(rcvr_), std::exception_ptr());
#else
          ex::set_error(std::move(rcvr_), std::make_exception_ptr(42));
#endif
        else
          ex::set_value(std::move(rcvr_), *value_);
      }

      Receiver rcvr_;
      int     *value_;
    };

    template <class Receiver>
    auto connect(Receiver rcvr) const noexcept -> opstate<Receiver>
    {
      return {std::move(rcvr), value_};
    }

    int *value_;
  };

  // The state of t_store: the receiver, and storage for the child's completions
  template <class Algo, class Sender, class Receiver>
  struct t_store_state
  {
    using storage_t = exec::storage_for_completion_signatures<
      ex::__facade::__completions_of_t<Algo, ex::__facade::__child<0>, Sender, Receiver>>;

    Receiver  __rcvr_;
    storage_t storage;
  };

  struct t_store_base : ex::__facade::__defaults
  {
    template <class Self, class Sender, class Receiver>
    static constexpr auto
    get_state_for(Sender &&, Receiver rcvr) noexcept -> t_store_state<Self, Sender, Receiver>
    {
      return {std::move(rcvr), {}};
    }
  };

  // Stores its child's completion, then sends it with complete()
  struct t_store_complete_algo : t_store_base
  {
    template <class Sender, class Receiver>
    static constexpr auto __get_state(Sender &&sndr, Receiver rcvr) noexcept
    {
      return get_state_for<t_store_complete_algo>(static_cast<Sender &&>(sndr), std::move(rcvr));
    }

    template <class State, class Tag, class... Args>
    static constexpr auto
    __complete(ex::__facade::__child<0>, State &state, Tag tag, Args &&...args) noexcept
    {
      state.storage.arrive(tag, static_cast<Args &&>(args)...);
      return std::move(state.storage).complete(state.__rcvr_);
    }
  };

  // Stores its child's completion, then sends it from a visit (which returns the union of
  // the visitor's tokens)
  struct t_store_visit_algo : t_store_base
  {
    template <class Sender, class Receiver>
    static constexpr auto __get_state(Sender &&sndr, Receiver rcvr) noexcept
    {
      return get_state_for<t_store_visit_algo>(static_cast<Sender &&>(sndr), std::move(rcvr));
    }

    template <class State, class Tag, class... Args>
    static constexpr auto
    __complete(ex::__facade::__child<0>, State &state, Tag tag, Args &&...args) noexcept
    {
      state.storage.arrive(tag, static_cast<Args &&>(args)...);
      return exec::visit_stored_completion(
        ex::__overload{[&]() noexcept { return ex::__facade::__effects<>(); },
                       [&]<class Completion>(Completion &&completion) noexcept
                       {
                         using tag_t = std::remove_cvref_t<Completion>::tag_type;
                         return std::apply(
                           [&]<class... Values>(Values &&...values) noexcept
                           {
                             return ex::__facade::__send(state.__rcvr_,
                                                         tag_t(),
                                                         static_cast<Values &&>(values)...);
                           },
                           static_cast<Completion &&>(completion).forward_arguments());
                       }},
        std::move(state.storage));
    }
  };

  template <class Algo, class Sndr>
  constexpr auto t_store(Sndr sndr)
  {
    return ex::__facade::__sender{test_tag<Algo>(), ex::__ignore(), std::move(sndr)};
  }

  struct int_receiver
  {
    using receiver_concept = ex::receiver_tag;

    // An lvalue is recorded by its address, to check that it was sent by reference
    template <class Int>
      requires std::same_as<std::remove_cvref_t<Int>, int>
    void set_value(Int &&value) noexcept
    {
      if constexpr (std::is_lvalue_reference_v<Int>)
        result_->emplace<1>(&value);
      else
        result_->emplace<2>(value);
    }

    void set_error(std::exception_ptr) noexcept
    {
      result_->emplace<3>();
    }

    void set_stopped() noexcept
    {
      result_->emplace<4>();
    }

    std::variant<std::monostate, int *, int, std::monostate, std::monostate> *result_;
  };

  template <class Algo>
  void check_algorithm()
  {
    // The completions that the storage can send are the completions of the algorithm,
    // with their reference-ness intact.
    static_assert(has_sigs_v<decltype(t_store<Algo>(ref_sender<false>{})),
                             ex::set_value_t(int &),
                             ex::set_error_t(std::exception_ptr)>);
    static_assert(has_sigs_v<decltype(t_store<Algo>(ex::just(1))), ex::set_value_t(int)>);
    static_assert(has_sigs_v<decltype(t_store<Algo>(ex::just_stopped())), ex::set_stopped_t()>);

    int                                                                      value = 5;
    std::variant<std::monostate, int *, int, std::monostate, std::monostate> result;

    auto op = ex::connect(t_store<Algo>(ref_sender<false>{&value}), int_receiver{&result});
    ex::start(op);
    REQUIRE(result.index() == 1);
    CHECK(std::get<1>(result) == &value);

    auto op2 = ex::connect(t_store<Algo>(ref_sender<true>{&value}), int_receiver{&result});
    ex::start(op2);
    CHECK(result.index() == 3);

    auto op3 = ex::connect(t_store<Algo>(ex::just(7)), int_receiver{&result});
    ex::start(op3);
    REQUIRE(result.index() == 2);
    CHECK(std::get<2>(result) == 7);

    auto op4 = ex::connect(t_store<Algo>(ex::just_stopped()), int_receiver{&result});
    ex::start(op4);
    CHECK(result.index() == 4);
  }

  TEST_CASE("A facade algorithm can send a stored completion with complete()",
            "[facade][storage_for_completion_signatures]")
  {
    check_algorithm<t_store_complete_algo>();
  }

  TEST_CASE("A facade algorithm can send a stored completion from a visit",
            "[facade][storage_for_completion_signatures]")
  {
    check_algorithm<t_store_visit_algo>();
  }

  // An internalizing storage whose arguments can throw when they are stored also sends
  // set_error_t(std::exception_ptr).
  struct throwing_copy
  {
    throwing_copy() = default;

    throwing_copy(throwing_copy const &) noexcept(false) {}
  };

  static_assert(has_sigs_v<decltype(t_store<t_store_complete_algo>(ex::just(throwing_copy()))),
                           ex::set_value_t(throwing_copy),
                           ex::set_error_t(std::exception_ptr)>);

  //////////////////////////////////////////////////////////////////////////////////////////
  // complete() in the walk, and visiting with tokens
  using storage_t = exec::storage_for_completion_signatures<
    ex::completion_signatures<ex::set_value_t(int), ex::set_value_t(int &), ex::set_stopped_t()>>;
  using walk_receiver_t = ex::__receiver_archetype<ex::env<>>;

  // With the walk's receiver, complete() returns the token of the completions it can send
  static_assert(
    std::same_as<
      decltype(std::declval<storage_t>().complete(std::declval<walk_receiver_t &>())),
      ex::__facade::__effects<ex::set_value_t(int), ex::set_value_t(int &), ex::set_stopped_t()>>);

  // Otherwise, whether it sent one
  struct any_receiver
  {
    using receiver_concept = ex::receiver_tag;

    template <class... Args>
    void set_value(Args &&...) noexcept
    {}

    void set_stopped() noexcept {}
  };

  static_assert(
    std::same_as<decltype(std::declval<storage_t>().complete(std::declval<any_receiver &>())),
                 bool>);

  // An empty storage's complete() in the walk sends nothing
  static_assert(
    std::same_as<
      decltype(std::declval<exec::storage_for_completion_signatures<ex::completion_signatures<>>>()
                 .complete(std::declval<walk_receiver_t &>())),
      ex::__facade::__effects<>>);

  // Visiting returns the union of the visitor's tokens...
  struct token_visitor
  {
    auto operator()() const noexcept -> ex::__facade::__effects<>
    {
      return {};
    }

    template <class Completion>
    auto operator()(Completion &&) const noexcept
      -> ex::__facade::__effects<typename std::remove_cvref_t<Completion>::signature_type>
    {
      return {};
    }
  };

  static_assert(
    std::same_as<decltype(exec::visit_stored_completion(token_visitor(),
                                                        std::declval<storage_t &>())),
                 ex::__facade::__union_t<ex::__facade::__effects<>,
                                         ex::__facade::__effects<ex::set_value_t(int)>,
                                         ex::__facade::__effects<ex::set_value_t(int &)>,
                                         ex::__facade::__effects<ex::set_stopped_t()>>>);
  static_assert(noexcept(exec::visit_stored_completion(token_visitor(),
                                                       std::declval<storage_t &>())));

  // ... the visitor's result, if it is always the same ...
  static_assert(std::same_as<decltype(exec::visit_stored_completion([](auto &&...) { return 1; },
                                                                    std::declval<storage_t &>())),
                             int>);

  // ... and nothing, if the results differ and are not tokens.
  struct mixed_visitor
  {
    auto operator()() const -> int
    {
      return 0;
    }

    template <class Completion>
    auto operator()(Completion &&) const -> long
    {
      return 0;
    }
  };

  template <class Visitor>
  concept deduced_visitable = requires(Visitor visitor, storage_t &storage) {
    exec::visit_stored_completion(visitor, storage);
  };

  static_assert(!deduced_visitable<mixed_visitor>);
  static_assert(requires(storage_t &storage) {
    { exec::visit_stored_completion<long>(mixed_visitor(), storage) } -> std::same_as<long>;
  });

  TEST_CASE("Visiting a stored completion with tokens visits the stored completion",
            "[facade][storage_for_completion_signatures]")
  {
    storage_t          storage;
    std::optional<int> seen;
    auto               visitor = ex::__overload{
      [&]() noexcept { return ex::__facade::__effects<>(); },
      [&]<class Completion>(Completion &&completion) noexcept
      {
        if constexpr (std::same_as<typename std::remove_cvref_t<Completion>::signature_type,
                                                 ex::set_value_t(int)>)
          seen = std::get<0>(completion.forward_arguments());
        return ex::__facade::__effects<ex::set_value_t(int)>();
      }};
    (void) exec::visit_stored_completion(visitor, storage);
    CHECK(!seen);
    storage.arrive(ex::set_value, 3);
    (void) exec::visit_stored_completion(visitor, storage);
    CHECK(seen == 3);
  }
}  // namespace
