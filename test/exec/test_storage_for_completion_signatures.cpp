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

#include <exec/storage_for_completion_signatures.hpp>

#include <stdexec/execution.hpp>

#include <concepts>
#include <exception>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <test_common/catch2.hpp>
#include <test_common/receivers.hpp>
#include <test_common/type_helpers.hpp>

namespace ex = STDEXEC;

namespace
{
  template <class Completion>
  using signature_of_t = std::remove_cvref_t<Completion>::signature_type;

  struct ignore_arguments
  {
    void operator()(auto&&...) const noexcept {}
  };

  // Checks that the storage holds a completion of the given signature, and passes its
  // arguments to check
  template <class Signature, class Storage, class Check = ignore_arguments>
  void expect_stored(Storage&& storage, Check check = {})
  {
    exec::visit_stored_completion(
      ex::__overload{[] { FAIL("Unexpected empty storage"); },
                     [&]<class Completion>(Completion&& completion)
                     {
                       if constexpr (std::same_as<signature_of_t<Completion>, Signature>)
                       {
                         std::apply(check,
                                    static_cast<Completion&&>(completion).forward_arguments());
                       }
                       else
                       {
                         FAIL("Unexpected completion");
                       }
                     }},
      static_cast<Storage&&>(storage));
  }

  template <class... Storages>
  void expect_empty(Storages&&... storages)
  {
    bool visited = false;
    exec::visit_stored_completion(ex::__overload{[&] { visited = true; },
                                                 [](auto&&...) { FAIL("Unexpected completion"); }},
                                  static_cast<Storages&&>(storages)...);
    CHECK(visited);
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  template <class Exception>
  void expect_exception(std::exception_ptr const & eptr, char const * what)
  {
    REQUIRE(eptr);
    CHECK_THROWS_MATCHES(std::rethrow_exception(eptr), Exception, Catch::Matchers::Message(what));
  }
#endif

  template <class Storage, class Value>
  concept can_arrive_set_value_with = requires(Storage& storage, Value&& value) {
    storage.arrive(ex::set_value, static_cast<Value&&>(value));
  };

  template <class Storage, class Error>
  concept can_arrive_set_error_with = requires(Storage& storage, Error&& error) {
    storage.arrive(ex::set_error, static_cast<Error&&>(error));
  };

  struct throwing_move
  {
    throwing_move() = default;

    throwing_move(throwing_move&& other)
    {
      if (other.throws)
      {
        STDEXEC_THROW(std::runtime_error("Throwing as requested"));
      }
      other.moved = true;
    }

    bool throws = false;
    bool moved  = false;
  };

  TEST_CASE("A stored completion exposes its tag and arguments",
            "[storage_for_completion_signatures]")
  {
    using completion = exec::storage_for_completion_signature<ex::set_value_t(int, int&)>;

    static_assert(std::same_as<completion::tag_type, ex::set_value_t>);
    static_assert(std::same_as<completion::signature_type, ex::set_value_t(int, int&)>);
    static_assert(std::same_as<decltype(completion::tag()), ex::set_value_t>);
    static_assert(noexcept(completion::tag()));
    static_assert(std::is_constructible_v<completion, ex::set_value_t, int, int&>);
    static_assert(!std::is_constructible_v<completion, int, int&>);
    static_assert(std::same_as<decltype(std::declval<completion&>().forward_arguments()),
                               std::tuple<int&, int&>>);
    static_assert(std::same_as<decltype(std::declval<completion const &>().forward_arguments()),
                               std::tuple<int const &, int&>>);
    static_assert(std::same_as<decltype(std::declval<completion&&>().forward_arguments()),
                               std::tuple<int&&, int&>>);
    static_assert(std::same_as<decltype(std::declval<completion const &&>().forward_arguments()),
                               std::tuple<int const &&, int&>>);

    int        referenced = 42;
    completion stored{ex::set_value, 13, referenced};
    auto       arguments = stored.forward_arguments();
    CHECK(std::get<0>(arguments) == 13);
    CHECK(&std::get<1>(arguments) == &referenced);

    auto const & const_stored                     = stored;
    std::get<1>(const_stored.forward_arguments()) = 99;
    CHECK(referenced == 99);
  }

  TEST_CASE("A stored completion's arguments are direct-initialized",
            "[storage_for_completion_signatures]")
  {
    using vector_completion =
      exec::storage_for_completion_signature<ex::set_value_t(std::vector<int>)>;
    using int_completion = exec::storage_for_completion_signature<ex::set_value_t(int)>;

    static_assert(std::is_constructible_v<vector_completion, ex::set_value_t, int>);
    CHECK(std::get<0>(vector_completion(ex::set_value, 3).forward_arguments()).size() == 3);
    static_assert(std::is_constructible_v<int_completion, ex::set_value_t, double>);
    CHECK(std::get<0>(int_completion(ex::set_value, 2.5).forward_arguments()) == 2);
  }

  TEST_CASE("A stored completion with many arguments is sent as it was stored",
            "[storage_for_completion_signatures]")
  {
    using signatures =
      ex::completion_signatures<ex::set_value_t(int, int, int, int, int, int, int, int, int&)>;

    struct receiver
    {
      using receiver_concept = ex::receiver_t;

      void set_value(int  zero,
                     int  one,
                     int  two,
                     int  three,
                     int  four,
                     int  five,
                     int  six,
                     int  seven,
                     int& last) && noexcept
      {
        *sum_ = zero + one + two + three + four + five + six + seven + last;
        CHECK(&last == last_);
      }

      int* sum_;
      int* last_;
    };

    int                                                 sum  = 0;
    int                                                 last = 8;
    exec::storage_for_completion_signatures<signatures> storage;
    storage.arrive(ex::set_value, 0, 1, 2, 3, 4, 5, 6, 7, last);
    CHECK(std::move(storage).complete(receiver{&sum, &last}));
    CHECK(sum == 36);
  }

  TEST_CASE("A by-value signature does not match an lvalue", "[storage_for_completion_signatures]")
  {
    struct copyable
    {};

    using storage_type =
      exec::storage_for_completion_signatures<ex::completion_signatures<ex::set_value_t(copyable)>>;

    static_assert(can_arrive_set_value_with<storage_type, copyable>);
    static_assert(!can_arrive_set_value_with<storage_type, copyable&>);
  }

  TEST_CASE("Storage for no completion signatures holds nothing",
            "[storage_for_completion_signatures]")
  {
    using storage_type = exec::storage_for_completion_signatures<ex::completion_signatures<>>;

    static_assert(std::is_empty_v<storage_type>);
    static_assert(std::same_as<storage_type::completion_signatures, ex::completion_signatures<>>);

    storage_type storage;
    static_assert(noexcept(storage.has_completion()));
    CHECK(!storage.has_completion());
    expect_empty(storage);

    struct receiver
    {
      using receiver_concept = ex::receiver_t;

      explicit receiver(bool* moved) noexcept
        : moved_(moved)
      {}

      receiver(receiver&& other) noexcept
        : moved_(other.moved_)
      {
        *moved_ = true;
      }

      void set_value() noexcept
      {
        FAIL("Unexpected value");
      }

      bool* moved_;
    };

    bool moved = false;
    CHECK(!std::move(storage).complete(receiver(&moved)));
    CHECK(!moved);
  }

  TEST_CASE("Each kind of stored completion can be visited", "[storage_for_completion_signatures]")
  {
    using signatures   = ex::completion_signatures<ex::set_value_t(int),
                                                   ex::set_stopped_t(),
                                                   ex::set_error_t(std::error_code)>;
    using storage_type = exec::storage_for_completion_signatures<signatures>;

    static_assert(set_equivalent<signatures, storage_type::completion_signatures>);

    {
      storage_type storage;
      CHECK(!storage.has_completion());
      expect_empty(storage);
    }
    {
      storage_type storage;
      static_assert(noexcept(storage.arrive(ex::set_stopped)));
      storage.arrive(ex::set_stopped);
      CHECK(storage.has_completion());
      expect_stored<ex::set_stopped_t()>(std::move(storage));
    }
    {
      storage_type storage;
      static_assert(noexcept(storage.arrive(ex::set_value, 5)));
      storage.arrive(ex::set_value, 5);
      expect_stored<ex::set_value_t(int)>(std::move(storage),
                                          [](int&& value) { CHECK(value == 5); });
    }
    {
      storage_type storage;
      static_assert(noexcept(storage.arrive(ex::set_error, std::error_code())));
      storage.arrive(ex::set_error, make_error_code(std::errc::no_such_file_or_directory));
      expect_stored<ex::set_error_t(std::error_code)>(
        std::move(storage),
        [](std::error_code&& error)
        { CHECK(error == make_error_code(std::errc::no_such_file_or_directory)); });
    }
  }

  TEST_CASE("A stored completion is visited with the storage's value category",
            "[storage_for_completion_signatures]")
  {
    using storage_type = exec::storage_for_completion_signatures<
      ex::completion_signatures<ex::set_value_t(int, int&)>>;

    int          referenced = 42;
    storage_type storage;
    storage.arrive(ex::set_value, 13, referenced);

    expect_stored<ex::set_value_t(int, int&)>(storage,
                                              [&](int& value, int& reference)
                                              {
                                                CHECK(value == 13);
                                                CHECK(&reference == &referenced);
                                              });

    exec::visit_stored_completion(
      ex::__overload{[] { FAIL("Unexpected empty storage"); },
                     []<class Completion>(Completion&& completion)
                     {
                       static_assert(std::is_const_v<std::remove_reference_t<Completion>>);
                       std::get<1>(completion.forward_arguments()) = 99;
                     }},
      std::as_const(storage));
    CHECK(referenced == 99);
  }

  TEST_CASE("Multiple stored completions are visited together",
            "[storage_for_completion_signatures]")
  {
    exec::storage_for_completion_signatures<ex::completion_signatures<ex::set_value_t(int)>> first;
    exec::storage_for_completion_signatures<
      ex::completion_signatures<ex::set_error_t(std::exception_ptr)>>
      second;
    exec::storage_for_completion_signatures<ex::completion_signatures<ex::set_value_t(int&)>> third;

    int referenced = 42;
    first.arrive(ex::set_value, 13);
    second.arrive(ex::set_error, std::exception_ptr{});
    third.arrive(ex::set_value, referenced);

    bool visited = false;
    exec::visit_stored_completion(
      ex::__overload{[] { FAIL("Unexpected empty storage"); },
                     [&]<class First, class Second, class Third>(First&&  first_completion,
                                                                 Second&& second_completion,
                                                                 Third&&  third_completion)
                     {
                       visited = true;
                       static_assert(std::same_as<signature_of_t<First>, ex::set_value_t(int)>);
                       static_assert(
                         std::same_as<signature_of_t<Second>, ex::set_error_t(std::exception_ptr)>);
                       static_assert(std::same_as<signature_of_t<Third>, ex::set_value_t(int&)>);
                       CHECK(std::get<0>(first_completion.forward_arguments()) == 13);
                       CHECK(!std::get<0>(second_completion.forward_arguments()));
                       CHECK(&std::get<0>(third_completion.forward_arguments()) == &referenced);
                     }},
      std::move(first),
      std::move(second),
      std::move(third));
    CHECK(visited);
  }

  TEST_CASE("Visiting is noexcept when every invocation of the visitor is",
            "[storage_for_completion_signatures]")
  {
    exec::storage_for_completion_signatures<ex::completion_signatures<ex::set_value_t(int)>>
      storage;

    static_assert(noexcept(
      exec::visit_stored_completion(ex::__overload{[]() noexcept {}, [](auto&&) noexcept {}},
                                    storage)));
    static_assert(!noexcept(
      exec::visit_stored_completion(ex::__overload{[] {}, [](auto&&) noexcept {}}, storage)));
    static_assert(!noexcept(
      exec::visit_stored_completion(ex::__overload{[]() noexcept {}, [](auto&&) {}}, storage)));

    exec::storage_for_completion_signatures<ex::completion_signatures<>> none;
    static_assert(noexcept(exec::visit_stored_completion([]() noexcept {}, none)));
  }

  TEST_CASE("Visiting any empty storage invokes the visitor with no arguments",
            "[storage_for_completion_signatures]")
  {
    using storage_type =
      exec::storage_for_completion_signatures<ex::completion_signatures<ex::set_value_t(int)>>;

    storage_type empty;
    storage_type full;
    full.arrive(ex::set_value, 13);

    expect_empty(empty);
    expect_empty(full, empty);
    expect_empty(empty, full);
  }

  TEST_CASE("Visiting returns the visitor's result", "[storage_for_completion_signatures]")
  {
    using storage_type =
      exec::storage_for_completion_signatures<ex::completion_signatures<ex::set_value_t(int)>>;

    storage_type empty;
    storage_type full;
    full.arrive(ex::set_value, 42);

    auto const classify =
      ex::__overload{[]() noexcept { return 0; },
                     [](auto&&... completions) noexcept
                     { return (std::get<0>(completions.forward_arguments()) + ...); }};

    static_assert(std::same_as<decltype(exec::visit_stored_completion(classify, empty)), int>);
    static_assert(noexcept(exec::visit_stored_completion(classify, empty)));
    CHECK(exec::visit_stored_completion(classify, empty) == 0);
    CHECK(exec::visit_stored_completion(classify, full) == 42);
    CHECK(exec::visit_stored_completion(classify, full, full) == 84);

    static_assert(
      std::same_as<decltype(exec::visit_stored_completion<long>(classify, full)), long>);
    static_assert(noexcept(exec::visit_stored_completion<long>(classify, full)));
    CHECK(exec::visit_stored_completion<long>(classify, full) == 42L);

    exec::storage_for_completion_signatures<ex::completion_signatures<>> none;
    static_assert(std::same_as<decltype(exec::visit_stored_completion(classify, none)), int>);
    CHECK(exec::visit_stored_completion(classify, none) == 0);
    CHECK(exec::visit_stored_completion(classify, full, none) == 0);
    CHECK(exec::visit_stored_completion(classify, none, full) == 0);
  }

  TEST_CASE("A stored completion can be sent to a receiver", "[storage_for_completion_signatures]")
  {
    using storage_type = exec::storage_for_completion_signatures<
      ex::completion_signatures<ex::set_value_t(),
                                ex::set_stopped_t(),
                                ex::set_error_t(std::exception_ptr)>>;

    {
      storage_type storage;
      storage.arrive(ex::set_value);
      CHECK(std::move(storage).complete(expect_void_receiver{}));
    }
    {
      struct receiver
      {
        using receiver_concept = ex::receiver_t;

        void set_value() noexcept
        {
          FAIL("Unexpected value");
        }

        void set_stopped() noexcept
        {
          FAIL("Unexpected stopped");
        }

        // The exception_ptr sent must not refer into the storage, which this destroys
        void set_error(std::exception_ptr&& error) noexcept
        {
          REQUIRE(storage_);
          storage_->reset();
          *error_ = std::move(error);
        }

        std::optional<storage_type>* storage_;
        std::exception_ptr*          error_;
      };

      std::optional<storage_type> storage(std::in_place);
      // std::make_exception_ptr aborts when exceptions are disabled
#if STDEXEC_NO_STDCPP_EXCEPTIONS()
      storage->arrive(ex::set_error, std::exception_ptr());
#else
      storage->arrive(ex::set_error, std::make_exception_ptr(std::logic_error("TEST")));
#endif
      std::exception_ptr error;
      CHECK(std::move(*storage).complete(receiver{&storage, &error}));
      CHECK(!storage);
#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
      expect_exception<std::logic_error>(error, "TEST");
#endif
    }
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("Sending a stored value whose move throws sends the exception as an error",
            "[storage_for_completion_signatures]")
  {
    using storage_type = exec::storage_for_completion_signatures<
      ex::completion_signatures<ex::set_value_t(throwing_move)>>;

    struct receiver
    {
      using receiver_concept = ex::receiver_t;

      void set_value(throwing_move&&) noexcept
      {
        FAIL("Unexpected value");
      }

      void set_error(std::exception_ptr&& error) noexcept
      {
        *error_ = std::move(error);
      }

      std::exception_ptr* error_;
    };

    storage_type storage;
    storage.arrive(ex::set_value, throwing_move{});
    expect_stored<ex::set_value_t(throwing_move)>(storage,
                                                  [](throwing_move& value)
                                                  { value.throws = true; });

    std::exception_ptr error;
    CHECK(std::move(storage).complete(receiver{&error}));
    expect_exception<std::runtime_error>(error, "Throwing as requested");
  }

  TEST_CASE("Storing a value whose move throws stores the exception as an error",
            "[storage_for_completion_signatures]")
  {
    using storage_type = exec::storage_for_completion_signatures<
      ex::completion_signatures<ex::set_value_t(throwing_move)>>;

    static_assert(storage_type::nothrow_arrive);
    static_assert(set_equivalent<ex::completion_signatures<ex::set_value_t(throwing_move),
                                                           ex::set_error_t(std::exception_ptr)>,
                                 storage_type::completion_signatures>);
    static_assert(!can_arrive_set_error_with<storage_type, std::exception_ptr>);

    {
      storage_type  storage;
      throwing_move value;
      value.throws = true;
      static_assert(noexcept(storage.arrive(ex::set_value, std::move(value))));
      storage.arrive(ex::set_value, std::move(value));
      expect_stored<ex::set_error_t(std::exception_ptr)>(
        std::move(storage),
        [](std::exception_ptr&& error)
        { expect_exception<std::runtime_error>(error, "Throwing as requested"); });
    }
    {
      storage_type storage;
      storage.arrive(ex::set_value, throwing_move{});
      expect_stored<ex::set_value_t(throwing_move)>(std::move(storage));
    }
  }

  TEST_CASE("Storage can propagate the exception thrown while storing a value",
            "[storage_for_completion_signatures]")
  {
    using signatures   = ex::completion_signatures<ex::set_value_t(throwing_move)>;
    using storage_type = exec::storage_for_completion_signatures<
      signatures,
      exec::storage_for_completion_signatures_error_policy::propagate>;

    static_assert(!storage_type::nothrow_arrive);
    static_assert(std::same_as<storage_type::completion_signatures, signatures>);
    static_assert(!noexcept(
      std::declval<storage_type&>().arrive(ex::set_value, std::declval<throwing_move>())));

    storage_type  storage;
    throwing_move value;
    value.throws = true;
    CHECK_THROWS_AS(storage.arrive(ex::set_value, std::move(value)), std::runtime_error);
    CHECK(!value.moved);
    expect_empty(storage);
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()

  TEST_CASE("Storing a reference cannot throw", "[storage_for_completion_signatures]")
  {
    {
      using signatures   = ex::completion_signatures<ex::set_value_t(throwing_move&)>;
      using storage_type = exec::storage_for_completion_signatures<signatures>;

      static_assert(std::same_as<storage_type::completion_signatures, signatures>);
      throwing_move value;
      storage_type  storage;
      storage.arrive(ex::set_value, value);
      expect_stored<ex::set_value_t(throwing_move&)>(std::move(storage),
                                                     [&](throwing_move& stored)
                                                     { CHECK(&stored == &value); });
    }
    {
      using signatures   = ex::completion_signatures<ex::set_value_t(throwing_move&&)>;
      using storage_type = exec::storage_for_completion_signatures<signatures>;

      static_assert(std::same_as<storage_type::completion_signatures, signatures>);
      throwing_move value;
      storage_type  storage;
      storage.arrive(ex::set_value, std::move(value));
      expect_stored<ex::set_value_t(throwing_move&&)>(std::move(storage),
                                                      [&](throwing_move&& stored)
                                                      { CHECK(&stored == &value); });
    }
  }

  TEST_CASE("Propagating storage is noexcept when storing is",
            "[storage_for_completion_signatures]")
  {
    using signatures   = ex::completion_signatures<ex::set_value_t(int)>;
    using storage_type = exec::storage_for_completion_signatures<
      signatures,
      exec::storage_for_completion_signatures_error_policy::propagate>;

    static_assert(storage_type::nothrow_arrive);
    static_assert(std::same_as<storage_type::completion_signatures, signatures>);

    storage_type storage;
    static_assert(noexcept(storage.arrive(ex::set_value, 42)));
    storage.arrive(ex::set_value, 42);
    expect_stored<ex::set_value_t(int)>(std::move(storage),
                                        [](int&& value) { CHECK(value == 42); });
  }

  TEST_CASE("Duplicate completion signatures are stored once",
            "[storage_for_completion_signatures]")
  {
    using duplicated   = ex::completion_signatures<ex::set_value_t(int), ex::set_value_t(int)>;
    using deduplicated = ex::completion_signatures<ex::set_value_t(int)>;
    using storage_type = exec::storage_for_completion_signatures<
      duplicated,
      exec::storage_for_completion_signatures_error_policy::propagate>;

    static_assert(
      std::same_as<exec::storage_for_completion_signatures<duplicated>::completion_signatures,
                   deduplicated>);
    static_assert(std::same_as<storage_type::completion_signatures, deduplicated>);
    static_assert(std::same_as<decltype(storage_type::get_completion_signatures()), deduplicated>);

    storage_type storage;
    storage.arrive(ex::set_value, 42);
    expect_stored<ex::set_value_t(int)>(std::move(storage),
                                        [](int&& value) { CHECK(value == 42); });
  }

#if STDEXEC_NO_STDCPP_CONSTEXPR_EXCEPTIONS()
  TEST_CASE("Storage rejects ambiguous or non-persistable completion signatures",
            "[storage_for_completion_signatures]")
  {
    struct not_move_constructible
    {
      not_move_constructible()                         = default;
      not_move_constructible(not_move_constructible&&) = delete;
    };

    using ambiguous = exec::storage_for_completion_signatures<
      ex::completion_signatures<ex::set_value_t(int), ex::set_value_t(int&&)>>;
    using non_persistable = exec::storage_for_completion_signatures<
      ex::completion_signatures<ex::set_value_t(not_move_constructible)>>;

    static_assert(ex::__merror<decltype(ambiguous::get_completion_signatures())>);
    static_assert(ex::__merror<decltype(non_persistable::get_completion_signatures())>);
  }
#endif

  TEST_CASE("Storage distinguishes const rvalues from values",
            "[storage_for_completion_signatures]")
  {
    using signatures =
      ex::completion_signatures<ex::set_value_t(int), ex::set_value_t(int const &&)>;
    using storage_type = exec::storage_for_completion_signatures<signatures>;

    static_assert(!ex::__merror<decltype(storage_type::get_completion_signatures())>);
    static_assert(set_equivalent<storage_type::completion_signatures, signatures>);

    {
      storage_type storage;
      int const    value = 5;
      storage.arrive(ex::set_value, std::move(value));
      expect_stored<ex::set_value_t(int const &&)>(storage,
                                                   [](int const & stored) { CHECK(stored == 5); });
    }
    {
      storage_type storage;
      storage.arrive(ex::set_value, 6);
      expect_stored<ex::set_value_t(int)>(storage, [](int& stored) { CHECK(stored == 6); });
    }
  }
}  // namespace
