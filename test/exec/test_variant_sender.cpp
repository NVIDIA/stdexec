/*
 * Copyright (c) Maikel Nadolski
 * Copyright (c) 2023 NVIDIA Corporation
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

#include <exec/variant_sender.hpp>

#include <test_common/catch2.hpp>

#include <type_traits>
#include <utility>

using namespace STDEXEC;
using namespace exec;

namespace
{

  template <class... Ts>
  struct overloaded : Ts...
  {
    using Ts::operator()...;
  };
  template <class... Ts>
  overloaded(Ts...) -> overloaded<Ts...>;

  using just_int_t       = decltype(just(0));
  using just_void_t      = decltype(just());
  using just_then_void_t = decltype(then(just(), [] {}));

  struct throwing_move_sender
  {
    using sender_concept        = sender_tag;
    using completion_signatures = STDEXEC::completion_signatures<set_value_t()>;

    throwing_move_sender()                             = default;
    throwing_move_sender(throwing_move_sender const &) = default;
    throwing_move_sender(throwing_move_sender &&) noexcept(false) {}
  };

  using throwing_variant_sender_t = variant_sender<throwing_move_sender>;

  TEST_CASE("variant_sender - default constructible", "[types][variant_sender]")
  {
    variant_sender<just_void_t, just_int_t> variant{just()};
    STATIC_REQUIRE(sender_in<decltype(variant)>);
    CHECK(variant.index() == 0);
  }

  TEST_CASE("variant_sender - sender_of concept", "[types][variant_sender]")
  {
    variant_sender<just_void_t, just_then_void_t> variant{just()};
    STATIC_REQUIRE(sender_of<decltype(variant), set_value_t()>);
  }

  TEST_CASE("variant_sender - throwing move exception guarantees", "[types][variant_sender]")
  {
    STATIC_REQUIRE_FALSE(std::is_nothrow_move_constructible_v<throwing_variant_sender_t>);
    STATIC_REQUIRE_FALSE(std::is_nothrow_move_assignable_v<throwing_variant_sender_t>);
    STATIC_REQUIRE_FALSE(noexcept(std::declval<throwing_variant_sender_t &>().swap(
      std::declval<throwing_variant_sender_t &>())));
  }

  TEST_CASE("variant_sender - preserve the index of a repeated sender type",
            "[types][variant_sender]")
  {
    using variant_t = variant_sender<just_int_t, just_int_t>;
    variant_t source{just(0)};
    source.emplace<1>(just(42));

    variant_t copy{source};
    CHECK(copy.index() == 1);
    variant_t moved{std::move(source)};
    CHECK(moved.index() == 1);

    source.emplace<1>(just(42));
    variant_t assigned{just(0)};
    assigned = source;
    CHECK(assigned.index() == 1);
    variant_t target{just(0)};
    target = std::move(source);
    CHECK(target.index() == 1);

    source.emplace<1>(just(42));
    variant_t first{just(7)};
    first.swap(source);
    CHECK(first.index() == 1);
    CHECK(source.index() == 0);
    CHECK(std::get<0>(sync_wait(first).value()) == 42);
    CHECK(std::get<0>(sync_wait(source).value()) == 7);
  }

  TEST_CASE("variant_sender - using an overloaded then adaptor", "[types][variant_sender]")
  {
    variant_sender<just_void_t, just_int_t> variant = just();
    int                                     index   = -1;
    STATIC_REQUIRE(sender<variant_sender<just_void_t, just_int_t>>);
    sync_wait(variant | then([&index](auto... xs) { index = sizeof...(xs); }));
    CHECK(index == 0);

    variant.emplace<1>(just(42));
    auto [value] = sync_wait(variant
                             | then(overloaded{[&index]
                                               {
                                                 index = 0;
                                                 return 0;
                                               },
                                               [&index](int xs)
                                               {
                                                 index = 1;
                                                 return xs;
                                               }}))
                     .value();
    CHECK(index == 1);
    CHECK(value == 42);
  }
}  // namespace
