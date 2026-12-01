/*
 * Copyright (c) 2026 NVIDIA Corporation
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

namespace ex = STDEXEC;

// Building a sender tree must move each sender argument O(1) times per algorithm
// call. If an algorithm moves its sender extra times (for example, by checking
// that the result is well-formed in a function that takes and returns the sender
// by value), the number of moves of the innermost sender grows with the depth of
// the tree, and the cost of building a tree becomes quadratic.

namespace
{
  struct counting_sender
  {
    using sender_concept = ex::sender_t;
    using completion_signatures =
      ex::completion_signatures<ex::set_value_t(), ex::set_error_t(int), ex::set_stopped_t()>;

    inline static int moves = 0;

    counting_sender() = default;

    counting_sender(counting_sender&&) noexcept
    {
      ++moves;
    }

    counting_sender(counting_sender const &)              = delete;
    auto operator=(counting_sender&&) -> counting_sender& = delete;
  };

  constexpr int depth = 4;

  // Applies `adapt` `depth` times and returns how many times the innermost sender was moved.
  template <class Adapt>
  auto count_moves(Adapt adapt) -> int
  {
    counting_sender::moves = 0;
    auto snd               = adapt(adapt(adapt(adapt(counting_sender{}))));
    static_assert(ex::sender<decltype(snd)>);
    (void) snd;
    return counting_sender::moves;
  }

  // Each level of the tree moves the sender it adapts exactly once: into its child slot.
  TEST_CASE("building a sender tree does not move senders more than once per level",
            "[adaptors][moves]")
  {
    SECTION("then")
    {
      CHECK(count_moves([](auto s) { return ex::then(std::move(s), [] {}); }) == depth);
    }
    SECTION("upon_error")
    {
      CHECK(count_moves([](auto s) { return ex::upon_error(std::move(s), [](auto) {}); }) == depth);
    }
    SECTION("upon_stopped")
    {
      CHECK(count_moves([](auto s) { return ex::upon_stopped(std::move(s), [] {}); }) == depth);
    }
    SECTION("let_value")
    {
      CHECK(
        count_moves([](auto s) { return ex::let_value(std::move(s), [] { return ex::just(); }); })
        == depth);
    }
    SECTION("bulk")
    {
      CHECK(count_moves([](auto s) { return ex::bulk(std::move(s), ex::par, 1, [](int) {}); })
            == depth);
    }
    SECTION("continues_on")
    {
      CHECK(
        count_moves([](auto s) { return ex::continues_on(std::move(s), ex::inline_scheduler()); })
        == depth);
    }
    SECTION("into_variant")
    {
      CHECK(count_moves([](auto s) { return ex::into_variant(std::move(s)); }) == depth);
    }
    SECTION("stopped_as_error")
    {
      CHECK(count_moves([](auto s) { return ex::stopped_as_error(std::move(s), 0); }) == depth);
    }
    SECTION("when_all")
    {
      CHECK(count_moves([](auto s) { return ex::when_all(std::move(s), ex::just()); }) == depth);
    }
    SECTION("pipe syntax")
    {
      counting_sender::moves = 0;
      auto snd = counting_sender{} | ex::then([] {}) | ex::then([] {}) | ex::then([] {})
               | ex::then([] {});
      (void) snd;
      CHECK(counting_sender::moves == depth);
    }
  }
}  // namespace
