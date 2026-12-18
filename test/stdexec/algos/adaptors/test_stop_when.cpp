/*
 * Copyright (c) 2025 Ian Petersen
 * Copyright (c) 2025 NVIDIA Corporation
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

#include <test_common/receivers.hpp>

#include <functional>
#include <optional>
#include <thread>
#include <utility>

#if __has_include(<stop_token>)

#  include <stop_token>

#endif

namespace ex = STDEXEC;

namespace
{
  TEST_CASE("stop-when of an unstoppable token is the identity", "[adaptors][stop-when]")
  {
    auto snd           = ex::just(42);
    auto checkIdentity = []<class Sender>(Sender&& snd)
    {
      auto&& result = ex::__stop_when(std::forward<Sender>(snd), ex::never_stop_token{});
      REQUIRE((!std::is_reference_v<Sender> || &snd == &result));
      auto [tag, tupl] = result;
      auto [value]     = tupl;
      REQUIRE(value == 42);
    };

    checkIdentity(snd);
    checkIdentity(std::as_const(snd));
    checkIdentity(std::move(snd));
  }

  TEST_CASE("stop-when(just(), token) returns a sender", "[adaptors][stop-when]")
  {
    ex::inplace_stop_source source;
    auto                    snd = ex::__stop_when(ex::just(), source.get_token());
    STATIC_REQUIRE(ex::sender<decltype(snd)>);
    wait_for_value(snd);
  }

  auto isTokenStoppable()
  {
    return ex::read_env(ex::get_stop_token)
         | ex::then([](auto token) noexcept { return token.stop_possible(); });
  }

  TEST_CASE("stop-when substitutes its token when the receiver's token is unstoppable",
            "[adaptors][stop-when]")
  {
    // check that, by default, wait_for_value provides an unstoppable stop token
    wait_for_value(isTokenStoppable(), false);

    // now, check that stop-when mixes in a stoppable token

    ex::inplace_stop_source source;

    REQUIRE(source.get_token().stop_possible());

    wait_for_value(ex::__stop_when(isTokenStoppable(), source.get_token()), true);
  }

#if !STDEXEC_USE_MODULES()
  // TODO: figure out why this fails in a modules build
  TEST_CASE("callbacks registered with an already-stopped fused token run exactly once",
            "[adaptors][stop-when]")
  {
    // Regression test for #2326: the first token is already stopped when the
    // callback is registered, so the function must run once, at registration,
    // and never again when the second token is stopped later.
    ex::inplace_stop_source first, second;
    first.request_stop();

    int  calls        = 0;
    int  atReg        = -1;
    auto makeCallback = [](auto token, auto fn) noexcept
    {
      using cb_t = decltype(token)::template callback_type<decltype(fn)>;
      return std::optional<cb_t>(std::in_place, std::move(token), std::move(fn));
    };

    ex::sync_wait(ex::__stop_when(ex::__stop_when(ex::read_env(ex::get_stop_token)
                                                    | ex::then(
                                                      [&](auto token) noexcept
                                                      {
                                                        auto cb = makeCallback(token,
                                                                               [&]() noexcept
                                                                               { ++calls; });
                                                        atReg   = calls;
                                                        second.request_stop();
                                                      }),
                                                  first.get_token()),
                                  second.get_token()));

    REQUIRE(atReg == 1);
    REQUIRE(calls == 1);
  }
#endif

#if !STDEXEC_USE_MODULES()
  // TODO: figure out why this fails in a modules build
  TEST_CASE("stop-when fuses its token with the receiver's when both are stoppable",
            "[adaptors][stop-when]")
  {
    ex::inplace_stop_source source;
    wait_for_value(ex::__stop_when(ex::__stop_when(isTokenStoppable(), source.get_token()),
                                   source.get_token()),
                   true);
  }
#endif

  template <std::invocable Fn>
  ex::sender auto make_stop_callback(Fn&& fn) noexcept
  {
    return ex::read_env(ex::get_stop_token)
         | ex::then(
             [fn = std::forward<Fn>(fn)](auto token) mutable noexcept
             {
               using cb_t = decltype(token)::template callback_type<std::remove_cvref_t<Fn>>;
               return std::optional<cb_t>(std::in_place, std::move(token), std::move(fn));
             });
  }

#if !STDEXEC_USE_MODULES()
  // TODO: figure out why this fails in a modules build
  TEST_CASE("callbacks registered with stop-when's token can be invoked", "[adaptors][stop-when]")
  {
    int  invokeCount = 0;
    auto snd         = make_stop_callback([&invokeCount]() noexcept { invokeCount++; });

    {
      ex::inplace_stop_source source;
      wait_for_value(snd
                       | ex::then(
                         [&](auto&& optCallback) noexcept
                         {
                           source.request_stop();
                           optCallback.reset();
                           return invokeCount;
                         }),
                     0);
    }

    {
      ex::inplace_stop_source source;

      wait_for_value(ex::__stop_when(snd, source.get_token())
                       | ex::then(
                         [&](auto&& optCallback) noexcept
                         {
                           source.request_stop();
                           optCallback.reset();
                           return invokeCount;
                         }),
                     1);
    }

    {
      ex::inplace_stop_source source1;
      ex::inplace_stop_source source2;

      wait_for_value(ex::__stop_when(snd, source2.get_token())
                       | ex::then(
                         [&](auto&& optCallback) noexcept
                         {
                           source1.request_stop();
                           source2.request_stop();
                           optCallback.reset();
                           return invokeCount;
                         })
                       | ex::write_env(ex::prop(ex::get_stop_token, source1.get_token())),
                     2);
    }
  }

#  if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
  TEST_CASE("stop-when fuses its token with a std::stop_token", "[adaptors][stop-when]")
  {
    int  invokeCount = 0;
    auto snd         = make_stop_callback([&invokeCount]() noexcept { invokeCount++; });

    // Stop requested through the receiver's std::stop_token.
    {
      std::stop_source        outer;
      ex::inplace_stop_source inner;

      wait_for_value(ex::__stop_when(snd, inner.get_token())
                       | ex::then(
                         [&](auto&& optCallback) noexcept
                         {
                           outer.request_stop();
                           optCallback.reset();
                           return invokeCount;
                         })
                       | ex::write_env(ex::prop(ex::get_stop_token, outer.get_token())),
                     1);
    }

    // Stop requested through stop-when's own token.
    {
      std::stop_source        outer;
      ex::inplace_stop_source inner;

      wait_for_value(ex::__stop_when(snd, inner.get_token())
                       | ex::then(
                         [&](auto&& optCallback) noexcept
                         {
                           inner.request_stop();
                           optCallback.reset();
                           return invokeCount;
                         })
                       | ex::write_env(ex::prop(ex::get_stop_token, outer.get_token())),
                     2);
    }
  }
#  endif
#endif

  // A stop token that runs a hook each time a callback is registered with
  // it, before the registration. It lets a test act between the two
  // registrations that a callback of stop-when's fused token makes.
  struct hooked_token
  {
    template <class Fn>
    struct callback_type
    {
      template <class Init>
      explicit callback_type(hooked_token token, Init&& init)
        : cb_((std::invoke(*token.hook_), token.token_), std::forward<Init>(init))
      {}

     private:
      ex::inplace_stop_callback<Fn> cb_;
    };

    [[nodiscard]]
    bool stop_requested() const noexcept
    {
      return token_.stop_requested();
    }

    [[nodiscard]]
    bool stop_possible() const noexcept
    {
      return token_.stop_possible();
    }

    bool operator==(hooked_token const &) const noexcept = default;

    ex::inplace_stop_token        token_;
    std::function<void()> const * hook_;
  };

  static_assert(ex::stoppable_token<hooked_token>);

#if !STDEXEC_USE_MODULES()
  // TODO: figure out why this fails in a modules build
  TEST_CASE("a stop request during the registration of a fused callback does not run it on "
            "another thread",
            "[adaptors][stop-when]")
  {
    // A callback of the fused token registers with stop-when's token and then
    // with the receiver's. A stop request on the first token that arrives in
    // between must not call the function from the requesting thread: the
    // function may complete the operation and destroy the callback, and the
    // constructor is still using it. The constructor calls the function
    // instead, as it does for a token that is already stopped.
    ex::inplace_stop_source first, second;

    std::function<void()> const hook = [&]
    {
      std::thread([&] { first.request_stop(); }).join();
    };

    int             calls             = 0;
    int             callsAfterRequest = -1;
    std::thread::id fnThread;

    std::function<void()> const check = [&]
    {
      hook();
      callsAfterRequest = calls;
    };

    ex::sync_wait(
      ex::__stop_when(ex::read_env(ex::get_stop_token)
                        | ex::then(
                          [&](auto token) noexcept
                          {
                            auto fn = [&]() noexcept
                            {
                              ++calls;
                              fnThread = std::this_thread::get_id();
                            };
                            using cb_t = decltype(token)::template callback_type<decltype(fn)>;
                            std::optional<cb_t> cb(std::in_place, std::move(token), fn);
                          }),
                      first.get_token())
      | ex::write_env(ex::prop(ex::get_stop_token, hooked_token{second.get_token(), &check})));

    REQUIRE(callsAfterRequest == 0);
    REQUIRE(calls == 1);
    REQUIRE(fnThread == std::this_thread::get_id());
  }
#endif
}  // namespace
