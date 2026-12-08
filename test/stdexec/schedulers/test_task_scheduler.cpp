/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
#include <catch2/catch_all.hpp>

#include <stdexec/execution.hpp>

#include <exec/sender_for.hpp>
#include <exec/single_thread_context.hpp>

#include <test_common/receivers.hpp>
#include <test_common/schedulers.hpp>

#if STDEXEC_USE_MODULES()
import std;
#else
#  include <cstddef>
#  include <cstdint>
#  include <memory_resource>
#  include <new>
#  include <stop_token>
#  include <utility>
#endif

namespace ex = STDEXEC;

namespace
{
  TEST_CASE("simple task_scheduler test", "[scheduler][task_scheduler]")
  {
    ex::task_scheduler sched{dummy_scheduler{}};
    STATIC_REQUIRE(ex::scheduler<decltype(sched)>);
    auto sndr = sched.schedule();
    STATIC_REQUIRE(ex::sender<decltype(sndr)>);
    auto op = ex::connect(std::move(sndr), expect_value_receiver{});
    ex::start(op);
    // The receiver checks that it's called
  }

  TEST_CASE("task_scheduler starts work on the correct execution context",
            "[scheduler][task_scheduler]")
  {
    exec::single_thread_context ctx;
    ex::task_scheduler          sched{ctx.get_scheduler()};
    auto                        sndr = ex::starts_on(sched,
                              ex::just() | ex::then([] { return ::std::this_thread::get_id(); }));
    auto [tid]                       = ex::sync_wait(std::move(sndr)).value();
    CHECK(tid == ctx.get_thread_id());
  }

  static bool g_called = false;

  template <class Sndr>
  struct opaque_sender
  {
    using sender_concept = ex::sender_tag;

    explicit opaque_sender(Sndr sndr)
      : sndr_{std::move(sndr)}
    {}

    template <class Rcvr>
    auto connect(Rcvr rcvr) &&
    {
      return std::move(sndr_).connect(std::move(rcvr));
    }

    template <std::same_as<opaque_sender>, class... Env>
    static consteval auto get_completion_signatures()
    {
      return Sndr::template get_completion_signatures<Sndr, Env...>();
    }

    [[nodiscard]]
    auto get_env() const noexcept -> ex::env_of_t<Sndr>
    {
      return ex::get_env(sndr_);
    }

   private:
    Sndr sndr_;
  };

  struct test_domain
  {
    template <exec::sender_for<ex::bulk_chunked_t> Sndr, class Env>
    [[nodiscard]]
    auto transform_sender(ex::set_value_t, Sndr sndr, Env const &) const
    {
      return ex::then(opaque_sender{std::move(sndr)}, []() noexcept { g_called = true; });
    }
  };

  TEST_CASE("bulk_unchunked dispatches correctly through task_scheduler",
            "[scheduler][task_scheduler]")
  {
    ex::task_scheduler sched{dummy_scheduler<test_domain>{}};
    auto               sndr = ex::on(sched,
                       ex::just(-1)
                         | ex::bulk_chunked(ex::par_unseq, 100, [](size_t, size_t, int&) {}));
    g_called                = false;
    auto [val]              = ex::sync_wait(std::move(sndr)).value();
    CHECK(val == -1);
    CHECK(g_called);
  }

  TEST_CASE("bulk dispatches correctly through task_scheduler", "[scheduler][task_scheduler]")
  {
    ex::task_scheduler sched{dummy_scheduler<test_domain>{}};
    auto sndr  = ex::on(sched, ex::just(-1) | ex::bulk(ex::par_unseq, 100, [](size_t, int&) {}));
    g_called   = false;
    auto [val] = ex::sync_wait(std::move(sndr)).value();
    CHECK(val == -1);
    CHECK(g_called);
  }

  TEST_CASE("task_scheduler cannot be constructed from a parallel_scheduler",
            "[scheduler][task_scheduler]")
  {
    STATIC_REQUIRE(!std::is_constructible_v<ex::task_scheduler, ex::parallel_scheduler>);
  }

  TEST_CASE("task_scheduler can deliver a stopped signal", "[scheduler][task_scheduler]")
  {
    ex::inplace_stop_source stop_source;
    stop_source.request_stop();

    exec::single_thread_context ctx;
    ex::task_scheduler          sched{ctx.get_scheduler()};

    auto env    = ex::prop{ex::get_stop_token, stop_source.get_token()};
    auto sndr   = ex::schedule(sched) | ex::write_env(env);
    auto result = ex::sync_wait(std::move(sndr));
    CHECK(!result.has_value());
  }

  struct tracking_memory_resource : std::pmr::memory_resource
  {
    std::size_t alloc_count{0};
    std::size_t dealloc_count{0};
    std::size_t fail_after{static_cast<std::size_t>(-1)};

    void* do_allocate(std::size_t bytes, std::size_t alignment) override
    {
#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
      if (alloc_count >= fail_after)
      {
        throw std::bad_alloc{};
      }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()
      ++alloc_count;
      return std::pmr::new_delete_resource()->allocate(bytes, alignment);
    }

    void do_deallocate(void* p, std::size_t bytes, std::size_t alignment) override
    {
      ++dealloc_count;
      std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
    }

    bool do_is_equal(std::pmr::memory_resource const & other) const noexcept override
    {
      return this == &other;
    }
  };

  template <int Errc, std::size_t StateSize, std::size_t StateAlign = alignof(void*)>
  struct test_scheduler
  {
    using scheduler_concept = ex::scheduler_tag;

    int*  alive{nullptr};
    bool* started{nullptr};

    struct sender
    {
      using sender_concept = ex::sender_tag;

      int*  alive{nullptr};
      bool* started{nullptr};

      struct attrs
      {
        int*  alive{nullptr};
        bool* started{nullptr};

        auto query(ex::get_completion_scheduler_t<ex::set_value_t>) const noexcept -> test_scheduler
        {
          return test_scheduler{alive, started};
        }
      };

      template <class Rcvr>
      struct alignas(StateAlign) state
      {
        using operation_state_concept = ex::operation_state_tag;

        explicit state(Rcvr rcvr, int* a, bool* s) noexcept
          : rcvr_(std::move(rcvr))
          , alive_(a)
          , started_(s)
        {
          CHECK(reinterpret_cast<std::uintptr_t>(this) % alignof(state) == 0);
          if (alive_ != nullptr)
          {
            ++(*alive_);
          }
        }

        state(state&&)                = delete;
        state(state const &)          = delete;
        auto operator=(state&&)       = delete;
        auto operator=(state const &) = delete;

        ~state()
        {
          if (alive_ != nullptr)
          {
            --(*alive_);
          }
        }

        void start() & noexcept
        {
          if (started_ != nullptr)
          {
            *started_ = true;
          }
          ex::set_value(std::move(rcvr_));
        }

        Rcvr      rcvr_;
        int*      alive_{nullptr};
        bool*     started_{nullptr};
        std::byte padding_[StateSize]{};
      };

      template <class...>
      static consteval auto get_completion_signatures() noexcept
      {
        return ex::completion_signatures<ex::set_value_t()>{};
      }

      auto get_env() const noexcept -> attrs
      {
        return attrs{alive, started};
      }

      template <class Rcvr>
      auto connect(Rcvr rcvr) const -> state<Rcvr>
      {
#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
        if constexpr (Errc != 0)
        {
          throw Errc;
        }
        else
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()
        {
          return state<Rcvr>{std::move(rcvr), alive, started};
        }
      }
    };

    static constexpr auto
    query(ex::get_forward_progress_guarantee_t) noexcept -> ex::forward_progress_guarantee
    {
      return ex::forward_progress_guarantee::weakly_parallel;
    }

    auto schedule() const noexcept -> sender
    {
      return sender{alive, started};
    }

    friend bool operator==(test_scheduler const &, test_scheduler const &) noexcept = default;
  };

  TEST_CASE("task_scheduler supports large and over-aligned schedule operation states",
            "[scheduler][task_scheduler]")
  {
    SECTION("large operation state")
    {
      int                      alive   = 0;
      bool                     started = false;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<0, 512>{&alive, &started},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        auto       op            = ex::connect(std::move(sndr), expect_value_receiver{});
        CHECK(alive == 1);
        CHECK(mr.alloc_count == base_allocs + 1);
        CHECK(mr.dealloc_count == base_deallocs);
        ex::start(op);
        CHECK(started);
        CHECK(alive == 0);
        CHECK(mr.dealloc_count == base_deallocs + 1);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);
    }

    SECTION("over-aligned small operation state falls back to allocator")
    {
      int                      alive   = 0;
      bool                     started = false;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<0, 1, 64>{&alive, &started},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        auto       op            = ex::connect(std::move(sndr), expect_value_receiver{});
        CHECK(alive == 1);
        CHECK(mr.alloc_count == base_allocs + 1);
        CHECK(mr.dealloc_count == base_deallocs);
        ex::start(op);
        CHECK(started);
        CHECK(alive == 0);
        CHECK(mr.dealloc_count == base_deallocs + 1);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);

      // Also exercise default std::allocator path with alignment > STDEXEC_TASK_SCHEDULE_OPSTATE_ALIGN
      alive   = 0;
      started = false;
      ex::task_scheduler default_sched{
        test_scheduler<0, 1, 64>{&alive, &started}
      };
      ex::sync_wait(ex::schedule(default_sched));
      CHECK(started);
      CHECK(alive == 0);
    }
  }

  TEST_CASE("task_scheduler destroys connected operation state when never started",
            "[scheduler][task_scheduler]")
  {
    SECTION("inline operation state")
    {
      int                      alive = 0;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<0, 1>{&alive, nullptr},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        {
          auto op = ex::connect(std::move(sndr), empty_recv::recv0{});
          CHECK(alive == 1);
          CHECK(mr.alloc_count == base_allocs);
          CHECK(mr.dealloc_count == base_deallocs);
        }
        CHECK(alive == 0);
        CHECK(mr.dealloc_count == base_deallocs);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);
    }

    SECTION("heap-allocated operation state")
    {
      int                      alive = 0;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<0, 512>{&alive, nullptr},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        {
          auto op = ex::connect(std::move(sndr), empty_recv::recv0{});
          CHECK(alive == 1);
          CHECK(mr.alloc_count == base_allocs + 1);
          CHECK(mr.dealloc_count == base_deallocs);
        }
        CHECK(alive == 0);
        CHECK(mr.dealloc_count == base_deallocs + 1);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);
    }
  }

  TEST_CASE("task_scheduler stops before scheduling with large operation state",
            "[scheduler][task_scheduler]")
  {
    SECTION("inplace_stop_source")
    {
      ex::inplace_stop_source stop_source;
      REQUIRE(stop_source.request_stop());

      int                      alive   = 0;
      bool                     started = false;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<0, 512>{&alive, &started},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        bool       stopped       = false;
        auto       env           = ex::prop{ex::get_stop_token, stop_source.get_token()};
        auto       op = ex::connect(std::move(sndr), expect_stopped_receiver_ex{env, stopped});
        CHECK(alive == 1);
        CHECK(mr.alloc_count == base_allocs + 1);
        CHECK(mr.dealloc_count == base_deallocs);
        ex::start(op);
        CHECK(stopped);
        CHECK(!started);
        CHECK(alive == 0);
        CHECK(mr.dealloc_count == base_deallocs + 1);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);
    }

#if defined(__cpp_lib_jthread) && __cpp_lib_jthread >= 201911L
    SECTION("std::stop_source")
    {
      std::stop_source stop_source;
      REQUIRE(stop_source.request_stop());

      int                      alive   = 0;
      bool                     started = false;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<0, 512>{&alive, &started},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        bool       stopped       = false;
        auto       env           = ex::prop{ex::get_stop_token, stop_source.get_token()};
        auto       op = ex::connect(std::move(sndr), expect_stopped_receiver_ex{env, stopped});
        CHECK(alive == 1);
        CHECK(mr.alloc_count == base_allocs + 1);
        CHECK(mr.dealloc_count == base_deallocs);
        ex::start(op);
        CHECK(stopped);
        CHECK(!started);
        CHECK(alive == 0);
        CHECK(mr.dealloc_count == base_deallocs + 1);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);
    }
#endif
  }

#if !STDEXEC_NO_STDCPP_EXCEPTIONS()
  TEST_CASE("task_scheduler propagates connect exceptions and allocation failures",
            "[scheduler][task_scheduler]")
  {
    SECTION("inline connect throws")
    {
      int                alive = 0;
      ex::task_scheduler sched{
        test_scheduler<67, 1>{&alive, nullptr}
      };
      int caught = 0;
      try
      {
        [[maybe_unused]]
        auto op = ex::connect(ex::schedule(sched), empty_recv::recv0{});
      }
      catch (int e)
      {
        caught = e;
      }
      CHECK(caught == 67);
      CHECK(alive == 0);
    }

    SECTION("heap-allocated connect throws")
    {
      int                      alive = 0;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<67, 512>{&alive, nullptr},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        int        caught        = 0;
        try
        {
          [[maybe_unused]]
          auto op = ex::connect(std::move(sndr), empty_recv::recv0{});
        }
        catch (int e)
        {
          caught = e;
        }
        CHECK(caught == 67);
        CHECK(alive == 0);
        CHECK(mr.alloc_count == base_allocs + 1);
        CHECK(mr.dealloc_count == base_deallocs + 1);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);
    }

    SECTION("dynamic allocation failure throws std::bad_alloc")
    {
      int                      alive = 0;
      tracking_memory_resource mr{};
      {
        ex::task_scheduler sched{
          test_scheduler<0, 512>{&alive, nullptr},
          std::pmr::polymorphic_allocator<std::byte>{&mr}
        };
        auto       sndr          = ex::schedule(sched);
        auto const base_allocs   = mr.alloc_count;
        auto const base_deallocs = mr.dealloc_count;
        mr.fail_after            = base_allocs;
        bool failed              = false;
        try
        {
          [[maybe_unused]]
          auto op = ex::connect(std::move(sndr), empty_recv::recv0{});
        }
        catch (std::bad_alloc const &)
        {
          failed = true;
        }
        CHECK(failed);
        CHECK(alive == 0);
        CHECK(mr.alloc_count == base_allocs);
        CHECK(mr.dealloc_count == base_deallocs);
      }
      CHECK(mr.dealloc_count == mr.alloc_count);
    }
  }
#endif  // !STDEXEC_NO_STDCPP_EXCEPTIONS()
}  // namespace
