/*
 * Copyright (c) 2023 Ben FrantzDale
 * Copyright (c) 2021-2023 Facebook, Inc. and its affiliates.
 * Copyright (c) 2021-2024 NVIDIA Corporation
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
#pragma once

#include "../stdexec/__detail/__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)
import std;
import stdexec;
#else
#  include "../stdexec/__detail/__execution_fwd.hpp"

#  include "../stdexec/__detail/__atomic.hpp"
#  include "../stdexec/__detail/__bulk.hpp"
#  include "../stdexec/__detail/__concepts.hpp"
#  include "../stdexec/__detail/__connect.hpp"
#  include "../stdexec/__detail/__diagnostics.hpp"
#  include "../stdexec/__detail/__env.hpp"
#  include "../stdexec/__detail/__intrusive_queue.hpp"
#  include "../stdexec/__detail/__manual_lifetime.hpp"
#  include "../stdexec/__detail/__meta.hpp"
#  include "../stdexec/__detail/__operation_states.hpp"
#  include "../stdexec/__detail/__partition_completion_signatures.hpp"
#  include "../stdexec/__detail/__receivers.hpp"
#  include "../stdexec/__detail/__schedulers.hpp"
#  include "../stdexec/__detail/__sender_facade.hpp"
#  include "../stdexec/__detail/__stop_token.hpp"
#  include "../stdexec/__detail/__transform_sender.hpp"
#  include "../stdexec/__detail/__tuple.hpp"
#  include "../stdexec/__detail/__type_traits.hpp"
#  include "../stdexec/__detail/__typeinfo.hpp"
#  include "../stdexec/__detail/__utility.hpp"
#  include "../stdexec/__detail/__variant.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <algorithm>
#    include <atomic>
#    include <cstddef>
#    include <cstdint>
#    include <exception>
#    include <memory>
#    include <mutex>
#    include <ranges>
#    include <span>
#    include <type_traits>
#    include <utility>
#    include <vector>
#  endif
#endif

#include "completion_behavior.hpp"
#include "detail/sequence_algorithm.hpp"
#include "sender_for.hpp"
#include "sequence_senders.hpp"

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct CANNOT_DISPATCH_BULK_ALGORITHM_TO_THE_POOL_SCHEDULER;
  struct BECAUSE_THERE_IS_NO_POOL_SCHEDULER_IN_THE_ENVIRONMENT;
  struct ADD_A_CONTINUES_ON_TRANSITION_TO_THE_POOL_SCHEDULER_BEFORE_THE_BULK_ALGORITHM;

  struct schedule_all_t;

  template <class Pool>
  struct thread_pool_base;

  namespace _pool
  {
    struct _task_base;

    template <class>
    struct _domain;

    template <class, class>
    struct _opstate;

    template <class, class>
    struct _bulk_state;

    template <class Pool>
    struct _sender;

    template <class Pool>
    struct _scheduler;

    namespace _schedule_all
    {
      template <class, class, class>
      struct _item_opstate;
    }  // namespace _schedule_all
  }  // namespace _pool

  //! Parameters of the queues of `static_thread_pool`'s workers. A worker keeps
  //! the tasks that it schedules in a queue of `numBlocks` blocks of `blockSize`
  //! tasks (`numBlocks` is rounded up to a power of two). Other workers can
  //! steal a task only once its block is full, and a worker keeps the tasks for
  //! which its queue has no room to itself.
  //!
  //! So when a task waits for tasks that it scheduled on the same pool (with
  //! `sync_wait`, say), only if `blockSize` is 1 and the queue had room for
  //! them can other workers be relied on to run them. Otherwise the task can
  //! wait forever.
  //!
  //! `numBlocks` must be at least 2, because with one block the owner is always
  //! working in its only block and nothing can be stolen. The BWoS paper
  //! (Wang et al., OSDI '23, section 6.1) recommends at least 8 blocks of at
  //! least 64 tasks each.
  struct bwos_params
  {
    std::size_t numBlocks{32};
    std::size_t blockSize{8};
  };

  struct thread_pool_access
  {
    //! Pools whose queues are intrusive (a task can be in at most one queue at a time)
    //! opt in to per-agent bulk tasks by providing `bulk_enqueue(std::span<Task>)`.
    //! Task `i` of the span runs with `tid == i`.
    template <class Pool>
    static constexpr bool has_bulk_enqueue_for_tasks =
      requires(Pool& pool, std::span<_pool::_task_base> tasks) { pool.bulk_enqueue(tasks); };

    //! Gets the pool from a pool-provided scheduler type. The scheduler must befriend
    //! `thread_pool_access` and have a `pool_` member convertible to a pointer to `Pool`.
    template <class Pool, class Scheduler>
    static auto get_pool(Scheduler const & sch) noexcept -> Pool&
    {
      return static_cast<Pool&>(*sch.pool_);
    }

    template <class Pool>
    static constexpr auto forward_progress_guarantee(Pool& pool) noexcept  //
      -> STDEXEC::forward_progress_guarantee
    {
      return pool.forward_progress_guarantee();
    }

    template <class Pool>
    static void enqueue(Pool& pool, _pool::_task_base* task) noexcept
    {
      static_assert(noexcept(pool.enqueue(task)));
      pool.enqueue(task);
    }

    template <class Pool>
    static void enqueue(Pool& pool, _pool::_task_base* task, std::uint32_t tid) noexcept
    {
      static_assert(noexcept(pool.enqueue(task, tid)));
      pool.enqueue(task, tid);
    }

    template <class Pool>
    static void bulk_enqueue(Pool& pool, _pool::_task_base* task, std::uint32_t n_threads) noexcept
    {
      static_assert(noexcept(pool.bulk_enqueue(task, n_threads)));
      pool.bulk_enqueue(task, n_threads);
    }

    template <class Pool, class Task>
    static void bulk_enqueue(Pool& pool, std::span<Task> tasks) noexcept
    {
      static_assert(noexcept(pool.bulk_enqueue(tasks)));
      pool.bulk_enqueue(tasks);
    }
  };

  //! This is a P2300-style thread pool wrapping base class, which its docs
  //! describe as "A class that represents an explicit, user-managed task
  //! scheduler arena."
  //!
  //! * template<F> void enqueue(F &&f)
  //! and
  //! * template<F> auto execute(F &&f) -> decltype(f())
  //!
  namespace _pool
  {
    using namespace STDEXEC;

    template <class Pool, class Receiver>
    struct _opstate;

    struct _task_base
    {
      void (*execute_)(_task_base*, std::uint32_t tid) noexcept = nullptr;
      _task_base* next_                                         = nullptr;
    };

    //! @brief Splits `n` into `size` chunks distributing `n % size` evenly
    //! between ranks.
    //!
    //! @returns `[begin, end)` range in `n` for a given `rank`.
    //!
    //! @par Example:
    //!
    //! @code{cpp}
    //! //         n_items  thread  n_threads
    //! _even_share(     11,      0,         3); // -> [0,  4) -> 4 items
    //! _even_share(     11,      1,         3); // -> [4,  8) -> 4 items
    //! _even_share(     11,      2,         3); // -> [8, 11) -> 3 items
    //! @endcode
    template <class Shape>
    constexpr auto _even_share(Shape n, std::size_t rank, std::size_t size) noexcept  //
      -> std::pair<Shape, Shape>
    {
      STDEXEC_ASSERT(n >= 0);
      using ushape_t            = std::make_unsigned_t<Shape>;
      auto const avg_per_thread = static_cast<ushape_t>(n) / size;
      auto const n_big_share    = avg_per_thread + 1;
      auto const big_shares     = static_cast<ushape_t>(n) % size;
      auto const is_big_share   = rank < big_shares;
      auto const begin          = is_big_share
                                  ? n_big_share * rank
                                  : n_big_share * big_shares + (rank - big_shares) * avg_per_thread;
      auto const end            = begin + (is_big_share ? n_big_share : avg_per_thread);

      return std::make_pair(static_cast<Shape>(begin), static_cast<Shape>(end));
    }

    template <class Pool>
    struct _sender
    {
      using sender_concept = STDEXEC::sender_tag;

      template <class Self, class Env>
      static consteval auto get_completion_signatures() noexcept
      {
        if constexpr (STDEXEC::unstoppable_token<STDEXEC::stop_token_of_t<Env>>)
        {
          return STDEXEC::completion_signatures<STDEXEC::set_value_t()>();
        }
        else
        {
          return STDEXEC::completion_signatures<STDEXEC::set_value_t(), STDEXEC::set_stopped_t()>();
        }
      }

      // The operation completes on the pool, however it completes.
      static constexpr bool __one_completion_scheduler = true;

      template <class CPO>
      auto query(STDEXEC::get_completion_scheduler_t<CPO>) const noexcept  //
        -> Pool::scheduler
      {
        return pool_.get_scheduler();
      }

      template <class CPO>
      auto query(STDEXEC::get_completion_domain_t<CPO>) const noexcept -> Pool::domain
      {
        return {};
      }

      auto get_env() const & noexcept -> _sender const &
      {
        return *this;
      }

      // the environment refers back to this object
      auto get_env() const && = delete;

      template <class Receiver>
      auto connect(Receiver rcvr) const -> _opstate<Pool, Receiver>
      {
        return _opstate<Pool, Receiver>{pool_, std::move(rcvr)};
      }

     private:
      friend struct _scheduler<Pool>;

      explicit _sender(Pool& pool) noexcept
        : pool_(pool)
      {}

      Pool& pool_;
    };

    template <class Pool>
    struct _scheduler
    {
      using scheduler_concept = scheduler_tag;

      auto operator==(_scheduler const &) const -> bool = default;

      [[nodiscard]]
      constexpr auto
      query(get_forward_progress_guarantee_t) const noexcept -> forward_progress_guarantee
      {
        return thread_pool_access::forward_progress_guarantee(*pool_);
      }

      template <__one_of<set_value_t, set_stopped_t> Tag>
      [[nodiscard]]
      constexpr auto query(get_completion_scheduler_t<Tag>) const noexcept -> _scheduler
      {
        return *this;
      }

      template <__one_of<set_value_t, set_stopped_t> Tag>
      [[nodiscard]]
      constexpr auto query(get_completion_domain_t<Tag>) const noexcept -> Pool::domain
      {
        return {};
      }

      template <__one_of<set_value_t, set_stopped_t> Tag>
      [[nodiscard]]
      constexpr auto query(__get_completion_behavior_t<Tag>) const noexcept
      {
        return exec::completion_behavior::asynchronous;
      }

      [[nodiscard]]
      auto schedule() const noexcept -> _sender<Pool>
      {
        return _sender{*pool_};
      }

     private:
      friend thread_pool_access;
      friend struct _domain<Pool>;           // needs access to pool_
      friend struct thread_pool_base<Pool>;  // needs access to ctor

      explicit _scheduler(Pool& pool) noexcept
        : pool_(std::addressof(pool))
      {}

      Pool* pool_;
    };

    template <class State>
    struct _bulk_task : _task_base
    {
      explicit _bulk_task(State* state) noexcept
        : _task_base{&_bulk_task::do_execute_}
        , state_(state)
      {}

     private:
      static void do_execute_(_task_base* task, std::uint32_t tid) noexcept
      {
        static_cast<_bulk_task*>(task)->state_->run(tid);
      }

      State* state_;
    };

    struct _bulk_t;

    template <class _Data, class _Child>
    struct bulk_sender : STDEXEC::__facade::__sender<_bulk_t, _Data, _Child>
    {};

    template <class _Data, class _Child>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
      bulk_sender(_bulk_t, _Data, _Child) -> bulk_sender<_Data, _Child>;

    // The tag of the senders of the pool's bulk algorithm, to which the pool's domain
    // transforms bulk_chunked and bulk_unchunked senders that complete on the pool (see
    // _domain::transform_sender)
    struct _bulk_t
    {};

    // The data of a sender of the pool's bulk algorithm. (The function is called with
    // chunks of the shape: a bulk_unchunked sender's function is adapted.)
    template <class Pool, class Shape, class Fun>
    struct _bulk_data
    {
      Pool* pool_;
      Shape shape_;
      Fun   fun_;
      bool  parallelize_;
    };

    // The key of the operation that calls the function on the pool's threads, when the
    // child completes with values whose decayed types are Ts...
    template <class... Ts>
    struct _bulk_op
    {};

    // The operation keyed by _bulk_op<Ts...>, as the facade sees it: it completes with the
    // values, or with an exception that the function threw. It is started on the pool (where
    // the child completes), and the last of its tasks to finish completes it, on the pool:
    // it completes where it starts. It is known only by its type.
    struct _bulk_results_attrs
    {
      template <class Tag, class... Env>
      [[nodiscard]]
      static constexpr auto query(__get_completion_behavior_t<Tag>, Env const &...) noexcept
      {
        return completion_behavior::asynchronous_affine;
      }
    };

    template <class Fun, class Shape, class... Ts>
    struct _bulk_results_sender
    {
      using sender_concept = sender_tag;
      using completion_signatures =
        __if_c<__nothrow_callable<Fun&, Shape, Shape, Ts&...>,
               STDEXEC::completion_signatures<set_value_t(Ts...)>,
               STDEXEC::completion_signatures<set_value_t(Ts...), set_error_t(std::exception_ptr)>>;

      [[nodiscard]]
      auto get_env() const noexcept -> _bulk_results_attrs
      {
        return {};
      }
    };

    struct _bulk_algo;

    // Starts the operation keyed by _bulk_op<Ts...>: enqueues the state's tasks
    template <class State>
    struct _bulk_enqueue_op
    {
      using operation_state_concept = operation_state_tag;

      void start() & noexcept
      {
        state_->enqueue();
      }

      State* state_;
    };

    template <class Sender, class Receiver>
    struct _bulk_state
    {
      using data_t  = __decay_t<__facade::__data_of_t<Sender>>;
      using pool_t  = std::remove_pointer_t<decltype(data_t::pool_)>;
      using shape_t = decltype(data_t::shape_);
      using fun_t   = decltype(data_t::fun_);
      // The child's values, decayed
      using values_t = __value_types_t<
        __facade::__completions_of_t<_bulk_algo, __facade::__child<0>, Sender, Receiver>,
        __qq<__decayed_tuple>,
        __munique<__qq<__variant>>>;
      using task_t = _bulk_task<_bulk_state>;

      // The receiver of the operation keyed by _bulk_op<Ts...>
      template <class... Ts>
      using rcvr_t =
        __facade::__receiver_t<_bulk_algo, _bulk_op<Ts...>, _bulk_state, Sender, Receiver>;

      //! If true, the pool wants one task node per agent (e.g., because its queues are
      //! intrusive); otherwise a single node is enqueued once per agent.
      static constexpr bool per_agent_tasks =
        thread_pool_access::has_bulk_enqueue_for_tasks<pool_t>;

      static constexpr bool nothrow_v = __nothrow_decay_copyable<__facade::__data_of_t<Sender>>
                                     && !per_agent_tasks;

      explicit _bulk_state(Sender&& sndr, Receiver rcvr) noexcept(nothrow_v)
        : __rcvr_(static_cast<Receiver&&>(rcvr))
        , data_(__facade::__get_data(static_cast<Sender&&>(sndr)))
        , thread_with_exception_{num_agents_required()}
        , tasks_(make_tasks())
      {}

      STDEXEC_IMMOVABLE(_bulk_state);

      [[nodiscard]]
      auto num_agents_required() const noexcept -> std::uint32_t
      {
        using common_t         = std::common_type_t<shape_t, std::uint32_t>;
        auto const parallelism = data_.parallelize_ ? data_.pool_->available_parallelism()
                                                    : std::uint32_t{1};

        // With work stealing, is std::min necessary, or can we feel free to
        // ask for more agents (tasks) than we can actually deal with at one
        // time?
        return shape_t{} < data_.shape_
               ? static_cast<std::uint32_t>(std::min<common_t>(data_.shape_, parallelism))
               : std::uint32_t{0};
      }

      void enqueue() noexcept
      {
        if constexpr (per_agent_tasks)
        {
          STDEXEC_ASSERT(tasks_.size() == num_agents_required());
          thread_pool_access::bulk_enqueue(*data_.pool_, std::span{tasks_});
        }
        else
        {
          thread_pool_access::bulk_enqueue(*data_.pool_, &tasks_, num_agents_required());
        }
      }

      void run(std::uint32_t const tid) noexcept
      {
        STDEXEC::__visit(
          [&](auto& values) noexcept
          {
            STDEXEC::__apply([&]<class... Ts>(Ts&... vals) noexcept { run_<Ts...>(tid, vals...); },
                             values);
          },
          values_);
      }

      Receiver __rcvr_;
      data_t   data_;
      values_t values_{__no_init};

      std::atomic<std::uint32_t> finished_threads_{0};
      std::atomic<std::uint32_t> thread_with_exception_{0};
      std::exception_ptr         exception_;

      // Either one task per agent, or a single task enqueued once per agent.
      // NB: the tasks point back at this object, which must not move after construction.
      using tasks_t = std::conditional_t<per_agent_tasks, std::vector<task_t>, task_t>;
      tasks_t tasks_;

     private:
      auto make_tasks() -> tasks_t
      {
        if constexpr (per_agent_tasks)
          return tasks_t(num_agents_required(), task_t{this});
        else
          return task_t{this};
      }

      // Each agent calls the function one or more times. In the case that the shape is much
      // larger than the number of agents, each agent calls the function many times. The
      // last agent to finish completes the operation keyed by _bulk_op<Ts...>.
      template <class... Ts>
      void run_(std::uint32_t const tid, Ts&... vals) noexcept
      {
        auto const total_threads = num_agents_required();
        auto const [begin, end]  = _pool::_even_share(data_.shape_, tid, total_threads);

        if constexpr (__nothrow_callable<fun_t&, shape_t, shape_t, Ts&...>)
        {
          data_.fun_(begin, end, vals...);
          if (finished_threads_.fetch_add(1) + 1 == total_threads)  // last thread?
            STDEXEC::set_value(rcvr_t<Ts...>{this}, static_cast<Ts&&>(vals)...);
        }
        else
        {
          STDEXEC_TRY
          {
            data_.fun_(begin, end, vals...);
          }
          STDEXEC_CATCH_ALL
          {
            std::uint32_t expected = total_threads;
            if (thread_with_exception_.compare_exchange_strong(expected,
                                                               tid,
                                                               std::memory_order_relaxed,
                                                               std::memory_order_relaxed))
            {
              exception_ = std::current_exception();
            }
          }

          if (finished_threads_.fetch_add(1) + 1 == total_threads)  // last thread?
          {
            if (exception_)
              STDEXEC::set_error(rcvr_t<Ts...>{this}, std::move(exception_));
            else
              STDEXEC::set_value(rcvr_t<Ts...>{this}, static_cast<Ts&&>(vals)...);
          }
        }
      }
    };

    // The pool's bulk algorithm: when the child completes with values, they are saved, and
    // the function is called with chunks of the shape and the values on the pool's threads
    // (the operation keyed by _bulk_op). When the last chunk is done, the values are sent.
    // If the shape is empty, the values are sent at once. The child's other completions are
    // passed on.
    struct _bulk_algo : __facade::__defaults
    {
      template <class... Ts, class Sender, class... Env>
      static constexpr auto
      __nested_sender(_bulk_op<Ts...>, Sender const &, Env const &...) noexcept
        -> __mtype<_bulk_results_sender<decltype(__decay_t<__facade::__data_of_t<Sender>>::fun_),
                                        decltype(__decay_t<__facade::__data_of_t<Sender>>::shape_),
                                        Ts...>>
      {
        return {};
      }

      using __facade::__defaults::__nested_sender;

      template <class Sender, class Receiver>
      static auto __get_state(Sender&& sndr, Receiver rcvr)
        noexcept(_bulk_state<Sender, Receiver>::nothrow_v) -> _bulk_state<Sender, Receiver>
      {
        return _bulk_state<Sender, Receiver>(static_cast<Sender&&>(sndr),
                                             static_cast<Receiver&&>(rcvr));
      }

      // The child completed with values: save them, and call the function on the pool's
      // threads, or, if the shape is empty, send them.
      template <class State, class... Args>
      static auto
      __complete(__facade::__child<0>, State& state, set_value_t, Args&&... args) noexcept
      {
        using shape_t = State::shape_t;
        using fun_t   = State::fun_t;

        if constexpr (!__decay_copyable<Args...>)
        {
          return __facade::__decay_copy_error<bulk_t, Args...>();
        }
        else if constexpr (!__callable<fun_t&, shape_t, shape_t, __decay_t<Args>&...>)
        {
          return __facade::__type_error(
            __mexception<_WHAT_(_FUNCTION_IS_NOT_CALLABLE_WITH_THE_GIVEN_ARGUMENTS_),
                         _WHERE_(_IN_ALGORITHM_, bulk_t),
                         _WITH_FUNCTION_(fun_t&),
                         _WITH_ARGUMENTS_(shape_t, shape_t, __decay_t<Args> & ...)>());
        }
        else
        {
          using values_t = __decayed_tuple<Args...>;
          auto run       = [&](values_t& values) noexcept
          {
            return __facade::__choose(
              shape_t{} < state.data_.shape_,
              [&]() noexcept
              {
                _bulk_enqueue_op<State> op{&state};
                return __facade::__start_nested<_bulk_op<__decay_t<Args>...>>(op);
              },
              [&]() noexcept
              {
                return STDEXEC::__apply(
                  [&](auto&... vals) noexcept
                  { return __facade::__send(state.__rcvr_, set_value_t(), std::move(vals)...); },
                  values);
              });
          };

          if constexpr (__nothrow_decay_copyable<Args...>)
          {
            return run(state.values_.template emplace<values_t>(static_cast<Args&&>(args)...));
          }
          else
          {
            using result_t =
              __facade::__union_t<decltype(run(STDEXEC::__declval<values_t&>())),
                                  __facade::__effects<set_error_t(std::exception_ptr)>>;
            STDEXEC_TRY
            {
              return result_t(
                run(state.values_.template emplace<values_t>(static_cast<Args&&>(args)...)));
            }
            STDEXEC_CATCH_ALL
            {
              return result_t(
                __facade::__send(state.__rcvr_, set_error_t(), std::current_exception()));
            }
          }
        }
      }

      using __facade::__defaults::__complete;
    };

    template <class Pool>
    struct _domain : default_domain
    {
     protected:
      //! Lets pool-specific derived domains reach the pool without befriending
      //! `thread_pool_access` (friendship is not inherited).
      template <class Scheduler>
      static auto _get_pool(Scheduler const & sch) noexcept -> Pool&
      {
        return thread_pool_access::get_pool<Pool>(sch);
      }

     public:
      template <class Sender, class Env>
        requires sender_for<Sender, bulk_chunked_t> || sender_for<Sender, bulk_unchunked_t>
      static constexpr auto transform_sender(set_value_t, Sender&& sndr, Env const & env)
      {
        auto& [tag, data, child] = sndr;
        auto& [pol, shape, fun]  = data;
        using tag_t              = decltype(tag);
        using child_t            = decltype(child);
        using fun_t              = decltype(fun);

        if constexpr (__completes_on<child_t, typename Pool::scheduler, Env>)
        {
          auto sch = STDEXEC::get_completion_scheduler<set_value_t>(STDEXEC::get_env(child), env);
          static_assert(std::is_same_v<decltype(sch), typename Pool::scheduler>);
          auto& pool = thread_pool_access::get_pool<Pool>(sch);

          using policy_type = __decay_t<decltype(pol.__get())>;
          constexpr bool parallelize =
            __one_of<policy_type, parallel_policy, parallel_unsequenced_policy>;

          using shape_t = __decay_t<decltype(shape)>;
          if constexpr (sender_for<Sender, bulk_chunked_t>)
          {
            using data_t = _bulk_data<Pool, shape_t, __decay_t<fun_t>>;
            return _pool::bulk_sender{
              _bulk_t(),
              data_t{&pool, shape, STDEXEC::__forward_like<Sender>(fun), parallelize},
              STDEXEC::__forward_like<Sender>(child)
            };
          }
          else
          {
            using chunked_fun_t = __bulk::__as_bulk_chunked_fn<fun_t>;
            using data_t        = _bulk_data<Pool, shape_t, chunked_fun_t>;
            return _pool::bulk_sender{
              _bulk_t(),
              data_t{&pool,
                     shape, chunked_fun_t{STDEXEC::__forward_like<Sender>(fun)},
                     parallelize},
              STDEXEC::__forward_like<Sender>(child)
            };
          }
        }
        else
        {
          return __not_a_sender<
            _WHAT_(CANNOT_DISPATCH_BULK_ALGORITHM_TO_THE_POOL_SCHEDULER),
            _WHY_(BECAUSE_THERE_IS_NO_POOL_SCHEDULER_IN_THE_ENVIRONMENT),
            _WHERE_(_IN_ALGORITHM_, tag_t),
            _TO_FIX_THIS_ERROR_(
              ADD_A_CONTINUES_ON_TRANSITION_TO_THE_POOL_SCHEDULER_BEFORE_THE_BULK_ALGORITHM),
            _WITH_SENDER_<Sender>,
            _WITH_ENVIRONMENT_(Env)>();
        }
      }
    };

    namespace _schedule_all
    {
      template <class Receiver>
      auto _get_allocator(Receiver const & rcvr)
      {
        if constexpr (__callable<get_allocator_t, env_of_t<Receiver>>)
        {
          return STDEXEC::get_allocator(STDEXEC::get_env(rcvr));
        }
        else
        {
          return std::allocator<char>{};
        }
      }

      template <class Receiver>
      using _allocator_of_t = decltype(_schedule_all::_get_allocator(__declval<Receiver>()));

      template <class Range, class Pool>
      struct _state_base
      {
        Range                                 range_;
        Pool&                                 pool_;
        std::mutex                            start_mutex_{};
        bool                                  has_started_{false};
        __intrusive_queue<&_task_base::next_> tasks_{};
        std::size_t                           tasks_size_{};
        // Keep start alive until all children have been started and enqueued.
        __std::atomic<std::size_t> countdown_{std::ranges::size(range_) + 1};
      };

      template <class Range, class Receiver, class Pool>
      struct _state : _state_base<Range, Pool>
      {
        explicit _state(Range range, Pool& pool, Receiver rcvr)
          : _state_base<Range, Pool>{std::move(range), pool}
          , rcvr_(static_cast<Receiver&&>(rcvr))
        {}

        Receiver rcvr_;
      };

      template <class Range, class ItemReceiver, class Pool>
      struct _item_opstate : _task_base
      {
        explicit _item_opstate(ItemReceiver&&                 item_receiver,
                               std::ranges::iterator_t<Range> it,
                               _state_base<Range, Pool>*      parent)
          : _task_base{&_item_opstate::do_execute_}
          , item_rcvr_(static_cast<ItemReceiver&&>(item_receiver))
          , it_(it)
          , parent_(parent)
        {}

        void start() & noexcept
        {
          std::unique_lock lock{parent_->start_mutex_};
          if (!parent_->has_started_)
          {
            parent_->tasks_.push_back(static_cast<_task_base*>(this));
            parent_->tasks_size_ += 1;
          }
          else
          {
            lock.unlock();
            thread_pool_access::enqueue(parent_->pool_, static_cast<_task_base*>(this));
          }
        }

       private:
        static void do_execute_(_task_base* base, std::uint32_t /* tid */) noexcept
        {
          auto op = static_cast<_item_opstate*>(base);
          STDEXEC::set_value(static_cast<ItemReceiver&&>(op->item_rcvr_), *op->it_);
        }

        ItemReceiver                   item_rcvr_;
        std::ranges::iterator_t<Range> it_;
        _state_base<Range, Pool>*      parent_;
      };

      template <class Range, class Pool>
      struct _item_sender
      {
        using sender_concept = sender_tag;
        using completion_signatures =
          STDEXEC::completion_signatures<set_value_t(std::ranges::range_reference_t<Range>)>;

        struct attrs
        {
          Pool* pool_;

          auto
          query(get_completion_scheduler_t<set_value_t>, __ignore = {}) noexcept -> Pool::scheduler
          {
            return pool_->get_scheduler();
          }
        };

        auto get_env() const noexcept -> attrs
        {
          return {&op_->pool_};
        }

        template <receiver ItemReceiver>
        auto connect(ItemReceiver rcvr) const noexcept
        {
          using item_opstate_t = _item_opstate<Range, ItemReceiver, Pool>;
          return item_opstate_t{static_cast<ItemReceiver&&>(rcvr), it_, op_};
        }

        _state_base<Range, Pool>*      op_;
        std::ranges::iterator_t<Range> it_;
      };

      template <class Range, class Receiver, class Pool>
      struct _next_receiver
      {
        using receiver_concept = receiver_tag;

        void set_value() noexcept
        {
          std::size_t countdown = op_->countdown_.fetch_sub(1, __std::memory_order_acq_rel);
          if (countdown == 1)
          {
            STDEXEC::set_value(static_cast<Receiver&&>(op_->rcvr_));
          }
        }

        void set_stopped() noexcept
        {
          std::size_t countdown = op_->countdown_.fetch_sub(1, __std::memory_order_acq_rel);
          if (countdown == 1)
          {
            STDEXEC::set_value(static_cast<Receiver&&>(op_->rcvr_));
          }
        }

        auto get_env() const noexcept -> env_of_t<Receiver>
        {
          return STDEXEC::get_env(op_->rcvr_);
        }

        _state<Range, Receiver, Pool>* op_;
      };

      template <class Range, class Receiver, class Pool>
      class _opstate : _state<Range, Receiver, Pool>
      {
       public:
        explicit _opstate(Range range, Pool& pool, Receiver rcvr)
          : _state<Range, Receiver, Pool>{std::move(range), pool, static_cast<Receiver&&>(rcvr)}
          , items_(std::ranges::size(this->range_),
                   item_allocator_t(_schedule_all::_get_allocator(this->rcvr_)))
        {}

        ~_opstate()
        {
          for (std::size_t i = 0; i < items_constructed_; ++i)
          {
            items_[i].__destroy();
          }
        }

        void start() & noexcept
        {
          std::size_t size = items_.size();
          if (size == 0)
          {
            STDEXEC::set_value(std::move(this->rcvr_));
            return;
          }

          std::size_t nthreads = this->pool_.available_parallelism();
          STDEXEC_ASSERT(nthreads > 0);
          bwos_params params     = this->pool_.params();
          std::size_t local_size = params.blockSize * params.numBlocks;
          std::size_t chunk_size = __umax(
            {std::size_t{1}, __umin({size / nthreads, local_size * nthreads})});
          auto&       remote_queue = *this->pool_.get_remote_queue();
          auto        it           = std::ranges::begin(this->range_);
          std::size_t i0           = 0;

          STDEXEC_TRY
          {
            for (std::size_t i = 0; i < size; ++i)
            {
              items_[i].__construct_from(STDEXEC::connect,
                                         set_next(this->rcvr_, item_sender_t{this, it + i}),
                                         next_receiver_t{this});
              ++items_constructed_;
            }
          }
          STDEXEC_CATCH_ALL
          {
            STDEXEC::set_error(std::move(this->rcvr_), std::current_exception());
            return;
          }

          while (i0 + chunk_size < size)
          {
            for (std::size_t i = i0; i < i0 + chunk_size; ++i)
            {
              STDEXEC::start(items_[i].__get());
            }

            std::unique_lock lock{this->start_mutex_};
            this->pool_.bulk_enqueue(remote_queue, std::move(this->tasks_), this->tasks_size_);
            this->tasks_size_ = 0;
            lock.unlock();
            i0 += chunk_size;
          }

          for (std::size_t i = i0; i < size; ++i)
          {
            STDEXEC::start(items_[i].__get());
          }

          {
            std::unique_lock lock{this->start_mutex_};
            this->has_started_ = true;
            this->pool_.bulk_enqueue(remote_queue, std::move(this->tasks_), this->tasks_size_);
          }
          if (this->countdown_.fetch_sub(1, __std::memory_order_acq_rel) == 1)
          {
            STDEXEC::set_value(std::move(this->rcvr_));
          }
        }

       private:
        using allocator_t     = _allocator_of_t<Receiver const &>;
        using item_sender_t   = _item_sender<Range, Pool>;
        using next_sender_t   = next_sender_of_t<Receiver, item_sender_t>;
        using next_receiver_t = _next_receiver<Range, Receiver, Pool>;
        using item_opstate_t  = connect_result_t<next_sender_t, next_receiver_t>;

        using item_allocator_t = std::allocator_traits<allocator_t>::template rebind_alloc<
          __manual_lifetime<item_opstate_t>>;

        std::vector<__manual_lifetime<item_opstate_t>, item_allocator_t> items_;
        std::size_t                                                      items_constructed_{};
      };

      // The data of a sender of schedule_all: the range, and the pool on whose threads its
      // elements are sent
      template <class Range, class Pool>
      struct _data
      {
        Range range_;
        Pool* pool_;
      };
    }  // namespace _schedule_all
  }  // namespace _pool

  template <class Pool>  // CRTP
  struct thread_pool_base
  {
    using domain    = _pool::_domain<Pool>;
    using scheduler = _pool::_scheduler<Pool>;

    [[nodiscard]]
    auto get_scheduler() noexcept -> scheduler
    {
      return scheduler{static_cast<Pool&>(*this)};
    }

    [[nodiscard]]
    auto available_parallelism() const -> std::uint32_t
    {
      return static_cast<Pool const &>(*this).available_parallelism();
    }

   protected:
    // Protected (rather than private + `friend Pool`) so that `Pool` may derive from
    // `thread_pool_base` indirectly, through an implementation class.
    thread_pool_base() = default;

   private:
    friend Pool;
    friend thread_pool_access;

    void enqueue(_pool::_task_base* task) noexcept
    {
      thread_pool_access::enqueue(static_cast<Pool&>(*this), task);
    }

    void enqueue(_pool::_task_base* task, std::uint32_t tid) noexcept
    {
      thread_pool_access::enqueue(static_cast<Pool&>(*this), task, tid);
    }

    void bulk_enqueue(_pool::_task_base* task, std::uint32_t n_threads) noexcept
    {
      for (std::uint32_t tid = 0; tid < n_threads; ++tid)
      {
        enqueue(task, tid);
      }
    }
  };

  namespace _pool
  {
    template <class Pool, class Receiver>
    struct _opstate : _task_base
    {
      explicit _opstate(Pool& pool, Receiver rcvr) noexcept
        : _task_base{&do_execute_}
        , pool_(pool)
        , rcvr_(std::move(rcvr))
      {}

      void start() & noexcept
      {
        thread_pool_access::enqueue(pool_, this);
      }

     private:
      static void do_execute_(_task_base* task, std::uint32_t) noexcept
      {
        auto& self   = *static_cast<_opstate*>(task);
        auto  stoken = STDEXEC::get_stop_token(STDEXEC::get_env(self.rcvr_));

        if constexpr (unstoppable_token<decltype(stoken)>)
        {  // NOLINT(bugprone-branch-clone)
          STDEXEC::set_value(std::move(self.rcvr_));
        }
        else if (stoken.stop_requested())
        {
          STDEXEC::set_stopped(std::move(self.rcvr_));
        }
        else
        {
          STDEXEC::set_value(std::move(self.rcvr_));
        }
      }

      Pool&    pool_;
      Receiver rcvr_;
    };
  }  // namespace _pool

  template <class _Data>
  struct schedule_all_sender : STDEXEC::__facade::__sender<schedule_all_t, _Data>
  {};

  template <class _Data>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    schedule_all_sender(schedule_all_t, _Data) -> schedule_all_sender<_Data>;

  //! `schedule_all(pool, range)` is a sequence sender whose items send the elements of
  //! `range`, each from one of `pool`'s threads. It is a facade sender (see
  //! `__sequence_algorithm`) whose operation is its own.
  struct schedule_all_t
  {
    template <class Pool, class Range>
    auto operator()(Pool& pool, Range&& range) const
    {
      using data_t = _pool::_schedule_all::_data<STDEXEC::__decay_t<Range>, Pool>;
      return schedule_all_sender{
        schedule_all_t(),
        data_t{static_cast<Range&&>(range), &pool}
      };
    }

    template <class Sequence>
    using _data_t = STDEXEC::__decay_t<STDEXEC::__facade::__data_of_t<Sequence>>;

    template <class Sequence>
    using _range_t = decltype(_data_t<Sequence>::range_);

    template <class Sequence>
    using _pool_t = std::remove_pointer_t<decltype(_data_t<Sequence>::pool_)>;

    template <class Sequence>
    using _item_types_t =
      exec::item_types<_pool::_schedule_all::_item_sender<_range_t<Sequence>, _pool_t<Sequence>>>;

    template <class Sequence, class Receiver>
    using _opstate_t =
      _pool::_schedule_all::_opstate<_range_t<Sequence>, Receiver, _pool_t<Sequence>>;

    // The operation iterates a copy of the range, or the range itself if the sender is an
    // rvalue.
    template <class Sequence, exec::sequence_receiver_of<_item_types_t<Sequence>> Receiver>
      requires STDEXEC::__decay_copyable<
        STDEXEC::__copy_cvref_t<STDEXEC::__facade::__data_of_t<Sequence>, _range_t<Sequence>>>
    static auto subscribe(Sequence&& seq, Receiver rcvr) noexcept -> _opstate_t<Sequence, Receiver>
    {
      auto&& data = STDEXEC::__facade::__get_data(static_cast<Sequence&&>(seq));
      return _opstate_t<Sequence, Receiver>{static_cast<decltype(data)&&>(data).range_,
                                            *data.pool_,
                                            static_cast<Receiver&&>(rcvr)};
    }

    template <class, class...>
    static consteval auto get_completion_signatures() noexcept
    {
      return STDEXEC::completion_signatures<STDEXEC::set_value_t(),
                                            STDEXEC::set_error_t(std::exception_ptr),
                                            STDEXEC::set_stopped_t()>();
    }

    template <class Sequence, class...>
    static consteval auto get_item_types() noexcept
    {
      return _item_types_t<Sequence>();
    }
  };

  inline constexpr schedule_all_t schedule_all{};
}  // namespace experimental::execution

template <>
struct STDEXEC::__facade::__algorithm<experimental::execution::_pool::_bulk_t>
  : experimental::execution::_pool::_bulk_algo
{};

template <>
struct STDEXEC::__facade::__algorithm<experimental::execution::schedule_all_t>
  : experimental::execution::__sequence_algorithm<experimental::execution::schedule_all_t>
{};

namespace exec = experimental::execution;

#include "../stdexec/__detail/__epilogue.hpp"
