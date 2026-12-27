/*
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

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__execution_fwd.hpp"

// include these after __execution_fwd.hpp
#  include "__completion_signatures_of.hpp"  // IWYU pragma: keep for the sender concept
#  include "__concepts.hpp"
#  include "__config.hpp"
#  include "__domain.hpp"
#  include "__env.hpp"
#  include "__query.hpp"
#  include "__sender_concepts.hpp"
#  include "__type_traits.hpp"
#  include "__utility.hpp"

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  // scheduler concept opt-in tag
  struct scheduler_tag
  {};

  //////////////////////////////////////////////////////////////////////////////
  // [exec.schedule]
  template <class _Scheduler>
  concept __has_schedule_member = requires(_Scheduler &&__sched) {
    static_cast<_Scheduler &&>(__sched).schedule();
  };

  template <class _Scheduler>
  concept __has_scheduler_concept = requires {
    typename _Scheduler::scheduler_concept;
    requires __std::derived_from<typename _Scheduler::scheduler_concept, scheduler_tag>;
  };

  //! @brief A sender factory that obtains a sender from a scheduler.
  //!
  //! @c schedule is the bridge between a *scheduler* (a lightweight handle
  //! to an execution context) and the *sender* world: it produces a sender
  //! that, when connected and started, eventually completes with @c set_value
  //! to the connected receiver *from the context of the scheduler*. It is
  //! the canonical way to begin a sender pipeline that needs to run on a
  //! specific execution context (a thread pool, a GPU stream, an event loop,
  //! …).
  //!
  //! @code{.cpp}
  //! auto sched = stdexec::get_parallel_scheduler();
  //! auto sndr  = stdexec::schedule(sched);
  //! @endcode
  //!
  //! The sender returned by @c schedule(sched) is informally called a
  //! "schedule-sender" or "schedule sender". The expression
  //! `schedule(sch)` is *expression-equivalent* to
  //! `sch.schedule()`, which is the customization point that
  //! scheduler authors implement.
  //!
  //! @c schedule also drives the @c stdexec::scheduler concept: a type @c S
  //! satisfies @c scheduler if (and roughly only if) @c schedule(s) is a
  //! valid expression returning a sender, and @c S is equality-comparable
  //! and nothrow-move-constructible.
  //!
  //! See [exec.schedule] in the C++26 working draft for the normative
  //! specification.
  //!
  //! **Completion signatures.**
  //!
  //! The exact signatures are determined by the scheduler's implementation,
  //! but every conforming schedule-sender includes:
  //!
  //! @code{.cpp}
  //! set_value_t()          // delivered on the scheduler's context
  //! set_stopped_t()        // typical: stop-token observed during scheduling
  //! set_error_t(...)       // implementation-defined; some schedulers can fail
  //! @endcode
  //!
  //! @c set_value carries no datums. The point of @c schedule is the
  //! *context transition*, not the value — downstream adaptors (@c then,
  //! @c let_value, etc.) chained onto the schedule-sender therefore run on
  //! the scheduler's context.
  //!
  //! **Cancellation.**
  //!
  //! A schedule-sender that has not yet started executing on the scheduler's
  //! context typically observes the receiver's stop token and may complete
  //! with @c set_stopped instead. Once it has begun running on the
  //! scheduler's context, the value completion is delivered.
  //!
  //! **Example.**
  //!
  //! @code{.cpp}
  //! #include <stdexec/execution.hpp>
  //!
  //! int main() {
  //!   using namespace stdexec;
  //!   auto sched = get_parallel_scheduler();
  //!
  //!   auto sndr =
  //!     schedule(sched)                           // hop onto sched ...
  //!     | then([] { return 42; });                // ... and compute on it
  //!
  //!   auto [v] = sync_wait(std::move(sndr)).value();
  //!   (void)v;
  //! }
  //! @endcode
  //!
  //! @see stdexec::starts_on     — start a sender on a given scheduler
  //! @see stdexec::continues_on  — transfer execution to a scheduler
  //!                               mid-pipeline
  //! @see stdexec::on            — execute a sender on a scheduler then return
  //!                               to the original context
  struct schedule_t
  {
   private:
    template <class _Scheduler>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    static constexpr auto __schedule(_Scheduler &&__sched)
      noexcept(noexcept(static_cast<_Scheduler &&>(__sched).schedule()))
        -> decltype(static_cast<_Scheduler &&>(__sched).schedule())
    {
      static_assert(sender<decltype(static_cast<_Scheduler &&>(__sched).schedule())>,
                    "schedule() member functions must return a sender");
      return static_cast<_Scheduler &&>(__sched).schedule();
    }

   public:
    // There is no ';' after STDEXEC_AUTO_RETURN(...), because -Wpedantic flags it
    // as extra. Without the ';', clang-format runs the two overloads together.
    // clang-format off
    //! @brief Obtain a schedule-sender by calling @c __sched.schedule().
    //!
    //! @tparam _Scheduler A type whose lvalue has a member function
    //!                    @c .schedule() returning a sender.
    //!
    //! @param __sched     The scheduler to obtain a sender from.
    //!
    //! @returns The sender produced by `__sched.schedule()` — a
    //!          sender that, when connected and started, value-completes
    //!          (with no datums) on @c __sched's execution context.
    //!
    //! @pre `decltype(__sched.schedule())` must satisfy the
    //!      @c stdexec::sender concept (statically checked).
    template <class _Scheduler>
      requires __has_schedule_member<_Scheduler> && __has_scheduler_concept<__decay_t<_Scheduler>>
    STDEXEC_ATTRIBUTE(host, device, always_inline)
    constexpr auto operator()(_Scheduler &&__sched) const
      STDEXEC_AUTO_RETURN(__schedule(static_cast<_Scheduler &&>(__sched)))

    template <class _Scheduler>
      requires __has_schedule_member<_Scheduler>
    [[deprecated("The scheduler must define the schedule_concept tag.")]]
    STDEXEC_ATTRIBUTE(host, device, always_inline) constexpr auto operator()(_Scheduler &&__sched) const
      STDEXEC_AUTO_RETURN(__schedule(static_cast<_Scheduler &&>(__sched)))
    // clang-format on
  };

  //! @brief The customization point object for the @c schedule sender factory.
  //!
  //! @c schedule is an instance of @c schedule_t. See @ref schedule_t for
  //! the full description, completion signatures, scheduler-concept
  //! relationship, and a usage example.
  //!
  //! @hideinitializer
  STDEXEC_GLOBAL_CONSTANT schedule_t schedule{};

  //////////////////////////////////////////////////////////////////////////////
  // [exec.sched]

  //! @brief SFINAE-safe check that @c schedule(s) is valid and returns a
  //!        @em stdexec sender.
  //!
  //! Unlike @c __callable<schedule_t, _Scheduler>, this does not hard-error
  //! for types whose @c schedule() returns something that is not a stdexec
  //! sender (e.g., a scheduler belonging to a different execution framework);
  //! it simply evaluates to @c false. See NVIDIA/stdexec#1406.
  template <class _Scheduler>
  concept __returns_stdexec_sender = requires(_Scheduler &&__sched) {
    { schedule(static_cast<_Scheduler &&>(__sched)) } -> sender;
  };

  //! @brief A lightweight handle to an *execution context* — the
  //!        abstraction over things that can run sender pipelines.
  //!
  //! A *scheduler* is a small, value-like handle to a (potentially heavy
  //! and immovable) *execution resource*: a thread pool, a GPU stream, an
  //! event loop, an inline run-loop, etc. The only operation a scheduler
  //! must support is @c stdexec::schedule, which obtains a sender that, when
  //! connected and started, eventually value-completes on that resource.
  //!
  //! Concretely, a type @c S satisfies @c scheduler if:
  //!
  //! 1. @c schedule(s) is well-formed and returns a @c sender — a @em
  //!    stdexec sender, not merely any type a foreign framework might
  //!    call a sender. This is the *defining* operation; everything else
  //!    is value-semantics plumbing.
  //! 2. @c S's decayed type is equality-comparable (two schedulers compare
  //!    equal iff they refer to the same execution resource — used for
  //!    optimization decisions such as elision of redundant
  //!    @c continues_on hops).
  //! 3. @c S's decayed type is copy-constructible and
  //!    @em nothrow move-constructible — schedulers are cheap to pass
  //!    around.
  //!
  //! See [exec.sched] in the C++26 working draft.
  //!
  //! @see stdexec::schedule       — the basis operation for this concept
  //! @see stdexec::starts_on      — adaptor that runs a sender on a scheduler
  //! @see stdexec::continues_on   — adaptor that transfers to a scheduler
  //!                                mid-pipeline
  //! @see stdexec::schedule_result_t — the sender type returned by
  //!                                   @c schedule(s)
  STDEXEC_MODULE_EXPORT
  template <class _Scheduler>
  concept scheduler = __callable<schedule_t, _Scheduler>  //
                   && __returns_stdexec_sender<_Scheduler>
                   && __std::equality_comparable<__decay_t<_Scheduler>>
                   && __std::copy_constructible<__decay_t<_Scheduler>>
                   && __nothrow_move_constructible<__decay_t<_Scheduler>>;

  STDEXEC_MODULE_EXPORT
  template <scheduler _Scheduler>
  using schedule_result_t = __call_result_t<schedule_t, _Scheduler>;

  template <class _SchedulerProvider>
  concept __start_scheduler_provider = requires(_SchedulerProvider const &__sp) {
    { get_start_scheduler(__sp) } -> scheduler;
  };

  //! @brief The type of the @c get_start_scheduler query object.
  //!
  //! @c get_start_scheduler(env) asks the queryable object @c env for the
  //! scheduler on whose execution resource the operation connected to it is
  //! started. Adaptors such as @ref stdexec::starts_on and @ref stdexec::on
  //! put it in the environment they give to the sender they run, and
  //! algorithms that need to know where they were started — to return to
  //! that resource, to schedule cleanup work, or to pick an execution domain
  //! — read it back.
  //!
  //! - <tt>get_start_scheduler(env)</tt> returns
  //!   <tt>env.query(get_start_scheduler)</tt>. The call must be @c noexcept
  //!   and the result must model @c scheduler. There is no default: the call
  //!   is ill-formed if @c env does not answer the query.
  //! - <tt>get_start_scheduler()</tt>, with no argument, returns a sender that
  //!   completes with the start scheduler of the receiver's environment. It
  //!   is equivalent to <tt>read_env(get_start_scheduler)</tt>.
  //!
  //! The query is forwarding: environments that wrap another environment
  //! forward it to the wrapped one.
  //!
  //! @see stdexec::get_scheduler
  //! @see stdexec::starts_on
  //! @see stdexec::on
  //! @see stdexec::read_env
  struct get_start_scheduler_t : __query<get_start_scheduler_t>
  {
    using __query<get_start_scheduler_t>::operator();

    // defined in __read_env.hpp
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto operator()() const noexcept;

    template <class _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      static_assert(__nothrow_callable<get_start_scheduler_t, _Env const &>);
      static_assert(scheduler<__call_result_t<get_start_scheduler_t, _Env const &>>);
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    static consteval auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  //! @brief The type of the @c get_scheduler query object [exec.get.scheduler].
  //!
  //! @c get_scheduler(env) asks the queryable object @c env for a scheduler
  //! that operations connected to it may use to run work.
  //!
  //! - <tt>get_scheduler(env)</tt> returns <tt>env.query(get_scheduler)</tt>.
  //!   The call must be @c noexcept and the result must model @c scheduler.
  //! - **Not to spec:** if @c env has no @c get_scheduler query but does
  //!   answer @ref stdexec::get_start_scheduler, the start scheduler is
  //!   returned instead.
  //! - <tt>get_scheduler()</tt>, with no argument, returns a sender that
  //!   completes with the scheduler of the receiver's environment. It is
  //!   equivalent to <tt>read_env(get_scheduler)</tt>.
  //!
  //! The query is forwarding: environments that wrap another environment
  //! forward it to the wrapped one.
  //!
  //! @code{.cpp}
  //! // Run a continuation on whatever scheduler the caller provides:
  //! auto sndr = stdexec::get_scheduler()
  //!           | stdexec::let_value([](auto sch)
  //!                                { return stdexec::schedule(sch); });
  //! @endcode
  //!
  //! @see stdexec::get_start_scheduler
  //! @see stdexec::read_env
  struct get_scheduler_t : __query<get_scheduler_t>
  {
    using __query<get_scheduler_t>::operator();

    // NOT TO SPEC: If _Env does not have a get_scheduler query but does have a
    // get_start_scheduler query, then we return the start scheduler.
    template <class _Env>
      requires(!__callable<__query<get_scheduler_t>, _Env const &>)
           && __callable<get_start_scheduler_t, _Env const &>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    constexpr auto operator()(_Env const &__env) const
      noexcept(__nothrow_callable<get_start_scheduler_t, _Env const &>)
        -> __call_result_t<get_start_scheduler_t, _Env const &>
    {
      return get_start_scheduler(__env);
    }

    // defined in __read_env.hpp
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto operator()() const noexcept;

    template <class _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      static_assert(__nothrow_callable<get_scheduler_t, _Env const &>);
      static_assert(scheduler<__call_result_t<get_scheduler_t, _Env const &>>);
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    static consteval auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  //! The type for `get_delegation_scheduler` [exec.get.delegation.scheduler]
  //! A query object that asks for a scheduler that can be used to delegate
  //! work to for the purpose of forward progress delegation ([intro.progress]).
  struct get_delegation_scheduler_t : __query<get_delegation_scheduler_t>
  {
    using __query<get_delegation_scheduler_t>::operator();

    // defined in __read_env.hpp
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto operator()() const noexcept;

    template <class _Env>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      static_assert(__nothrow_callable<get_delegation_scheduler_t, _Env const &>);
      static_assert(scheduler<__call_result_t<get_delegation_scheduler_t, _Env const &>>);
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    static consteval auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  //! @brief A query type for asking a sender's attributes for the scheduler on
  //! which that sender will complete.
  //!
  //! @tparam _Tag one of set_value_t, set_error_t, or set_stopped_t
  template <__completion_tag _Tag>
  struct get_completion_scheduler_t
  {
    template <class Sig>
    inline static constexpr get_completion_scheduler_t<_Tag> (*signature)(Sig) = nullptr;

    // This function object reads the completion scheduler from an attribute
    // object or a scheduler, accounting for the fact that the query member
    // function may or may not accept an environment.
    struct __read_query_t
    {
      using __self_t = get_completion_scheduler_t;

      template <class _Attrs, class... _Env>
        requires(__queryable_with<_Attrs, __self_t, _Env const &> || ...)
             || __queryable_with<_Attrs, __self_t>
      constexpr auto operator()(_Attrs const &__attrs, _Env const &...__env) const noexcept
      {
        if constexpr ((__queryable_with<_Attrs, __self_t, _Env const &> || ...))
        {
          static_assert(noexcept(__attrs.query(__self_t{}, __env...)));
          static_assert(scheduler<__query_result_t<_Attrs, __self_t, _Env const &...>>);
          return __attrs.query(__self_t{}, __env...);
        }
        else
        {
          static_assert(noexcept(__attrs.query(__self_t{})));
          static_assert(scheduler<__query_result_t<_Attrs, __self_t>>);
          return __attrs.query(__self_t{});
        }
      }
    };

   private:
    // A scheduler might have a completion scheduler different from itself; for
    // example, an inline_scheduler completes wherever the scheduler's sender is
    // started. So we recursively ask the scheduler for its completion scheduler
    // until we find one whose completion scheduler is equal to itself (or it
    // doesn't have one).
    struct __recurse_query_t
    {
      template <class _Self = __recurse_query_t, class _Sch, class... _Env>
      constexpr auto operator()([[maybe_unused]] _Sch __sch, _Env const &...__env) const noexcept
      {
        static_assert(scheduler<_Sch>);
        // When determining where the scheduler's operations will complete, we
        // query for the completion scheduler of the value channel:
        using __read_query_t = typename get_completion_scheduler_t<set_value_t>::__read_query_t;

        if constexpr (__callable<__read_query_t, _Sch, _Env const &...>)
        {
          using __sch2_t = __decay_t<__call_result_t<__read_query_t, _Sch, _Env const &...>>;
          if constexpr (__same_as<_Sch, __sch2_t>)
          {
            _Sch __prev = __sch;
            do
            {
              __prev = std::exchange(__sch, __read_query_t{}(__sch, __env...));
            }
            while (__prev != __sch);
            return __sch;
          }
          else
          {
            // New scheduler has different type. Recurse!
            return _Self{}(__read_query_t{}(__sch, __env...), __env...);
          }
        }
        else if constexpr (__completes_where_it_starts<set_value_t,
                                                       env_of_t<schedule_result_t<_Sch>>,
                                                       _Env const &...>
                           && (__callable<get_start_scheduler_t, _Env const &> || ...))
        {
          // The scheduler's operations complete wherever they are started (e.g.,
          // inline_scheduler), so ask the environment for the start scheduler.
          return _Self{}(get_start_scheduler(__env...), __hide_scheduler{__env}...);
        }
        else
        {
          if constexpr (__callable<__read_query_t,
                                   env_of_t<schedule_result_t<_Sch>>,
                                   _Env const &...>)
          {
            STDEXEC_ASSERT(__sch == __read_query_t{}(get_env(__sch.schedule()), __env...));
          }
          return __sch;
        }
      }
    };

    template <class _Attrs, class... _Env, class _Sch>
    static constexpr auto __check_domain(_Sch __sch) noexcept -> _Sch
    {
      static_assert(scheduler<_Sch>);
      if constexpr (__callable<get_completion_domain_t<_Tag>, _Attrs const &, _Env const &...>)
      {
        using __domain_t =
          __call_result_t<get_completion_domain_t<_Tag>, _Attrs const &, _Env const &...>;
        static_assert(
          __detail::__same_domain_as<__domain_t,
                                     __detail::__scheduler_domain_t<_Sch, _Env const &...>>,
          "the sender claims to complete on a domain that is not the domain of its completion "
          "scheduler");
      }
      return __sch;
    }

    template <class _Attrs, class... _Env>
    static consteval auto __get_declfn() noexcept
    {
      // If __attrs has a completion scheduler, then return it (after checking
      // the scheduler for _its_ completion scheduler):
      if constexpr (__callable<__read_query_t, _Attrs const &, _Env const &...>)
      {
        using __result_t =
          __call_result_t<__recurse_query_t,
                          __call_result_t<__read_query_t, _Attrs const &, _Env const &...>,
                          _Env const &...>;
        return __declfn<__result_t>();
      }
      // NOT TO SPEC: Otherwise, if __attrs indicates that its sender completes
      // inline, then we can ask the environment for the current scheduler and
      // return that (after checking the scheduler for _its_ completion
      // scheduler).
      else if constexpr (__completes_where_it_starts<_Tag, _Attrs, _Env...>
                         && (__callable<get_start_scheduler_t, _Env const &> || ...))
      {
        using __result_t = __call_result_t<__recurse_query_t,
                                           __call_result_t<get_start_scheduler_t, _Env const &...>,
                                           _Env const &...>;
        return __declfn<__result_t>();
      }
      // Otherwise, if we are asking a scheduler for its value completion
      // scheduler, return the scheduler itself, but only if _Env... is not
      // empty. There is no such default for the error and stopped channels:
      // the scheduler's sender need not complete that way, and if it does,
      // nothing says those completions happen on the scheduler. (If
      // `sched.query(get_completion_scheduler<...>)` is ill-formed, then it is
      // possible that we need to ask again later with an env; e.g., if `sched`
      // is an `inline_scheduler`. If instead we fall back to simply returning
      // `sched`, then we end up with different answers for the
      // `get_completion_scheduler<...>` query depending on whether we ask with
      // an environment or not. That would be weird.)
      else if constexpr (scheduler<_Attrs> && __same_as<_Tag, set_value_t> && sizeof...(_Env) != 0)
      {
        return __declfn<__decay_t<_Attrs>>();
      }
      // Otherwise, no completion scheduler can be determined. Return void.
    }

   public:
    template <class _Attrs,
              class... _Env,
              auto _DeclFn = __get_declfn<_Attrs const &, _Env const &...>()>
    constexpr auto operator()(_Attrs const &__attrs, _Env const &...__env) const noexcept
      -> __unless_one_of_t<decltype(_DeclFn()), void>
    {
      // If __attrs has a completion scheduler, then return it (after checking
      // the scheduler for _its_ completion scheduler):
      if constexpr (__callable<__read_query_t, _Attrs const &, _Env const &...>)
      {
        return __check_domain<_Attrs, _Env...>(
          __recurse_query_t{}(__read_query_t{}(__attrs, __env...), __env...));
      }
      // NOT TO SPEC: Otherwise, if __attrs indicates that its sender completes
      // inline, then we can ask the environment for the current scheduler and
      // return that (after checking the scheduler for _its_ completion
      // scheduler).
      else if constexpr (__completes_where_it_starts<_Tag, _Attrs, _Env...>
                         && (__callable<get_start_scheduler_t, _Env const &> || ...))
      {
        return __check_domain<_Attrs, _Env...>(
          __recurse_query_t{}(get_start_scheduler(__env...), __hide_scheduler{__env}...));
      }
      // Otherwise, we are asking a scheduler for a completion scheduler, so
      // return the scheduler itself.
      else
      {
        return __attrs;
      }
    }

    static constexpr auto query(forwarding_query_t) noexcept -> bool
    {
      return true;
    }
  };

  template <class _Tag, class _Sender, class... _Env>
  concept __has_completion_scheduler_for =
    __sends<_Tag, _Sender, _Env...>
    && __callable<get_completion_scheduler_t<_Tag>, env_of_t<_Sender>, _Env const &...>;

  struct __execute_may_block_caller_t : __query<__execute_may_block_caller_t, true>
  {
    template <class _Attrs>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      static_assert(
        __std::same_as<bool, __call_result_t<__execute_may_block_caller_t, _Attrs const &>>);
      static_assert(__nothrow_callable<__execute_may_block_caller_t, _Attrs const &>);
    }
  };

  //! @brief The type of the @c get_forward_progress_guarantee query object
  //!        [exec.get.forward.progress.guarantee].
  //!
  //! @c get_forward_progress_guarantee(sch) asks the scheduler @c sch what
  //! forward progress guarantee the execution agents it creates provide. This
  //! is a *scheduler query*: it is asked of a scheduler itself, not of an
  //! environment or of a sender's attributes. Algorithms that block waiting
  //! for work on a scheduler, or that must know whether work will ever run
  //! without outside help, use it to decide what is safe.
  //!
  //! - <tt>get_forward_progress_guarantee(sch)</tt> returns
  //!   <tt>sch.query(get_forward_progress_guarantee)</tt>. The call must be
  //!   @c noexcept and the result must be a
  //!   @ref stdexec::forward_progress_guarantee.
  //! - If @c sch does not answer the query, the result is
  //!   @c forward_progress_guarantee::weakly_parallel, the weakest guarantee.
  //!
  //! The query is not forwarding.
  //!
  //! @code{.cpp}
  //! struct my_scheduler
  //! {
  //!   // ...
  //!   auto query(stdexec::get_forward_progress_guarantee_t) const noexcept
  //!     -> stdexec::forward_progress_guarantee
  //!   {
  //!     return stdexec::forward_progress_guarantee::parallel;
  //!   }
  //! };
  //! @endcode
  //!
  //! @see stdexec::forward_progress_guarantee
  //! @see stdexec::get_scheduler
  struct get_forward_progress_guarantee_t
    : __query<get_forward_progress_guarantee_t,
              forward_progress_guarantee::weakly_parallel,
              __q1<__decay_t>>
  {
    template <class _Attrs>
    STDEXEC_ATTRIBUTE(always_inline, host, device)
    static constexpr void __validate() noexcept
    {
      using __result_t = __call_result_t<get_forward_progress_guarantee_t, _Attrs const &>;
      static_assert(__std::same_as<forward_progress_guarantee, __result_t>);
      static_assert(__nothrow_callable<get_forward_progress_guarantee_t, _Attrs const &>);
    }
  };

  STDEXEC_GLOBAL_CONSTANT __execute_may_block_caller_t __execute_may_block_caller{};
  //! @brief The @c get_forward_progress_guarantee query object. See
  //!        @ref get_forward_progress_guarantee_t.
  //! @hideinitializer
  STDEXEC_GLOBAL_CONSTANT get_forward_progress_guarantee_t get_forward_progress_guarantee{};
  //! @brief The @c get_scheduler query object. See @ref get_scheduler_t.
  //! @hideinitializer
  STDEXEC_GLOBAL_CONSTANT get_scheduler_t get_scheduler{};
  //! @brief The @c get_start_scheduler query object. See
  //!        @ref get_start_scheduler_t.
  //! @hideinitializer
  STDEXEC_GLOBAL_CONSTANT get_start_scheduler_t      get_start_scheduler{};
  STDEXEC_GLOBAL_CONSTANT get_delegation_scheduler_t get_delegation_scheduler{};

#  if STDEXEC_NVCC() && STDEXEC_MSVC()
  // Defined in __execution_fwd.hpp for this compiler pair.
#  elif !STDEXEC_GCC() || defined(__OPTIMIZE_SIZE__)
  template <__completion_tag _Query>
  STDEXEC_GLOBAL_CONSTANT_TEMPLATE get_completion_scheduler_t<_Query> get_completion_scheduler{};
#  else
  template <>
  STDEXEC_GLOBAL_CONSTANT get_completion_scheduler_t<set_value_t>
                          get_completion_scheduler<set_value_t>{};
  template <>
  STDEXEC_GLOBAL_CONSTANT get_completion_scheduler_t<set_error_t>
                          get_completion_scheduler<set_error_t>{};
  template <>
  STDEXEC_GLOBAL_CONSTANT get_completion_scheduler_t<set_stopped_t>
                          get_completion_scheduler<set_stopped_t>{};
#  endif

  STDEXEC_MODULE_EXPORT_AUTHORING
  template <class _Tag, sender _Sender, class... _Env>
    requires __sends<_Tag, _Sender, _Env...>
  using __completion_scheduler_of_t =
    __call_result_t<get_completion_scheduler_t<_Tag>, env_of_t<_Sender>, _Env const &...>;

  // TODO(ericniebler): examine all uses of this struct.
  template <class _Scheduler>
  struct __sched_attrs
  {
    template <class... _Env>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto query(get_completion_scheduler_t<set_value_t>,
                         _Env const &...__env) const noexcept
      -> __call_result_t<get_completion_scheduler_t<set_value_t>, _Scheduler, _Env const &...>
    {
      return get_completion_scheduler<set_value_t>(__sched_, __env...);
    }

    template <class... _Env>
    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto query(get_completion_domain_t<set_value_t>, _Env const &...) const noexcept
      -> __call_result_t<get_completion_domain_t<set_value_t>, _Scheduler, _Env const &...>
    {
      return {};
    }

    _Scheduler __sched_;
  };

  template <class _Scheduler>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE __sched_attrs(_Scheduler) -> __sched_attrs<_Scheduler>;

  //////////////////////////////////////////////////////////////////////////////
  // See SCHED-ENV from [exec.snd.expos]
  template <class _Scheduler, class... _Env>
  struct __sched_env
  {
    using __domain_t = __mcall_or<__qi<__detail::__scheduler_domain_t>, void, _Scheduler, _Env...>;

    constexpr explicit __sched_env(_Scheduler __sch, _Env const &...) noexcept
      : __sched_{std::move(__sch)}
    {}

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto query(get_start_scheduler_t) const noexcept
    {
      return __sched_;
    }

    STDEXEC_ATTRIBUTE(nodiscard, always_inline, host, device)
    constexpr auto query(get_domain_t) const noexcept -> __domain_t
      requires __not_same_as<__domain_t, void>
    {
      return {};
    }

    _Scheduler __sched_;
  };

  template <class _Scheduler, class... _Env>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
  __sched_env(_Scheduler, _Env const &...) -> __sched_env<_Scheduler, _Env...>;

  template <class _Sch>
  constexpr auto __mk_sch_env(_Sch __sch) noexcept
  {
    return __sched_env{std::move(__sch)};
  }

  template <class _Sch, class _Env>
  constexpr auto __mk_sch_env([[maybe_unused]] _Sch __sch, _Env const &__env) noexcept
  {
    if constexpr (__completes_where_it_starts<set_value_t, env_of_t<schedule_result_t<_Sch>>, _Env>
                  && __callable<get_start_scheduler_t, _Env const &>)
    {
      auto __sch2 = get_completion_scheduler<set_value_t>(get_start_scheduler(__env),
                                                          __hide_scheduler{__env});
      return __sched_env{std::move(__sch2), __env};
    }
    else
    {
      return __sched_env{std::move(__sch), __env};
    }
  }

  //! This environment is for when one sender is started from the completion of
  //! another sender. In that case, the completion scheduler/domain for the
  //! first sender should be used as the scheduler/domain for the second sender.
  //!
  //! This environment is used by the @c let_[value|error|stopped] algorithms as
  //! well as the @c finally algorithm and @c sequence algorithms.
  //!
  //! @note This env assumes that the results of the first sender are
  //! decay-copied into the operation state of the composite sender.
  //!
  //! @tparam _CvSender The sender whose completion is starting the next sender.
  //! @tparam _Env The environment of the receiver connected to the primary
  //! sender. @tparam _SetTags The completions that cause the next sender to
  //! start. For example, for @c let_value, this would be @c set_value_t, and
  //! for @c finally, this would be @c set_value_t, @c set_error_t, and @c
  //! set_stopped_t.
  template <class... _SetTags>
  struct __mk_secondary_env_t
  {
   private:
    template <class... _SetTags2>
    struct __impl
    {
      template <class _Env, sender_in<_Env> _Sender>
      constexpr auto operator()(_Sender const &__sndr, _Env const &__env) const noexcept
      {
        using __domain_t =
          __detail::__make_domain_t<__completion_domain_of_t<_SetTags2, _Sender, _Env>...>;
        // We can only know the scheduler that the secondary sender is started
        // on if there is exactly one kind of completion that starts the
        // secondary sender.
        STDEXEC_CONSTEXPR_LOCAL bool __has_completion_scheduler =
          sizeof...(_SetTags2) == 1
          && (__has_completion_scheduler_for<_SetTags2, _Sender, _Env> || ...);

        if constexpr (__has_completion_scheduler)
        {
          auto __sch = (get_completion_scheduler<_SetTags2>(get_env(__sndr), __fwd_env(__env)),
                        ...);
          return STDEXEC::__mk_sch_env(__sch, __fwd_env(__env));
        }
        else if constexpr (__not_same_as<__domain_t, indeterminate_domain<>>)
        {
          return __env::cprop<get_domain_t, __domain_t{}>();
        }
        else
        {
          return env{};
        }
      }
    };

   public:
    template <class _Sender, class _Env>
    using __impl_t =
      __mcall<__mremove_if<__mbind_back<__qi<__never_sends_t>, _Sender, __fwd_env_t<_Env const &>>,
                           __q<__impl>>,
              _SetTags...>;

    template <class _Sender, class _Env>
    constexpr auto operator()(_Sender const &__sndr, _Env const &__env) const noexcept
      -> __call_result_t<__impl_t<_Sender, _Env>, _Sender const &, _Env const &>
    {
      return __impl_t<_Sender, _Env>()(__sndr, __env);
    }
  };

  //! Does the sender complete where it starts, when it completes with @c _Tag?
  //! (Or does it never complete that way?) Then an operation that is started
  //! from such a completion starts where the sender started, and the
  //! environment of the receiver connected to the sender says where.
  //! (Otherwise, where it starts is what @c __mk_secondary_env_t says.)
  template <class _Tag, class _Sender, class _Env>
  concept __stays_put_for = __never_sends<_Tag, _Sender, _Env>
                         || __completes_where_it_starts<_Tag, env_of_t<_Sender>, _Env>;

  //////////////////////////////////////////////////////////////////////////////
  // __infallible_scheduler
  template <class _Env>
  using __unstoppable_env_t = env<prop<get_stop_token_t, never_stop_token>, _Env>;

  template <class _Sender, class... _Env>
  concept __infallible_sender = (!__sends<set_error_t, _Sender, _Env...>)
                             && (!__sends<set_stopped_t, _Sender, _Env...>);

  template <class _Scheduler, class... _Env>
  concept __infallible_scheduler = scheduler<_Scheduler>
                                && __infallible_sender<__result_of<schedule, _Scheduler>, _Env...>;

  // Deprecated interfaces
  STDEXEC_MODULE_EXPORT_AUTHORING
  using get_delegatee_scheduler_t
    [[deprecated("get_delegatee_scheduler_t has been renamed "
                 "get_delegation_scheduler_t")]] = get_delegation_scheduler_t;

  STDEXEC_MODULE_EXPORT_AUTHORING
  inline constexpr auto &get_delegatee_scheduler  //
    [[deprecated("get_delegatee_scheduler has been renamed get_delegation_scheduler")]]
    = get_delegation_scheduler;
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
