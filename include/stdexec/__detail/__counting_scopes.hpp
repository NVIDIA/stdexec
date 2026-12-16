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
#pragma once

#include "__config.hpp"

#if STDEXEC_USE_MODULES() && !defined(STDEXEC_IN_MODULE_PURVIEW)

import stdexec;

#else

#  include "__execution_fwd.hpp"

#  include "../stop_token.hpp"  // IWYU pragma: keep for inplace_stop_source
#  include "__atomic.hpp"
#  include "__concepts.hpp"
#  include "__env.hpp"
#  include "__receivers.hpp"
#  include "__schedulers.hpp"
#  include "__sender_concepts.hpp"
#  include "__sender_facade.hpp"
#  include "__stop_when.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <cstddef>
#    include <exception>
#    include <limits>
#    include <memory>
#    include <type_traits>
#    include <utility>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  struct _JOINING_A_COUNTING_SCOPE_NEEDS_A_SCHEDULER_IN_THE_ENVIRONMENT_
  {};

  namespace __counting_scopes
  {
    struct __base_scope;

    // a non-template base class for __join_state
    //
    // here, we implement the intrusive singly-linked list of join operations
    // that have been "registered" with the scope they're joining
    struct __join_state_base
    {
      // we only ever need one of these pointers at a time
      union
      {
        // the scope we're joining; necessary during the execution of start()
        // to reach into the scope and ask whether the join operation can
        // complete inline or needs to be "registered" for deferred completion
        __base_scope* __scope_;
        // if we end up registered for deferred execution then this pointer
        // points to the next operation in the list of registered operations
        __join_state_base* __next_;
      };

      explicit __join_state_base(__base_scope* __scope,
                                 void (*__complete_fn)(__join_state_base*) noexcept) noexcept
        : __scope_(__scope)
        , __complete_(__complete_fn)
      {}

      void __complete() noexcept
      {
        __complete_(this);
      }

     private:
      // the implementation of deferred completion of this operation
      //
      // store a pointer-to-function instead of using a virtual
      // to avoid RTTI overhead
      void (*__complete_)(__join_state_base*) noexcept;
    };

    struct __scope_join_t;

    template <class _Scope>
    struct __scope_join_sender : __facade::__sender<__scope_join_t, _Scope*>
    {};

    template <class _Scope>
    STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    __scope_join_sender(__scope_join_t, _Scope*) -> __scope_join_sender<_Scope>;

    struct __scope_join_t
    {};

    ////////////////////////////////////////////////////////////////////////////
    // [exec.counting.scopes.general] paragraph 4

    // The key of the scope's notification that a join operation can complete: that the
    // scope's last association ended, after the operation was started
    struct __joined
    {};

    // The key of the schedule operation on the start scheduler, which completes a join
    // operation that the scope notifies
    struct __sched_op
    {};

    // The scope's notification. The scope sends it from the thread that ends the last
    // association, so nothing is known about where.
    struct __joined_sender
    {
      using sender_concept        = sender_tag;
      using completion_signatures = STDEXEC::completion_signatures<set_value_t()>;
    };

    struct __join_algo;

    template <class _Env>
    using __scheduler_of_t = __call_result_t<get_start_scheduler_t, _Env const &>;

    template <class _Sender, class _Rcvr>
    struct __join_state : __join_state_base
    {
      using __sched_sender_t = __call_result_t<schedule_t, __scheduler_of_t<env_of_t<_Rcvr>>>;
      using __sched_rcvr_t =
        __facade::__receiver_t<__join_algo, __sched_op, __join_state, _Sender, _Rcvr>;
      // (A walk's state holds a placeholder for the operation: see __facade::__state_op_t.)
      using __op_t =
        __facade::__state_op_t<_Rcvr, connect_result_t, __sched_sender_t, __sched_rcvr_t>;

      // (The algorithm, which is not complete here, is named through the
      // sender.)
      using __algo_t = __facade::__algorithm<typename __decay_t<_Sender>::__tag_t>;

      explicit __join_state(_Sender&& __sndr, _Rcvr&& __rcvr)
        noexcept(__nothrow_connectable<__sched_sender_t, __sched_rcvr_t>)
        : __join_state_base(__algo_t::__scope_of(__sndr), &__join_state::__notify)
        , __rcvr_(std::move(__rcvr))
        , __op_(__facade::__make_state_op<_Rcvr>(STDEXEC::connect,
                                                 schedule(
                                                   get_start_scheduler(STDEXEC::get_env(__rcvr_))),
                                                 __sched_rcvr_t{this}))
      {}

      __join_state(__join_state&&) = delete;

      _Rcvr  __rcvr_;
      __op_t __op_;

     private:
      // The scope calls this, through the function pointer, when the operation can complete
      // (if it did not complete from start).
      static void __notify(__join_state_base* __base) noexcept;
    };

    // scope.join(): if the scope is joined when the operation starts, the operation
    // completes with set_value_t() from start. Otherwise the scope notifies it (with the key
    // __joined) when the scope's last association ends, and the operation then completes on
    // its start scheduler, with a schedule operation.
    struct __join_algo : __facade::__defaults
    {
      // (The start scheduler is in the receiver's environment.)
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      template <class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__joined, _Sender const &, _Env const &...) noexcept
        -> __mtype<__joined_sender>
      {
        return {};
      }

      template <class _Sender, class _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__sched_op,
                                            _Sender const &,
                                            _Env const & __env) noexcept
        -> __facade::__schedule_op<__scheduler_of_t<_Env>>
      {
        return {get_start_scheduler(__env)};
      }

      // Joining needs a start scheduler in the receiver's environment.
      template <class _Sender, class _Receiver>
      using __state_type = __if_c<
        __callable<get_start_scheduler_t, env_of_t<_Receiver> const &>,
        __join_state<_Sender, _Receiver>,
        __mexception<_WHAT_(_JOINING_A_COUNTING_SCOPE_NEEDS_A_SCHEDULER_IN_THE_ENVIRONMENT_),
                     _WHY_(_THE_CURRENT_EXECUTION_ENVIRONMENT_DOES_NOT_HAVE_A_START_SCHEDULER_),
                     _WHERE_(STDEXEC::_IN_ALGORITHM_, __scope_join_t),
                     _WITH_SENDER_(__decay_t<_Sender>),
                     _WITH_ENVIRONMENT_(env_of_t<_Receiver>)>>;

      // The scope that the sender joins. (The scopes derive from __base_scope
      // privately, and befriend this algorithm.)
      template <class _Sender>
      static constexpr auto __scope_of(_Sender const & __sndr) noexcept -> __base_scope*
      {
        return __facade::__get_data(__sndr);
      }

      // (Once the operation is registered with the scope, the scope can complete it at any
      // time, so the path that registers it does not touch the state again.)
      template <class _State, class _Children>
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        return __facade::__choose(
          __state.__scope_->__start_join_sender(__state),
          [&]() noexcept { return __facade::__send(__state.__rcvr_, set_value_t()); },
          []() noexcept { return __facade::__effects<__facade::__starts<__joined>>(); });
      }

      using __facade::__defaults::__complete;

      // The scope's last association ended: complete on the start scheduler.
      template <class _State>
      static constexpr auto __complete(__joined, _State& __state, set_value_t) noexcept
      {
        return __facade::__start_nested<__sched_op>(__state.__op_);
      }
    };

    template <class _Sender, class _Rcvr>
    void __join_state<_Sender, _Rcvr>::__notify(__join_state_base* __base) noexcept
    {
      auto& __self = *static_cast<__join_state*>(__base);
      (void) __join_algo::__complete(__joined(), __self, set_value_t());
    }

    ////////////////////////////////////////////////////////////////////////////
    // [exec.counting.scopes.general] paragraph 5
    //
    // this class template doesn't really *need* to know the concrete type of
    // the scope it's associated with so it's tempting to refactor this into
    // a non-templated struct that operates in terms of a __base_scope*, but
    // keeping it this way ensures that two associations from distinct scopes
    // can't be confused with each other
    template <class _Scope>
    struct __association_t
    {
      __association_t() = default;

      explicit operator bool() const noexcept
      {
        // [exec.counting.scopes.general] paragraph 5.2
        return __scope_ != nullptr;
      }

      [[nodiscard]]
      __association_t try_associate() const noexcept
      {
        // [exec.counting.scopes.general] paragraph 5.3
        if (__scope_)
        {
          return __scope_->__try_associate();
        }
        else
        {
          return __association_t();
        }
      }

     private:
      // the scope needs access to the private constructor
      friend _Scope;

      struct __disassociater
      {
        void operator()(_Scope* __p) const noexcept
        {
          // [exec.counting.scopes.general] paragraph 5.4
          __p->__disassociate();
        }
      };

      // [exec.counting.scopes.general] paragraph 5.1
      std::unique_ptr<_Scope, __disassociater> __scope_;

      explicit __association_t(_Scope& __scope) noexcept
        : __scope_(std::addressof(__scope))
      {}
    };

    struct __base_scope
    {
      // we represent the (count, state) pair in a single std::size_t by
      // allocating the lower three bits to state, leaving all the rest of the
      // bits for count; the result is that we can count up to MAX_SIZE_T >> 3
      // outstanding ops.
      //
      // The extra parens around the function name are to work around windows.h
      // defining a function-like macro named max.
      static constexpr std::size_t max_associations = (std::numeric_limits<std::size_t>::max)()
                                                   >> 3;

      __base_scope() = default;

      // [exec.simple.counting.ctor] paragraph 1
      // Postconditions: count is 0 and state is unused.
      //
      // @note we rely on the __bits_ initializer to meet the postconditions
      __base_scope(__base_scope&&) = delete;

      ~__base_scope()
      {
        // [exec.simple.counting.ctor] paragraph 2
        //
        // Effects: If state is not one of joined, unused, or unused-and-closed,
        // invokes terminate. Otherwise, has no effects.
        //
        // @note we check the termination conditions in __destructible()
        //
        // Regarding memory ordering, there are three cases to consider here:
        // 1. we're about to terminate, in which case memory ordering is
        //    irrelevant;
        // 2. the scope is unused, which means there were never any associated
        //    operations to synchronize with, which again means the ordering
        //    doesn't matter; or
        // 3. the scope was used and has been joined.
        //
        // In the third case, any threads that completed a join-sender have
        // synchronized with all the now-completed associated operations but the
        // scope may be destroyed on yet another thread so we ought to execute a
        // load-acquire to ensure the current thread has properly synchronized.
        auto __bits = __bits_.load(__std::memory_order_acquire);
        if (!__destructible(__bits))
        {
          std::terminate();
        }
      }

      void close() noexcept
      {
        // [exec.simple.counting.mem] paragraph 2
        // Effects: If state is
        //  (2.1) -- unused, then changes state to unused-and-closed
        //  (2.2) -- open, then changes state to closed
        //  (2.3) -- open-and-joining, then changes state to closed-and-joining
        //  (2.4) -- otherwise, no effect.
        //
        // @note Given our choice of representation, the implementation is
        //       simply "set the __closed bit" so we don't have to check
        //       anything before updating our state.
        //
        // We need store-release semantics to ensure this closure happens-before
        // any subsequent calls to __try_associate that must fail as a result of
        // this closure; we don't use acquire-release semantics because the
        // caller is *sending* a signal, not receiving one
        __bits_.fetch_or(__closed, __std::memory_order_release);
      }

      bool __try_associate() noexcept
      {
        constexpr auto __make_new_bits = [](std::size_t __bits) noexcept
        {
          // [exec.simple.counting.mem] paragraph 5 and 5.3 say there is no
          // effect if state is closed or if count is equal to max_associations
          // so we should not be calculating a new (count, state) pair if either
          // of those conditions hold.
          STDEXEC_ASSERT(!__is_closed(__bits) && __count(__bits) < max_associations);

          // [exec.simple.counting.mem] paragraph 5
          // Effects: .... Otherwise, if state is
          //  (5.1) -- unused, then increments count and changes state to open;
          //  (5.2) -- open or open-and-joining, then increments count;
          //
          // @note we represent "open" with __join_needed, and
          //       "open-and-joining" with (__join_needed | __join_running) so
          //       we can implement the update to state by simply ensuring the
          //       __join_needed bit is set; incrementing count is done in the
          //       obvious way.
          return __make_bits(__count(__bits) + 1ul, __state(__bits) | __join_needed);
        };

        // we might be about to observe that the scope has been closed; we
        // should establish that the closure happened-before this attempt to
        // associate so this needs to be a load-acquire
        auto        __old_bits = __bits_.load(__std::memory_order_acquire);
        std::size_t __new_bits;  // intentionally uninitialized

        do
        {
          // [exec.simple.counting.mem] paragraph 5
          // Effects: if count is equal to max_associations then no effects.
          // Otherwise, if state is
          //  ...
          //  (5.3) -- otherwise, no effect.
          //
          // @note Paragraph 5.3 applies when state is closed,
          // closed-and-joining, or joined, all of which can be detected by
          // checking the closed bit
          if (__is_closed(__old_bits) || __count(__old_bits) == max_associations)
          {
            // Paragraph 6 (the Returns clause) says we return assoc-t()
            // "otherwise", which applies when count is not incremented, i.e.
            // right here.
            return false;
          }

          __new_bits = __make_new_bits(__old_bits);
        }
        while (!__bits_.compare_exchange_weak(
          __old_bits,
          __new_bits,
          // on success we only need store-relaxed because we're "just"
          // incrementing a reference count but on failure we need load-acquire
          // to synchronize with the thread that closed the scope if we happen
          // to observe that; it's UB for the on-failure ordering to be weaker
          // than the on-success ordering so we have to use acquire for both.
          __std::memory_order_acquire));

        // [exec.simple.counting.mem] paragraph 6
        //
        // Returns: If count was incremented, an object of type assoc-t that is
        // engaged and associated with *this, and assoc-t() otherwise.
        //
        // @note we only break out of the while loop and execute this return
        //       statement if the CAS succeeded, the side effect of which is to
        //       increment count, so we must return "an object of type assoc-t
        //       that is engaged and associated with *this" here.
        return true;
      }

      void __disassociate() noexcept
      {
        // @note The spec says, "Decrements count. If count is zero after
        //       decrementing and state is [joining] then changes state to
        //       joined...", which could be transliterated to code like so:
        //
        //         auto __old_count = __count(__bits_.fetch_sub(1 << 3));
        //
        //         if (__old_count == 1)
        //           __bits_.store(__closed);
        //
        //       but that would introduce a race condition: if the scope is
        //       open then another sender could be associated with the scope
        //       between the fetch_sub and the store, leading to an invalid
        //       state. Instead, we use a CAS loop to atomically update the
        //       count and state simultaneously.

        constexpr auto __make_new_bits = [](std::size_t __bits) noexcept
        {
          // [exec.simple.counting.mem] paragraph 8
          // Effects: Decrements count. ...
          auto const __new_count = __count(__bits) - 1ul;
          // ... If count is zero after decrementing and state is
          // open-and-joining or closed-and-joining, changes state to joined...
          //
          // @note We can check for both open-and-joining and closed-and-joining
          //       by checking the joining bit; it doesn't matter whether the
          //       scope is open or closed, only whether a join-sender is
          //       pending or not.
          //
          // @note We keep the joining bit set in the joined state. The join
          //       operations registered with *this are dequeued below, after
          //       this update to __bits_ has been published, and a join
          //       operation that starts in between must not complete inline:
          //       completing it can destroy *this. The joining bit tells
          //       __start_join_sender to look at __registered_join_ops_
          //       instead.
          auto const __new_state = (__new_count == 0ul && __is_joining(__bits)
                                      ? __closed | __join_running
                                      : __state(__bits));

          STDEXEC_ASSERT(__new_count < __count(__bits));

          return __make_bits(__new_count, __new_state);
        };

        // relaxed is sufficient here because the CAS loop we're about to run
        // won't complete until we've synchronized with acquire-release
        // semantics
        auto        __old_bits = __bits_.load(__std::memory_order_relaxed);
        std::size_t __new_bits;  // intentionally uninitialized

        // [exec.simple.counting.mem] paragraph 7
        // Preconditions: count > 0
        STDEXEC_ASSERT(__count(__old_bits) > 0ul);

        do
        {
          __new_bits = __make_new_bits(__old_bits);
        }
        while (!__bits_.compare_exchange_weak(
          __old_bits,
          __new_bits,
          // on success, we need store-release semantics to publish the
          // consequences of the just-finished operation to other scope users,
          // and we also need load-acquire semantics in case we're the last
          // associated operation to complete and thus initiate the tear-down of
          // the scope
          __std::memory_order_acq_rel,
          // on failure, we're going to immediately try to synchronize again so
          // we can get away with relaxed semantics
          __std::memory_order_relaxed));

        if (__is_joined(__new_bits))
        {
          // [exec.simple.counting.mem] paragraph 8 continued...
          // [state has been updated to joined so] call complete() on all
          // objects registered with *this
          //
          // @note dequeuing the registered join operations is the last use of
          //       *this; once it is done, any join operation can complete and
          //       destroy the scope.
          __complete_registered_join_operations();
        }
        else
        {
          STDEXEC_ASSERT(!__is_joining(__new_bits) || __count(__new_bits) > 0ul);
        }
      }

      bool __start_join_sender(__counting_scopes::__join_state_base& __join_op) noexcept
      {
        // relaxed is sufficient because the CAS loop below will continue until
        // we've synchronized
        auto __old_bits = __bits_.load(__std::memory_order_relaxed);

        do
        {
          // [exec.simple.counting.mem] para (9.1)
          // unused, unused-and-closed, or joined -> joined
          //
          // @note there's a spec bug; we need to move to the joined
          //       state and return true when count is zero, regardless
          //       of state
          if (__count(__old_bits) == 0ul)
          {
            if (__is_joining(__old_bits))
            {
              // The last associated operation found join operations pending
              // when it disassociated, and moved the scope to the joined
              // state. It may not have dequeued those operations yet, and it
              // uses *this until it has. So we must not complete inline
              // unless the dequeue has happened; otherwise our completion
              // could destroy the scope while it is still in use.
              //
              // __register tells us which it is: it fails if the list has
              // been dequeued, and otherwise it adds __join_op to the list
              // that is about to be dequeued and completed.
              //
              // This state is final so there is no need for a CAS, and
              // __register synchronizes with the dequeue.
              return !__register(__join_op);
            }

            auto const __new_bits = __make_bits(__count(__old_bits), __closed);

            STDEXEC_ASSERT(__is_joined(__new_bits));

            // try to make it joined
            if (__bits_.compare_exchange_weak(
                  __old_bits,
                  __new_bits,
                  // on success, we need to publish to future callers of
                  // try_associate that the scope is closed and consume from all
                  // the now-completed associated operations any updates they
                  // made so we need acquire-release semantics
                  __std::memory_order_acq_rel,
                  // on failure, relaxed is fine because we'll loop back and try
                  // again to synchronize
                  __std::memory_order_relaxed))
            {
              return true;
            }
          }
          // - [exec.simple.counting.mem] para (9.2)
          //   open or open-and-joining -> open-and-joining
          // - [exec.simple.counting.mem] para (9.3)
          //   closed or closed-and-joining -> closed-and-joining
          else
          {
            STDEXEC_ASSERT(__is_join_needed(__old_bits));

            // try to make it {open|closed}-and-joining
            auto const __new_bits = __old_bits | __join_running;

            STDEXEC_ASSERT(__is_joining(__new_bits));

            if (__bits_.compare_exchange_weak(
                  __old_bits,
                  __new_bits,
                  // on success, relaxed is sufficient because __register will
                  // further synchronize; it's fine for the joining thread to
                  // synchronize with associated operations on
                  // __registered_join_ops_ and not on __bits because
                  // __disassociate decrements the outstanding operation count
                  // with acquire-release semantics and then the last
                  // decrementer dequeues the list of registered joiners with
                  // acquire-release semantics, establishing that all decrements
                  // strongly happen-before the completion of any join
                  // operation.
                  //
                  // on failure, relaxed is sufficient because we'll loop around
                  // and try again
                  __std::memory_order_relaxed))
            {
              return !__register(__join_op);
            }
          }
        }
        while (true);
      }

     private:
      static constexpr std::size_t __closed{1ul};
      static constexpr std::size_t __join_needed{2ul};
      static constexpr std::size_t __join_running{4ul};

      // Storage for the (count, state) pair referenced in the spec; we store
      // the spec'd "state" in the lower three bits and the spec'd "count" in
      // all the rest of the bits; the states named in the spec map like so:
      //   unused             = all bits zero
      //   open               = any count |                  __join_needed
      //   closed             = any count |                  __join_needed | __closed
      //   open-and-joining   = any count | __join_running | __join_needed
      //   closed-and-joining = any count | __join_running | __join_needed | __closed
      //   unused-and-closed  = zero      |                                  __closed
      //   joined             = zero      |                                  __closed
      //                     or zero      | __join_running |                 __closed
      //
      // The second representation of joined is the one that the last
      // associated operation leaves behind when it finds join operations
      // pending. See __disassociate and __start_join_sender.
      //
      // INVARIANT: __bits_ = (count << 3) | (state & 7)
      __std::atomic<std::size_t> __bits_{0ul};

      // An intrusive singly-linked list of join-sender operation states;
      // elements of the list have been "registered" to be completed when the
      // last outstanding associated operation completes. The value can be the
      // possibly-null pointer to the head of the list (where nullptr means the
      // list is empty) or `this`, which is the sentinel value that indicates
      // that the last associated operation has been disassociated and any
      // previously-registered join operations have been (or are about to be)
      // completed.
      __std::atomic<void*> __registered_join_ops_{nullptr};

      // returns true in the unused and unused-and-closed states; since the bit
      // pattern for joined matches the unused-and-closed bit pattern, returns
      // true in the joined state, too
      static constexpr bool __is_unused(std::size_t __bits) noexcept
      {
        return (__bits & __join_needed) == 0ul;
      }

      // returns true in the unused, open, and open-and-joining states
      static constexpr bool __is_open(std::size_t __bits) noexcept
      {
        return (__bits & __closed) == 0ul;
      }

      // returns true in the closed, closed-and-joining, unused-and-closed, and
      // joined states
      static constexpr bool __is_closed(std::size_t __bits) noexcept
      {
        return !__is_open(__bits);
      }

      // returns true in the joined state, one representation of which is
      // shared with the unused-and-closed state; for the scope to be fully
      // joined, the number of outstanding associated operations must be zero,
      // so, apart from the joining bit, we check for exact equality with
      // __closed rather than using it as a bit mask
      static constexpr bool __is_joined(std::size_t __bits) noexcept
      {
        return (__bits & ~__join_running) == __closed;
      }

      // returns true in the open-and-joining and closed-and-joining states,
      // and in the joined state if it was reached from one of those
      static constexpr bool __is_joining(std::size_t __bits) noexcept
      {
        return (__bits & __join_running) != 0ul;
      }

      // returns false in the unused, unused-and-closed, and joined states;
      // return true in all other states
      static constexpr bool __is_join_needed(std::size_t __bits) noexcept
      {
        return !__is_unused(__bits);
      }

      // returns true if the destructor is safe to run
      static constexpr bool __destructible(std::size_t __bits) noexcept
      {
        // acceptable terminal states are unused (__bits == 0),
        // unused-and-closed, and joined
        return __bits == 0ul || __is_joined(__bits);
      }

      // extracts from __bits what the spec calls count, which is the number of
      // outstanding operations associated with this scope
      static constexpr std::size_t __count(std::size_t __bits) noexcept
      {
        return __bits >> 3;
      }

      // extracts from __bits what the spec calls state, which determines where
      // this scope is in its lifecycle and which operations are valid
      static constexpr std::size_t __state(std::size_t __bits) noexcept
      {
        return __bits & 7ul;
      }

      // composes ___new_count and __new_state into the packed representation we
      // store in __bits
      static constexpr std::size_t
      __make_bits(std::size_t ___new_count, std::size_t __new_state) noexcept
      {
        // no high bits set
        STDEXEC_ASSERT(__count(___new_count << 3) == ___new_count);

        // no high bits set
        STDEXEC_ASSERT(__state(__new_state) == __new_state);

        return (___new_count << 3) | __state(__new_state);
      }

      bool __register(__join_state_base& __join_op) noexcept
      {
        // we need acquire semantics in case the join operation being started is
        // about to observe that the last decrement has already happened; in
        // that case, we need to establish that all of the now-completed
        // associated operations happen-before the completion of this join
        // operation
        auto* __head = __registered_join_ops_.load(__std::memory_order_acquire);

        do
        {
          if (__head == this)
          {
            // __registered_join_ops_ == this when the list has been cleared
            return false;
          }

          // make __join_op's __next_ point to the current head; note that, on
          // the first iteration of this loop, this assignment is the first
          // write to __next_ that establishes a non-indeterminate value for the
          // variable
          __join_op.__next_ = static_cast<__join_state_base*>(__head);
        }
        while (
          // try to make the head point to __join_op
          !__registered_join_ops_.compare_exchange_weak(
            __head,
            std::addressof(__join_op),
            // on success, we need at least release semantics to ensure that the
            // final disassociation can see the full join operation when it
            // dequeues the list of registered operations with acquire
            // semantics; however, the on-success ordering has to be at least as
            // strong as the on-failure ordering, for which we need acquire
            // semantics, so on-success has to be acquire-release.
            __std::memory_order_acq_rel,
            // on failure, we need acquire semantics in case we're about to
            // observe the sentinel value and return early without trying again
            __std::memory_order_acquire));

        return true;
      }

      __join_state_base* __dequeue_registered_join_operations() noexcept
      {
        // leave __registered_join_ops_ pointing at *this, which we use as a
        // sentinel; any join operations that start after this exchange will
        // observe the sentinel, conclude that the scope has already been
        // joined, and thus complete inline
        //
        // we need acquire semantics to establish that this dequeue operation
        // happens-after all the now-completed associated operations, and we
        // need release semantics to ensure that any future join-senders that
        // observe the sentinel value perform that observation with a
        // happens-after relationship with the current update
        void* __waiting_ops = __registered_join_ops_.exchange(this, __std::memory_order_acq_rel);

        // at this point, __waiting_ops had better be either nullptr or the
        // address of a join operation waiting to be completed; otherwise, the
        // upcoming static_cast is UB
        STDEXEC_ASSERT(__waiting_ops != this);

        return static_cast<__join_state_base*>(__waiting_ops);
      }

      void __complete_registered_join_operations() noexcept
      {
        for (auto* __ops = __dequeue_registered_join_operations(); __ops != nullptr; /*nothing*/)
        {
          // completing an async operation is likely to lead to the end of that
          // operation's lifetime so make sure we advance the cursor before we
          // invoke __complete on the current list element; otherwise, it may be
          // UB to access __next_
          auto* __op = std::exchange(__ops, __ops->__next_);
          __op->__complete();
        }
      }
    };
  }  // namespace __counting_scopes

  template <>
  struct __facade::__algorithm<__counting_scopes::__scope_join_t> : __counting_scopes::__join_algo
  {};

  //////////////////////////////////////////////////////////////////////////////
  // [exec.scope.simple.counting]
  STDEXEC_MODULE_EXPORT
  class simple_counting_scope : private __counting_scopes::__base_scope
  {
   public:
    using __assoc_t = __counting_scopes::__association_t<simple_counting_scope>;

    ////////////////////////////////////////////////////////////////////////////
    // [exec.simple.counting.token]
    struct token
    {
      template <sender _Sender>
      [[nodiscard]]
      _Sender&& wrap(_Sender&& __snd) const noexcept
      {
        // [exec.simple.counting.token] paragraph 1
        return static_cast<_Sender&&>(__snd);
      }

      [[nodiscard]]
      __assoc_t try_associate() const noexcept
      {
        // [exec.simple.counting.token] paragraph 2
        return __scope_->__try_associate();
      }

     private:
      friend class simple_counting_scope;

      simple_counting_scope* __scope_;

      explicit token(simple_counting_scope* __scope) noexcept
        : __scope_(__scope)
      {}
    };

    using __counting_scopes::__base_scope::max_associations;

    [[nodiscard]]
    token get_token() noexcept
    {
      // [exec.simple.counting.mem] paragraph 1
      return token{this};
    }

    // [exec.simple.counting.mem] paragraphs 2 and 3
    using __counting_scopes::__base_scope::close;

    [[nodiscard]]
    sender auto join() noexcept
    {
      // [exec.simple.counting.mem] paragraph 4
      return __counting_scopes::__scope_join_sender{__counting_scopes::__scope_join_t(), this};
    }

   private:
    // needs access to call __try_associate
    friend __assoc_t;
    // needs access to call the public members of __base_scope
    friend __counting_scopes::__join_algo;

    __assoc_t __try_associate() noexcept
    {
      // [exec.simple.counting.mem] paragraphs 5 and 6
      if (__counting_scopes::__base_scope::__try_associate())
      {
        return __assoc_t{*this};
      }
      else
      {
        return __assoc_t{};
      }
    }
  };

  //////////////////////////////////////////////////////////////////////////////
  // [exec.scope.counting]
  STDEXEC_MODULE_EXPORT
  class counting_scope : private __counting_scopes::__base_scope
  {
   public:
    using __assoc_t = __counting_scopes::__association_t<counting_scope>;

    struct token
    {
      template <sender _Sender>
      [[nodiscard]]
      sender auto wrap(_Sender&& __snd) const
        noexcept(__nothrow_constructible_from<std::remove_cvref_t<_Sender>, _Sender>)
      {
        // [exec.scope.counting] paragraph 7
        return __stop_when(static_cast<_Sender&&>(__snd), __scope_->__stop_source_.get_token());
      }

      [[nodiscard]]
      __assoc_t try_associate() const noexcept
      {
        // [exec.scope.counting] paragraph 8
        return __scope_->__try_associate();
      }

     private:
      friend class counting_scope;

      counting_scope* __scope_;

      explicit token(counting_scope* __scope) noexcept
        : __scope_(__scope)
      {}
    };

    using __counting_scopes::__base_scope::max_associations;

    [[nodiscard]]
    token get_token() noexcept
    {
      // [exec.scope.counting] paragraph 2
      return token{this};
    }

    using __counting_scopes::__base_scope::close;

    [[nodiscard]]
    sender auto join() noexcept
    {
      return __counting_scopes::__scope_join_sender{__counting_scopes::__scope_join_t(), this};
    }

    void request_stop() noexcept
    {
      // [exec.scope.counting] paragraphs 3 and 4
      __stop_source_.request_stop();
    }

   private:
    // needs access to call __try_associate
    friend __assoc_t;
    // needs access to call the public members of __base_scope
    friend __counting_scopes::__join_algo;

    inplace_stop_source __stop_source_;

    __assoc_t __try_associate() noexcept
    {
      // [exec.scope.counting] paragraphs 5 and 6
      if (__counting_scopes::__base_scope::__try_associate())
      {
        return __assoc_t{*this};
      }
      else
      {
        return __assoc_t{};
      }
    }
  };
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
