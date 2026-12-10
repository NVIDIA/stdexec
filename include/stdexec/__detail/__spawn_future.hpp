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

#  include "../stop_token.hpp"
#  include "__atomic.hpp"
#  include "__concepts.hpp"
#  include "__just.hpp"
#  include "__receivers.hpp"
#  include "__scope.hpp"
#  include "__scope_concepts.hpp"
#  include "__sender_facade.hpp"
#  include "__senders.hpp"
#  include "__spawn_common.hpp"
#  include "__storage.hpp"
#  include "__tuple.hpp"
#  include "__type_traits.hpp"

#  if !STDEXEC_USE_MODULES()
#    include <memory>
#    include <type_traits>
#    include <utility>
#  endif

#  include "__prologue.hpp"

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <class _Signature>
  using __decayed_signature_t = __mapply<__mtransform<__q1<__decay_t>, __q<__fn_t>>, _Signature>;

  template <class _Signature>
  inline constexpr bool __nothrow_storable_signature =
    __mapply<__qq<__nothrow_decay_copyable_t>, _Signature>::value;

  //////////////////////////////////////////////////////////////////////////////
  // [exec.spawn.future]
  namespace __spawn_future
  {
    struct __try_cancelable
    {
      explicit __try_cancelable(void (*__try_cancel_fn)(__try_cancelable*) noexcept) noexcept
        : __try_cancel_(__try_cancel_fn)
      {}

      __try_cancelable(__try_cancelable&&) = delete;

      void __try_cancel() noexcept
      {
        __try_cancel_(this);
      }

     protected:
      ~__try_cancelable() = default;

     private:
      void (*__try_cancel_)(__try_cancelable*) noexcept;
    };

    // this is the stop callback registered by a future (i.e. the result of
    // spawn_future) when it is connected and started; once registered, it
    // ensures that stop requests delivered to the started future are forwarded
    // into the spawned work
    struct __future_stop_callback
    {
      __try_cancelable* __self_;

      void operator()() noexcept
      {
        __self_->__try_cancel();
      }
    };

    template <bool _NothrowSyncWork, class... _Sigs>
    struct __future_completions
    {
      // this case handles _NothrowSyncWork == true
      // this case is applicable when both conditions are true:
      // - the results of all possible completions can be decay-copied into the
      //   decayed-tuple that stores the results for later consumption by the
      //   future; and
      // - the stop token provided by the future's receiver can
      //   no-throw-construct a stop callback in the future's operation state
      using type = __mcall<__munique<__qq<completion_signatures>>,
                           set_stopped_t(),
                           __decayed_signature_t<_Sigs>...>;
    };

    template <class... _Sigs>
    struct __future_completions<false, _Sigs...>
    {
      using type = __mcall<__munique<__qq<completion_signatures>>,
                           set_stopped_t(),
                           set_error_t(std::exception_ptr),
                           __decayed_signature_t<_Sigs>...>;
    };

    template <class _Env>
    inline constexpr bool __stop_callback_is_nothrow_constructible = __nothrow_constructible_from<
      stop_callback_for_t<stop_token_of_t<_Env>, __future_stop_callback>,
      stop_token_of_t<_Env>,
      __future_stop_callback>;

    STDEXEC_MODULE_EXPORT_AUTHORING
    template <class _Env, class... _Sigs>
    using __future_completions_t =
      __future_completions<__stop_callback_is_nothrow_constructible<_Env>
                             && (__nothrow_storable_signature<_Sigs> && ...),
                           _Sigs...>::type;

    // [exec.spawn.future] paragraph 3
    template <class _Completions>
    struct __spawn_future_state_base;

    template <class... _Sigs>
    struct __spawn_future_state_base<completion_signatures<_Sigs...>> : __try_cancelable
    {
      using __variant_t = __results_storage<set_stopped_t(), _Sigs...>;
      template <class _Env>
      using __completions_t = __future_completions_t<_Env, _Sigs...>;

      // The completions with which a future's operation receives the results (see
      // __consume): an exception_ptr error is among them if storing the results can throw.
      using __results_completions_t =
        __future_completions<(__nothrow_storable_signature<_Sigs> && ...), _Sigs...>::type;

      __variant_t __result_;

      explicit __spawn_future_state_base(
        void (*__try_cancel_fn)(__try_cancelable*) noexcept,
        void (*__complete_fn)(__spawn_future_state_base*) noexcept) noexcept
        : __try_cancelable(__try_cancel_fn)
        , __complete_(__complete_fn)
      {}

      __spawn_future_state_base(__spawn_future_state_base&&) = delete;

      void __complete() noexcept
      {
        __complete_(this);
      }

     protected:
      ~__spawn_future_state_base() = default;

     private:
      void (*__complete_)(__spawn_future_state_base*) noexcept;
    };

    // [exec.spawn.future] paragraph 5
    template <class _Completions>
    struct __spawn_future_receiver
    {
      using receiver_concept = receiver_tag;

      __spawn_future_state_base<_Completions>* __state_;

      template <class... _Ts>
      void set_value(_Ts&&... __ts) && noexcept
      {
        __set_complete<set_value_t>(static_cast<_Ts&&>(__ts)...);
      }

      template <class _E>
      void set_error(_E&& __e) && noexcept
      {
        __set_complete<set_error_t>(static_cast<_E&&>(__e));
      }

      void set_stopped() && noexcept
      {
        __set_complete<set_stopped_t>();
      }

     private:
      template <class _Tag, class... _Ts>
      void __set_complete(_Ts&&... __ts) noexcept
      {
        STDEXEC_TRY
        {
          using __tuple_t = __decayed_tuple<_Tag, _Ts...>;
          __state_->__result_.template emplace<__tuple_t>(_Tag{}, static_cast<_Ts&&>(__ts)...);
        }
        STDEXEC_CATCH_ALL
        {
          if constexpr (!__nothrow_decay_copyable<_Ts...>)
          {
            using tuple_t = __decayed_tuple<set_error_t, std::exception_ptr>;
            __state_->__result_.template emplace<tuple_t>(set_error_t{}, std::current_exception());
          }
        }

        __state_->__complete();
      }
    };

    // [exec.spawn.future] paragraph 6
    // ssource-t is inplace_stop_token
    template <class _Sender, class _Env>
    using __future_spawned_sender = decltype(write_env(__stop_when(__declval<_Sender>(),
                                                                   inplace_stop_token{}),
                                                       __declval<_Env>()));

    // [exec.spawn.future] paragraph 7
    template <class _Alloc, scope_token _Token, sender _Sender, class _Env>
    struct __spawn_future_state final
      : __spawn_future_state_base<
          // NOT TO SPEC: see
          // https://github.com/cplusplus/sender-receiver/issues/356
          completion_signatures_of_t<__future_spawned_sender<_Sender, _Env>, env<>>>
    {
      using __sender_t   = __future_spawned_sender<_Sender, _Env>;
      using __sigs_t     = completion_signatures_of_t<__sender_t, env<>>;
      using __base_t     = __spawn_future_state_base<__sigs_t>;
      using __receiver_t = __spawn_future_receiver<__sigs_t>;
      using __opstate_t  = connect_result_t<__sender_t, __receiver_t>;

      __spawn_future_state(_Alloc __alloc, _Sender&& __sndr, _Token __token, _Env __env)
        : __base_t(__do_try_cancel, __do_complete)
        , __alloc_(std::move(__alloc))
        , __op_(STDEXEC::connect(write_env(__stop_when(static_cast<_Sender&&>(__sndr),
                                                       __stop_source_.get_token()),
                                           std::move(__env)),
                                 __receiver_t(this)))
        , __assoc_(__token.try_associate())
      {
        if (__assoc_)
        {
          STDEXEC::start(__op_);
        }
        else
        {
          STDEXEC::set_stopped(__receiver_t(this));
        }
      }

      // NOTE: _Rcvr is unconstrained because the thing we pass doesn't satisfy
      // receiver
      template <class _Rcvr>
      void __consume(_Rcvr& __rcvr) noexcept
      {
        // Write this before synchronizing with the producer, below.
        __callback_ = [](__spawn_future_state* __self, void* __ptr) noexcept
        {
          auto& __registered_rcvr = *static_cast<_Rcvr*>(__ptr);
          if (__self != nullptr)
          {
            __self->__do_consume(__registered_rcvr);
          }
          else
          {
            STDEXEC::set_stopped(std::move(__registered_rcvr));
          }
        };

        void* __sentinel = nullptr;
        if (__registered_receiver_.compare_exchange_strong(
              __sentinel,
              std::addressof(__rcvr),
              // We need store-release on success to ensure that the future
              // completion of the producer can see the callback we wrote into
              // __callback_, and we need load-acquire on failure in case we're
              // about to observe that the producer has already finished so we
              // can see the result it produced. The success order must be
              // stronger than the failure order so success has to be
              // acquire-release.
              __std::memory_order_acq_rel,
              __std::memory_order_acquire))
        {
          // Since our CAS succeeded, we can conclude that we observed a null
          // __registered_receiver_ and successfully updated it to point to the
          // receiver. That means the consumer has successfully registered a
          // receiver and it's up to the producer to complete it when the result
          // is ready; alternatively, a stop request may arrive leading
          // __try_cancel to try to complete us eagerly with set_stopped. In
          // either case, __try_cancel and __complete will negotiate how to
          // complete the future and we have nothing left to do.
          return;
        }

        if (__sentinel == (this + 1))
        {
          // NOTE: we didn't update __registered_receiver_
          //
          // __try_cancel ran before both __complete and __consume; now we need
          // to negotiate with __complete to decide whether it finished in time
          // to consume its output.
          //
          // We need acquire-release semantics here. If we succeed in abandoning
          // the operation then the producer will be responsible for invoking
          // __destroy, which means it needs to see the write to __callback_,
          // which requires a store-release. IF we fail to abandon the operation
          // then that means the producer finished in time for us to consume its
          // result, which means we need a load-acquire to consume it properly.
          __sentinel = __registered_receiver_.exchange(this, __std::memory_order_acq_rel);
        }

        if (__sentinel == this)
        {
          // Either the producer completed before we CAS'd, or it snuck in and
          // completed between our CAS and our exchange; in either case, we
          // ought to consume its result.
          __do_consume(__rcvr);
          __destroy();
        }
        else
        {
          STDEXEC_ASSERT(__sentinel == (this + 1));
          // Our exchange observed the same (this + 1) that the CAS did, which
          // means that the producer didn't finish in time; also, by setting
          // __registered_receiver_ to (this), we've marked the operation as
          // "ready for destruction" by the producer so the current object may
          // already be destroyed. We must complete with set_stopped.
          STDEXEC::set_stopped(std::move(__rcvr));
        }
      }

      void __abandon() noexcept
      {
        // We're about to mark the consuming side as complete, at which point
        // the producing side is free to destroy this object so we can't
        // "optimize" by deferring this stop request
        __stop_source_.request_stop();

        // We need store-release semantics if we happen to be completing the
        // consumer side before the producer side has finished because we need
        // to publish the writes committed in the above call to request_stop for
        // the destructor not to commit a data race. We need load-acquire
        // semantics if we happen to be second to consume the writes done by the
        // producer so the destructor can destroy that data without committing a
        // data race. In combination, we need acquire-release semantics here.
        void* __sentinel = __registered_receiver_.exchange(this, __std::memory_order_acq_rel);

        if (__sentinel == nullptr)
        {
          // The producer hadn't finished by the time we marked the consumer as
          // done so we've handed over clean-up responsibility and have nothing
          // else to do.
          return;
        }
        else
        {
          STDEXEC_ASSERT(__sentinel == this);
          // The producer side completed before we did so we're responsible for
          // clean-up.
          __destroy();
        }
      }

     private:
      using __assoc_t = std::remove_cvref_t<decltype(__declval<_Token&>().try_associate())>;

      _Alloc              __alloc_;
      inplace_stop_source __stop_source_;
      __opstate_t         __op_;
      __assoc_t           __assoc_;
      // Type-erased receiver. Several possible values:
      // 1. `nullptr` means "unset"
      // 2. `this` means either the producer or consumer is done with the
      //    operation and the other (whichever hasn't completed yet) is
      //    responsible for clean-up
      // 3. `this` + 1 means that the future has received a stop request and
      //    __try_cancel has marked the operation so that __complete and
      //    __consume can negotiate how to complete
      // 4. any other value means __consume has "registered" its receiver to be
      //    completed by __complete when it is invoked
      __std::atomic<void*> __registered_receiver_{nullptr};
      // The protocol owns one reference; an executing cancellation callback
      // temporarily owns another because request_stop can complete inline.
      __std::atomic<unsigned> __lifetime_refs_{1};
      // Type-erased completion callback.
      //
      // The void* will receive the address of the receiver, which will need to
      // have its type unerased. The __spawn_future_state* will receive either
      // `this`, indicating the callback ought to complete the receive with the
      // value of __result_, which can be retrieved through the self-pointer, or
      // nullptr, indicating that the receiver should be completed with
      // set_stopped because the future received and processed a stop request
      // before the producer could finish.
      void (*__callback_)(__spawn_future_state*, void*) noexcept;

      void __destroy() noexcept
      {
        if (__lifetime_refs_.fetch_sub(1, __std::memory_order_acq_rel) != 1)
          return;
        [[maybe_unused]]
        auto __assoc = std::move(__assoc_);

        {
          using __traits =
            std::allocator_traits<_Alloc>::template rebind_traits<__spawn_future_state>;
          typename __traits::allocator_type __alloc(std::move(__alloc_));
          __traits::destroy(__alloc, this);
          __traits::deallocate(__alloc, this, 1);
        }
      }

      // NOTE: __rcvr's type is unconstrained because the thing we pass doesn't
      // satisfy receiver
      void __do_consume(auto& __rcvr) noexcept
      {
        std::move(this->__result_).__complete(__rcvr);
      }

      static void __do_complete(__base_t* __base_ptr) noexcept
      {
        auto* __self = static_cast<__spawn_future_state*>(__base_ptr);

        // Consider: it'd be nice to eagerly destruct __op_ here; to do that,
        //           we'd need to store it in an anonymous union, use a
        //           scope-guard in the constructor to ensure it gets destructed
        //           in the event that try_associate() throws, and manually
        //           destroy it here *before* updating __registered_receiver_.
        //           I'm not sure it would be to spec to do that, though.

        // We need acquire-release semantics here to ensure correct
        // synchronization whether we arrived before or after the consumer. In
        // the case we finish first, we need to store-release so the consumer
        // can see what we've written; in the case we finish second, we need to
        // load-acquire so we can see what the consumer has written.
        void* __sentinel = __self->__registered_receiver_.exchange(__self,
                                                                   __std::memory_order_acq_rel);

        if (__sentinel == nullptr)
        {  // NOLINT(bugprone-branch-clone)
          // The producer side has completed first and we've updated
          // __registered_receiver_ with (__self) to mark things as such; the
          // consumer side is responsible for all further actions.
          return;
        }
        else if (__sentinel == __self)
        {
          // There are two possible histories here; the consumer side either
          // 1. abandoned the operation without ever starting, or
          // 2. was started but received a stop request and successfully
          //    cancelled before we could produce our value.
          //
          // In either case, the producer is "too late" and there's nothing to
          // do but clean up.
          __self->__destroy();
        }
        else if (__sentinel == (__self + 1))
        {
          // The consumer side has been started and a stop request was received
          // before __consume could be invoked; the producer has also completed
          // before __consume could be invoked and we've left (__self) in place
          // of (__self + 1) so, when __consume gets around to observing
          // __registered_receiver_, it'll see that the producer has finished
          // and complete the receiver with the value we produced. This state is
          // similar to the producer having finished first; by overwriting
          // __registered_receiver_ with (__self), we've erased the fact that
          // the stop request happened to come in before we did.
          return;
        }
        else
        {
          // The producer finished after the consumer registered a receiver for
          // us to complete. There may be an incoming or outstanding stop
          // request that causes __try_start to race with us but, if so, we
          // don't need to worry about it--invoking __callback_ like __self will
          // eagerly destroy the stop callback, which will either prevent
          // __try_cancel from being invoked, or will block until it returns. In
          // either case, our call to __callback_ has "won" and __try_cancel
          // will no-op.
          __self->__callback_(__self, __sentinel);

          // Having completed the receiver, we are responsible for cleaning up
          // the allocated state.
          __self->__destroy();
        }
      }

      static void __do_try_cancel(__try_cancelable* __base_ptr) noexcept
      {
        auto* __self = static_cast<__spawn_future_state*>(__base_ptr);
        __self->__lifetime_refs_.fetch_add(1, __std::memory_order_relaxed);
        __scope_guard __keep_alive{[__self]() noexcept { __self->__destroy(); }};

        // Consider: there's a sense in which we only need to invoke
        //           request_stop if we've arrived here before the producer has
        //           invoked __complete so I wonder whether it's possible to
        //           avoid invoking request_stop when it's unnecessary. It might
        //           be.
        //
        //           We *must* invoke request_stop before returning from the
        //           function if our CAS succeeds (because we arrived before
        //           either __complete or __consume), or if the CAS fails and
        //           reports that the consumer finished first and the later
        //           exchange observes that the producer still hasn't finished.
        //
        //           The most obvious risk to deferring a call to request_stop
        //           is that the stop source might be destroyed before our
        //           invocation. There's also a risk that we get our memory
        //           ordering wrong; I've learned through analyzing TSAN
        //           failures that request_stop constitutes a store-release that
        //           must be load-acquired before the destructor runs so we need
        //           to be careful about synchronizing with the final owner of
        //           this object.
        //
        //           It might be safe to invoke request_stop before the early
        //           return when the CAS succeeds and between a failed CAS and
        //           the later exchange. In the first case (after a successful
        //           CAS), the final owner of the object will be the slower of
        //           the producer or consumer, which will complete the receiver
        //           before destroying the operation. Completing the receiver
        //           will entail destroying the stop callback that has invoked
        //           us, which will synchronize with us. In the second case
        //           (after a failed CAS and before the subsequent exchange), we
        //           know that the consumer has already finished and it's the
        //           producer that will destroy the operation. We'll synchronize
        //           with the producer either by invoking a store-release before
        //           completing the receiver, or the producer will complete the
        //           receiver and destroy the stop callback.
        //
        //           Upon further reflection, the above analysis is flawed:
        //           invoking request_stop after a successful CAS would lead to
        //           data races when the consumer successfully abandons the
        //           operation (i.e. it observes the (__self + 1) value and
        //           successfully replaces it with (__self) before completing
        //           the receiver with set_stopped). In that scenario, the
        //           consumer thread would be responsible for destroying the
        //           stop callback, not the producer thread, and there would be
        //           no other store-release to publish the writes from
        //           request_stop to the producer thread before it runs the
        //           operation's destructor.
        //
        //           Perhaps we can salvage the effort by deferring the
        //           request_stop to __complete. When our CAS succeeds, we know
        //           that we've run before either of the producer or consumer,
        //           which means a call to __consume is still in the future. If
        //           that call observes (__self + 1) then we know that both
        //           __try_cancel and __consume have run before __complete, and
        //           the consumer is going to try to abandon the producer's
        //           work. It would be sensible for the consumer to issue the
        //           stop request before it performs the exchange(__self,
        //           acq_rel) that is its attempt to so signal and the
        //           store-release entailed by that exchange would synchronize
        //           with the producer as required.

        // It feels wasteful to do this when we might not need to but, once we
        // update __registered_receiver_ to (__self + 1), there's a chance the
        // current object will be destroyed so it's not safe to defer this.
        //
        // This operation constitutes a write that must be published to
        // whichever thread invokes __destroy.
        __self->__stop_source_.request_stop();

        // If neither __complete nor __consume has been invoked then mark us as
        // having stop requested. This only succeeds if stop is requested very
        // early in the process so it's quite unlikely.
        void* __sentinel = nullptr;
        if (__self->__registered_receiver_.compare_exchange_strong(
              __sentinel,
              __self + 1,
              // We need to store-release on success so that whichever of the
              // consumer or producer ends up invoking __destroy sees the write
              // we performed in request_stop(); we need load-acquire on failure
              // so we can safely read the value of __callback_ that may have
              // been written by the consumer.
              __std::memory_order_acq_rel,
              __std::memory_order_acquire))
        {
          // We succeeded, meaning that __registered_receiver_ was nullptr on
          // entry, which signals that __try_cancel ran before either of
          // __consume or __complete. Leaving (__self + 1) as the sentinel will
          // allow the two forthcoming functions to negotiate how to complete
          // the overall operation.
          return;
        }

        if (__sentinel == __self)
        {
          // __complete has already finished and left a value behind; we should
          // let __consume consume it.
          //
          // We would normally need to perform a store-release here to ensure
          // the consumer sees the write we performed by invoking request_stop,
          // but we're running inside a stop callback that the consumer will
          // destroy before destroying this object and destroying a stop
          // callback is a synchronizing operation so we're good.
          return;
        }

        // __consume has registered a receiver and __sentinel is its address;
        // the producer may invoke __complete at any moment, which would
        // ordinarily risk destroying the current object out from under us but,
        // because we're running in a stop callback, the completion path will
        // block until we're done before doing that so we're still safe.
        //
        // Do two things:
        // 1. store a copy of __callback_ on the stack so we can use it after
        //    the operation is destroyed, and
        // 2. try to mark the operation as abandoned so that the producer can
        //    take clean-up responsibility.

        auto const __rcvr = __sentinel;
        auto       __cb   = __self->__callback_;

        // We have already synchronized with the consumer by performing a
        // load-acquire above (and we know it was the *consumer* we synchronized
        // with because __sentinel contains the address of the receiver it
        // registered), but we haven't yet synchronized with the producer.
        //
        // There are two possible futures here:
        // 1. we mark the operation as abandoned before the producer finishes,
        //    or
        // 2. the producer finishes before we can abandon the operation.
        //
        // In the first case, we can synchronize with the producer by performing
        // a store-release on __registered_receiver_; when the producer
        // completes, it will load-acquire that value and clean up.
        //
        // In the second case, the producer will complete the registered
        // receiver, which will have the side effect of destroying the stop
        // callback that we're running inside, which is a synchronization point
        // with us.
        //
        // So, we store-release here in case we're in case 1.
        __sentinel = __self->__registered_receiver_.exchange(__self, __std::memory_order_release);

        if (__sentinel == __rcvr)
        {
          // __registered_receiver_ still contained the value we observed during
          // the CAS, which means the producer still hadn't updated it to
          // contain (__self). This means we succeeded in marking the operation
          // as abandoned and the producer will destroy it when it completes
          // (which could happen at any moment); we need to complete the
          // consumer with set_stopped. We invoke __cb (the copy of __callback_
          // that we put on the stack) with a null self-pointer to signal that
          // it ought to invoke set_stopped(std::move(*__rcvr)) without touching
          // the operation.
          __cb(nullptr, __rcvr);
        }
        else
        {
          STDEXEC_ASSERT(__sentinel == __self);
          // The producer beat us to the punch; it's busy trying to complete and
          // is about to destroy the operation. Bail out.
        }
      }
    };

    // The key of the spawned operation's results, which the spawned state delivers when the
    // operation completes, or when the future's operation starts if it has already completed
    struct __spawned
    {};

    // The spawned operation's results, as the future's operation receives them. They are
    // delivered on whatever thread completes the spawned operation, so nothing is known about
    // where.
    template <class _Completions>
    struct __results_sender
    {
      using sender_concept        = sender_tag;
      using completion_signatures = _Completions;
    };

    template <class _Sender, class _Receiver>
    struct __future_operation;

    // The future (the sender that spawn_future returns): when its operation starts, it
    // registers a stop callback that tries to cancel the spawned operation, and then waits for
    // the spawned operation's results (with the key __spawned), which it sends.
    struct __future_algo : __facade::__defaults
    {
      // (The receiver's stop token decides whether starting can throw.)
      template <class _Sender>
      static constexpr bool __depends_on_env = true;

      // __data_of<_Sender> is a unique_ptr specialization
      template <class _Sender>
      using __spawn_future_state_t = __decay_t<__facade::__data_of_t<_Sender>>::element_type;

      template <class _Sender, class... _Env>
      STDEXEC_ATTRIBUTE(always_inline)
      static constexpr auto __nested_sender(__spawned, _Sender const &, _Env const &...) noexcept
        -> __mtype<
          __results_sender<typename __spawn_future_state_t<_Sender>::__results_completions_t>>
      {
        return {};
      }

      template <class _Sender, class _Receiver>
      using __state_type = __future_operation<__decay_t<_Sender>, _Receiver>;

      // (Once the operation waits for the results, they can be sent at any time, so the
      // path that waits does not touch the state again.)
      template <class _State, class _Children>
      static constexpr auto __start(_State& __state, _Children&) noexcept
      {
        using __waits_t = __facade::__effects<__facade::__starts<__spawned>>;
        if constexpr (noexcept(__state.__run()))
        {
          __state.__run();
          return __waits_t();
        }
        else
        {
          using __result_t =
            __facade::__union_t<__waits_t, __facade::__effects<set_error_t(std::exception_ptr)>>;
          STDEXEC_TRY
          {
            __state.__run();
            return __result_t(__waits_t());
          }
          STDEXEC_CATCH_ALL
          {
            return __result_t(
              __facade::__send(__state.__rcvr_, set_error_t(), std::current_exception()));
          }
        }
      }

      template <class _State, class _Tag, class... _Args>
      static constexpr auto
      __complete(__spawned, _State& __state, _Tag __tag, _Args&&... __args) noexcept
      {
        __state.__destroy_callback();
        return __facade::__send(__state.__rcvr_, __tag, static_cast<_Args&&>(__args)...);
      }
    };

    template <class _Sender>
    struct __future_operation_base
    {
      // __data_of<_Sender> is a unique_ptr specialization
      using __unique_ptr_t = __data_of<std::remove_cvref_t<_Sender>>;

      explicit __future_operation_base(__unique_ptr_t&& __future) noexcept
        : __future_(std::move(__future))
      {}

     protected:
      __unique_ptr_t __future_;
    };

    template <class _Sender, class _Receiver>
    struct __future_operation : __future_operation_base<_Sender>
    {
      using __base = __future_operation_base<_Sender>;

      template <class _CvSender>
      explicit __future_operation(_CvSender&& __sndr, _Receiver&& __rcvr) noexcept
        : __future_operation(std::move(__facade::__get_data(__sndr)),
                             static_cast<_Receiver&&>(__rcvr))
      {}

      __future_operation(__base::__unique_ptr_t&& __future, _Receiver&& __rcvr) noexcept
        : __future_operation_base<_Sender>(std::move(__future))
        , __rcvr_(std::move(__rcvr))
      {}

      ~__future_operation() {}

      void __run() noexcept(__stop_callback_is_nothrow_constructible<env_of_t<_Receiver>>)
      {
        // this might throw
        std::construct_at(&__callback_,
                          STDEXEC::get_stop_token(STDEXEC::get_env(__rcvr_)),
                          __future_stop_callback{this->__future_.get()});

        // this is no-throw
        this->__future_.release()->__consume(__inner_rcvr_);
      }

      // The receiver contract is completed in __future_algo::__complete, which destroys
      // __callback_ first.
      void __destroy_callback() noexcept
      {
        std::destroy_at(std::addressof(__callback_));
      }

      _Receiver __rcvr_;

     private:
      struct __receiver
      {
        using receiver_concept = STDEXEC::receiver_tag;

        template <class... _Ts>
        void set_value(_Ts&&... __ts) && noexcept
        {
          (void) __future_algo::__complete(__spawned(),
                                           *__op_,
                                           STDEXEC::set_value,
                                           static_cast<_Ts&&>(__ts)...);
        }

        template <class _E>
        void set_error(_E&& __e) && noexcept
        {
          (void) __future_algo::__complete(__spawned(),
                                           *__op_,
                                           STDEXEC::set_error,
                                           static_cast<_E&&>(__e));
        }

        void set_stopped() && noexcept
        {
          (void) __future_algo::__complete(__spawned(), *__op_, STDEXEC::set_stopped);
        }

        __future_operation* __op_;
      };

      __receiver __inner_rcvr_{this};
      // __callback_ is left unconstructed until __run() is called; if the
      // constructor invocation throws then __callback_ is never constructed or
      // destructed at all, otherwise, its destructor is invoked when the
      // receiver contract is completed (see __destroy_callback).
      union
      {
        stop_callback_for_t<stop_token_of_t<env_of_t<_Receiver>>, __future_stop_callback>
          __callback_;
      };
    };
  }  // namespace __spawn_future

  STDEXEC_MODULE_EXPORT
  struct spawn_future_t;

  template <class _Data>
  struct __spawn_future_sender : __facade::__sender<spawn_future_t, _Data>
  {};

  template <class _Data>
  STDEXEC_HOST_DEVICE_DEDUCTION_GUIDE
    __spawn_future_sender(spawn_future_t, _Data) -> __spawn_future_sender<_Data>;

  //! @brief A sender consumer that eagerly starts a sender into an async
  //!        scope *and* returns a sender that completes when the spawned
  //!        work completes.
  //!
  //! @c spawn_future combines @ref spawn_t's "fire and forget into a scope"
  //! semantics with an *observation channel*. Where @c spawn returns @c void
  //! and discards the result of the spawned sender, @c spawn_future returns a
  //! sender that, when connected and started, delivers whatever completion the
  //! spawned operation produced — value, error, or stopped.
  //!
  //! Like @c spawn, @c spawn_future eagerly starts the input sender at the
  //! moment it is called. The returned sender is *not* a re-runnable handle to
  //! that work; it is a one-shot observer of the already-running operation. If
  //! the scope refuses to associate the operation (because it has already begun
  //! shutting down, for example), the returned sender completes via
  //! @c set_stopped without ever running the input sender.
  //!
  //! See [exec.spawn.future] in the C++26 working draft for the normative
  //! specification.
  //!
  //! @code{.cpp}
  //! exec::async_scope scope;
  //!
  //! auto future = stdexec::spawn_future(
  //!   stdexec::just(42) | stdexec::then([](int x) { return x * 2; }),
  //!   scope.get_token());
  //!
  //! // Do something else in parallel ...
  //!
  //! auto [v] = stdexec::sync_wait(std::move(future)).value();
  //! // v == 84; the spawned work was running while we did other things.
  //!
  //! stdexec::sync_wait(scope.join());
  //! @endcode
  //!
  //! **Eager vs. lazy.**
  //!
  //! Unlike most senders (which are *lazy* — they do nothing until connected
  //! and started), the work that @c spawn_future observes is *eager*: it starts
  //! at the call to @c spawn_future, not at @c start of the returned sender.
  //! Connecting and starting the returned sender is what you do to *observe*
  //! the result; it does not control when the work runs. This makes @c
  //! spawn_future the natural way to fan out concurrent work and later collect
  //! each result individually.
  //!
  //! **Why a scope?**
  //!
  //! As with @c spawn, the scope is the owner of lifetime for the spawned
  //! operation. Without one, eager start would have no defensible cleanup story
  //! at program shutdown. If you want to observe a result and don't have a
  //! scope, you almost always want
  //! @c sync_wait or a coroutine `co_await` over the original sender
  //! instead — both are lazy.
  //!
  //! @see stdexec::spawn          — like @c spawn_future but discards the
  //!                                result
  //! @see exec::start_detached    — scope-less fire-and-forget (extension)
  //! @see stdexec::sync_wait      — top-level synchronous wait that returns the
  //!                                result
  //! @see stdexec::when_all       — combine multiple senders concurrently
  //!                                (lazy)
  STDEXEC_MODULE_EXPORT
  struct spawn_future_t
  {
    //! @brief Spawn @c __sndr into the scope identified by @c __tkn,
    //!        eagerly start it, and return a sender that completes when
    //!        the spawned operation completes.
    //!
    //! Equivalent to `spawn_future(__sndr, __tkn, env<>{})`.
    //!
    //! @tparam _Sender A type satisfying @c stdexec::sender.
    //! @tparam _Token  A type satisfying @c stdexec::scope_token.
    //!
    //! @param __sndr   The sender to launch. Eagerly started.
    //! @param __tkn    The scope token identifying the owning scope.
    //!
    //! @returns A sender that, when connected and started, completes with
    //!          the result of the eagerly-started @c __sndr (value, error,
    //!          or stopped), or with @c set_stopped if association with
    //!          the scope failed.
    template <sender _Sender, scope_token _Token>
    auto operator()(_Sender&& __sndr, _Token __tkn) const -> __well_formed_sender auto
    {
      return (*this)(static_cast<_Sender&&>(__sndr), static_cast<_Token&&>(__tkn), env<>{});
    }

    //! @brief Spawn @c __sndr into the scope identified by @c __tkn,
    //!        using the allocator queried from @c __env, and return a
    //!        sender that observes its completion.
    //!
    //! @tparam _Sender A type satisfying @c stdexec::sender.
    //! @tparam _Token  A type satisfying @c stdexec::scope_token.
    //! @tparam _Env    An environment type; queried for an allocator.
    //!
    //! @param __sndr   The sender to launch.
    //! @param __tkn    The scope token identifying the owning scope.
    //! @param __env    Environment used both for allocator lookup and as
    //!                 the spawned operation's receiver environment.
    //!
    //! @returns A sender observing the spawned operation's completion
    //!          (or @c set_stopped if scope-association failed).
    template <sender _Sender, scope_token _Token, class _Env>
    auto operator()(_Sender&& __sndr, _Token __tkn, _Env&& __env) const -> __well_formed_sender auto
    {
      return __impl(__tkn.wrap(static_cast<_Sender&&>(__sndr)),
                    static_cast<_Token&&>(__tkn),
                    static_cast<_Env&&>(__env));
    }

   private:
    template <sender _Sender, scope_token _Token, class _Env>
    auto __impl(_Sender&& __sndr, _Token __tkn, _Env&& __env) const
    {
      using __senv_t = decltype(__spawn_common::__choose_senv(__env, STDEXEC::get_env(__sndr)));

      if constexpr (!sender_in<_Sender, __senv_t>)
      {
        __diagnose_sender_concept_failure<_Sender, __senv_t>();
        // dummy return value to silence follow-on errors
        return STDEXEC::just();
      }
      else
      {
        using __alloc_t = decltype(__spawn_common::__choose_alloc(__env, STDEXEC::get_env(__sndr)));
        using __spawn_future_state_t =
          __spawn_future::__spawn_future_state<__alloc_t, _Token, _Sender, __senv_t>;

        using __traits =
          std::allocator_traits<__alloc_t>::template rebind_traits<__spawn_future_state_t>;
        typename __traits::allocator_type __alloc(
          __spawn_common::__choose_alloc(__env, STDEXEC::get_env(__sndr)));

        auto* __op = __traits::allocate(__alloc, 1);

        __scope_guard __guard{[&]() noexcept { __traits::deallocate(__alloc, __op, 1); }};

        __traits::construct(__alloc,
                            __op,
                            __alloc,
                            static_cast<_Sender&&>(__sndr),
                            static_cast<_Token&&>(__tkn),
                            __spawn_common::__choose_senv(__env, STDEXEC::get_env(__sndr)));

        __guard.__dismiss();

        struct __abandoner
        {
          void operator()(__spawn_future_state_t* __p) const noexcept
          {
            __p->__abandon();
          }
        };

        return __spawn_future_sender{spawn_future_t(),
                                     std::unique_ptr<__spawn_future_state_t, __abandoner>(__op)};
      }
    }
  };

  //! @brief The customization point object for the @c spawn_future sender
  //! consumer.
  //!
  //! @c spawn_future is an instance of @c spawn_future_t. See
  //! @ref spawn_future_t for the full description, the eager-start
  //! semantics, and a usage example.
  //!
  //! @hideinitializer
  STDEXEC_MODULE_EXPORT
  STDEXEC_GLOBAL_CONSTANT spawn_future_t spawn_future{};

  template <>
  struct __facade::__algorithm<spawn_future_t> : __spawn_future::__future_algo
  {};
}  // namespace STDEXEC

#  include "__epilogue.hpp"
#endif  // !STDEXEC_USE_MODULES() || defined(STDEXEC_IN_MODULE_PURVIEW)
