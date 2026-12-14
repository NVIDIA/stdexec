/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Robert Leahy. All rights reserved.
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

#pragma once

#include "../stdexec/__detail/__atomic.hpp"
#include "../stdexec/__detail/__manual_lifetime.hpp"
#include "../stdexec/__detail/__sender_facade.hpp"
#include "../stdexec/execution.hpp"

#include "storage_for_completion_signatures.hpp"

#include <cstdint>
#include <type_traits>
#include <utility>

#include "../stdexec/__detail/__prologue.hpp"

namespace experimental::execution
{
  struct stopped_by_t;

  namespace detail::stopped_by
  {
    using namespace ::STDEXEC;

    struct STOP_FACTORY_MUST_BE_NOTHROW_INVOCABLE;
    struct STOP_FACTORY_MUST_RETURN_A_SENDER;
    struct STOP_SENDER_MUST_BE_NOTHROW_CONNECTABLE;
    struct STOP_SENDER_MUST_SEND_EXACTLY_A_NULLARY_VALUE;
    struct CLASSIFIER_MUST_BE_NOTHROW_INVOCABLE_FOR_EACH_COMPLETION;

    struct algo;

    struct no_classifier
    {};

    // The data of a stopped_by sender. (Its members are not
    // [[no_unique_address]]: Clang 16 crashes generating the code that
    // aggregate-initializes it.)
    template <class Factory, class Classifier>
    struct data
    {
      using factory_t    = Factory;
      using classifier_t = Classifier;

      Factory    factory_;
      Classifier classifier_;
    };

    // The keys of the nested operations: a stop request from the receiver,
    // and the operation of the sender that the stop factory returns for it
    struct stop_request
    {};

    struct stop_op
    {};

    // A sender known only by its completion, which says nothing about where
    // it completes. A stop request arrives on whatever thread requests stop.
    // Without an environment, the stop operation is not known either.
    struct opaque_sender
    {
      using sender_concept        = sender_tag;
      using completion_signatures = ::STDEXEC::completion_signatures<set_value_t()>;
    };

    // Can stop be requested of an operation whose receiver is Receiver?
    // Without an environment, the walk assumes so, so that the completions
    // that the sender declares then are those of any environment.
    template <class Receiver>
    inline constexpr bool stoppable_v = !unstoppable_token<stop_token_of_t<env_of_t<Receiver>>>;

    template <>
    inline constexpr bool stoppable_v<__facade::__no_env_receiver> = true;

    // The classifier says that a completion is to be sent as set_stopped_t().
    template <class Classifier, class Tag, class... Args>
    concept classifies = ::STDEXEC::__nothrow_invocable_r<bool,
                                                          Classifier,
                                                          Tag,
                                                          std::remove_reference_t<Args> const &...>;

    // The completions that the operation stores: the child's, and
    // set_stopped_t() if there is a classifier
    template <class Classifier, class Completions>
    using stored_sigs_t = ::STDEXEC::__if_c<
      __same_as<Classifier, no_classifier>,
      Completions,
      __concat_completion_signatures_t<Completions, completion_signatures<set_stopped_t()>>>;

    // (If the child does not type-check, the walk reports why. The state must
    // still be well-formed for it to get that far.)
    template <class Completions>
    using storage_t = experimental::execution::storage_for_completion_signatures<
      ::STDEXEC::__if_c<__valid_completion_signatures<Completions>,
                        Completions,
                        completion_signatures<>>>;

    template <class Sender, class Receiver>
    using child_rcvr_t = __facade::__receiver_t<algo, __facade::__child<0>, void, Sender, Receiver>;

    // The operation of the stopped_by sender's child, as the stop factory
    // sees it in a walk. (It is connected to an archetype receiver.)
    template <class Sender, class Env>
    using walk_child_op_t = connect_result_t<__facade::__nth_child_of_t<Sender, 0>,
                                             child_rcvr_t<Sender, __receiver_archetype<Env>>>;

    template <class Sender>
    using factory_of_t = __decay_t<__facade::__data_of_t<Sender>>::factory_t;

    template <class Sender, class Env>
    using stop_sender_t = __invoke_result_t<factory_of_t<Sender>, walk_child_op_t<Sender, Env>&>;

    // The stop callback, which passes the request to the algorithm
    template <class State>
    struct on_stop
    {
      void operator()() noexcept
      {
        (void) State::algo_t::__complete(stop_request(), *state_, set_value_t());
      }

      State* state_;
    };

    // The state of an operation whose receiver cannot be asked to stop: it
    // only runs the child. (The child is connected here, as it is in the
    // other state, below.)
    template <class Sender, class Receiver>
    struct transparent_state
    {
      static constexpr bool stoppable = false;

      using child_t = __facade::__nth_child_of_t<Sender, 0>;
      using child_rcvr_t =
        __facade::__receiver_t<algo, __facade::__child<0>, transparent_state, Sender, Receiver>;
      using child_op_t = __facade::__state_op_t<Receiver, connect_result_t, child_t, child_rcvr_t>;

      static constexpr bool nothrow_v = __nothrow_connectable<child_t, child_rcvr_t>;

      constexpr explicit transparent_state(Sender&& sndr, Receiver&& rcvr) noexcept(nothrow_v)
        : __rcvr_(static_cast<Receiver&&>(rcvr))
        , child_op_(transparent_state::connect_child(static_cast<Sender&&>(sndr), this))
      {}

      STDEXEC_IMMOVABLE(transparent_state);

      Receiver   __rcvr_;
      child_op_t child_op_;

     private:
      static constexpr auto
      connect_child(Sender&& sndr, transparent_state* self) noexcept(nothrow_v) -> child_op_t
      {
        if constexpr (__facade::__walking_receiver<Receiver>)
          return {};
        else
          return ::STDEXEC::connect(__facade::__get_child<0>(static_cast<Sender&&>(sndr)),
                                    child_rcvr_t{self});
      }
    };

    // The state of an operation whose receiver can be asked to stop. It counts
    // the participants that can complete the operation: start, the child, and
    // the stop operation while it runs. The last of them to finish sends the
    // child's stored completion. (When nothing else is running, the child sends
    // its completion without storing it.)
    template <class Sender, class Receiver>
    struct state
    {
      static constexpr bool stoppable = true;
      static constexpr bool walking   = __facade::__walking_receiver<Receiver>;
      static constexpr bool no_env    = __same_as<Receiver, __facade::__no_env_receiver>;

      using algo_t       = algo;
      using data_t       = __decay_t<__facade::__data_of_t<Sender>>;
      using factory_t    = data_t::factory_t;
      using classifier_t = data_t::classifier_t;
      using child_t      = __facade::__nth_child_of_t<Sender, 0>;
      using child_rcvr_t =
        __facade::__receiver_t<algo, __facade::__child<0>, state, Sender, Receiver>;
      using stop_rcvr_t = __facade::__receiver_t<algo, stop_op, state, Sender, Receiver>;
      using child_op_t  = __facade::__state_op_t<Receiver, connect_result_t, child_t, child_rcvr_t>;

      // (Named lazily, so that a walk does not name the operations.)
      struct stop_op_lazy
      {
        using __t =
          connect_result_t<__invoke_result_t<factory_t, connect_result_t<child_t, child_rcvr_t>&>,
                           stop_rcvr_t>;
      };

      using stop_op_t = __facade::__lazy_state_ops_t<Receiver, stop_op_lazy, __facade::__walk_op>;
      using stored_sigs_t = detail::stopped_by::stored_sigs_t<
        classifier_t,
        __facade::__completions_of_t<algo, __facade::__child<0>, Sender, Receiver>>;
      using storage_t  = detail::stopped_by::storage_t<stored_sigs_t>;
      using callback_t = stop_callback_for_t<stop_token_of_t<env_of_t<Receiver>>, on_stop<state>>;

      static constexpr bool nothrow_v = __nothrow_decay_copyable<__facade::__data_of_t<Sender>>
                                     && __nothrow_connectable<child_t, child_rcvr_t>;

      constexpr explicit state(Sender&& sndr, Receiver&& rcvr) noexcept(nothrow_v)
        : __rcvr_(static_cast<Receiver&&>(rcvr))
        , factory_(__facade::__get_data(static_cast<Sender&&>(sndr)).factory_)
        , classifier_(__facade::__get_data(static_cast<Sender&&>(sndr)).classifier_)
        , child_op_(state::connect_child(static_cast<Sender&&>(sndr), this))
      {}

      STDEXEC_IMMOVABLE(state);

      void register_callback() noexcept
      {
        callback_.__construct(::STDEXEC::get_stop_token(::STDEXEC::get_env(__rcvr_)),
                              on_stop<state>{this});
        has_callback_ = true;
      }

      void deregister_callback() noexcept
      {
        callback_.__destroy();
        has_callback_ = false;
      }

      // Each participant publishes its work when it drops its reference, and
      // the last one acquires what the others published. (Not with a fence:
      // GCC's -fsanitize=thread does not support them.)
      auto release_ref() noexcept -> bool
      {
        return outstanding_.fetch_sub(1, __std::memory_order_acq_rel) == 1;
      }

      Receiver                      __rcvr_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      factory_t                     factory_;
      STDEXEC_IMMOVABLE_NO_UNIQUE_ADDRESS
      classifier_t                  classifier_;
      __manual_lifetime<stop_op_t>  stop_op_;
      storage_t                     storage_;
      __manual_lifetime<callback_t> callback_;
      child_op_t                    child_op_;
      // One reference for start, and one for the child. A stop request adds a
      // third for the stop operation, while it runs. (The byte-sized counter
      // and flag go last, where a compact child operation leaves room.)
      __std::atomic<std::uint8_t> outstanding_{2};
      // Whether callback_ holds a stop callback. Only the participant that
      // holds the last reference reads it.
      bool has_callback_{false};

     private:
      static constexpr auto connect_child(Sender&& sndr, state* self)
        noexcept(__nothrow_connectable<child_t, child_rcvr_t>) -> child_op_t
      {
        if constexpr (walking)
          return {};
        else
          return ::STDEXEC::connect(__facade::__get_child<0>(static_cast<Sender&&>(sndr)),
                                    child_rcvr_t{self});
      }
    };

    // stopped_by(sndr, factory[, classifier]): runs sndr. If the receiver
    // asks the operation to stop, the factory is called with sndr's operation,
    // and the sender it returns is connected and started: its job is to make
    // sndr's operation stop. The operation completes with sndr's completion
    // once both have finished. If there is a classifier, a completion for
    // which it returns true is sent as set_stopped_t(). If the receiver cannot
    // be asked to stop, stopped_by(sndr, ...) is sndr.
    struct algo : __facade::__defaults
    {
      // The child is connected with the state, so that the stop factory can be
      // given its operation.
      static constexpr bool __connects_children = false;

      // (See __facade::__state_type_t.)
      template <class Sender, class Receiver>
      using __state_type = ::STDEXEC::__if_c<stoppable_v<Receiver>,
                                             state<Sender, Receiver>,
                                             transparent_state<Sender, Receiver>>;

      // The stop request and the stop operation are known only by their
      // types: the request arrives from the stop callback, and the factory
      // makes the stop sender at run time.
      template <class Sender, class... Env>
      static constexpr auto __nested_sender(stop_request, Sender const &, Env const &...) noexcept
        -> __mtype<opaque_sender>
      {
        return {};
      }

      template <class Sender>
      static constexpr auto
      __nested_sender(stop_op, Sender const &) noexcept -> __mtype<opaque_sender>
      {
        return {};
      }

      template <class Sender, class Env>
      static constexpr auto __nested_sender(stop_op, Sender const &, Env const &) noexcept
        -> __mtype<stop_sender_t<Sender, Env>>
      {
        return {};
      }

      template <class State, class Children>
      static constexpr auto __start(State& state, Children&) noexcept
      {
        using child_key_t = __facade::__child<0>;
        if constexpr (!State::stoppable)
        {
          return __facade::__start_nested<child_key_t>(state.child_op_);
        }
        else if constexpr (!detail::storage_for_completion_signatures::unique_normalization<
                             typename State::stored_sigs_t>)
        {
          return __facade::__type_error(
            __mexception<_WHAT_(AMBIGUOUS_NORMALIZED_COMPLETION_SIGNATURES),
                         _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                         _WITH_COMPLETION_SIGNATURES_(typename State::stored_sigs_t)>());
        }
        else if constexpr (!detail::storage_for_completion_signatures::persistable<
                             typename State::stored_sigs_t>)
        {
          return __facade::__type_error(
            __mexception<_WHAT_(NON_PERSISTABLE_COMPLETION_SIGNATURE),
                         _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                         _WITH_COMPLETION_SIGNATURES_(typename State::stored_sigs_t)>());
        }
        else
        {
          // The child is started before the stop callback is registered, so
          // that the stop factory is never given an operation that has not
          // started. The callback can run at once, if stop has been requested.
          using result_t = __facade::__union_t<
            __facade::__effects<__facade::__starts<child_key_t>, __facade::__starts<stop_request>>,
            decltype(algo::complete_stored(state))>;
          result_t result = __facade::__start_nested<child_key_t>(state.child_op_);
          state.register_callback();
          if (state.release_ref()) [[unlikely]]
          {
            result = algo::complete_stored(state);
          }
          return result;
        }
      }

      // A completion of the child
      template <class State, class Tag, class... Args>
      static constexpr auto
      __complete(__facade::__child<0>, State& state, Tag tag, Args&&... args) noexcept
      {
        if constexpr (!State::stoppable)
        {
          return __facade::__send(state.__rcvr_, tag, static_cast<Args&&>(args)...);
        }
        else
        {
          using classifier_t = State::classifier_t;
          using stored_t     = decltype(algo::complete_stored(state));
          using result_t     = __facade::__union_t<__facade::__effects<Tag(Args...)>, stored_t>;
          constexpr bool classify = !__same_as<classifier_t, no_classifier>
                                 && !__same_as<Tag, set_stopped_t>;

          // (Without an environment, the classifier is not checked.)
          if constexpr (classify && !State::no_env && !classifies<classifier_t, Tag, Args...>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(CLASSIFIER_MUST_BE_NOTHROW_INVOCABLE_FOR_EACH_COMPLETION),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_FUNCTION_(classifier_t),
                           _WITH_ARGUMENTS_(Tag, std::remove_reference_t<Args> const &...)>());
          }
          else if constexpr (State::walking)
          {
            return result_t();
          }
          else
          {
            if constexpr (classify)
            {
              if (static_cast<bool>(__invoke(static_cast<classifier_t&&>(state.classifier_),
                                             Tag(),
                                             std::as_const(args)...)))
              {
                state.storage_.arrive(set_stopped);
                return result_t(algo::release(state));
              }
            }

            // Usually, no stop has been requested. Then the stop callback is
            // retired, and, if it did not race with this, the completion is
            // sent without being stored.
            if (state.outstanding_.load(__std::memory_order_acquire) == 1) [[likely]]
            {
              state.deregister_callback();
              if (state.outstanding_.load(__std::memory_order_acquire) == 1) [[likely]]
              {
                return result_t(__facade::__send(state.__rcvr_, tag, static_cast<Args&&>(args)...));
              }
            }

            state.storage_.arrive(tag, static_cast<Args&&>(args)...);
            return result_t(algo::release(state));
          }
        }
      }

      // The receiver asked the operation to stop (see on_stop). Unless the
      // completion has been claimed, the stop factory is called with the
      // child's operation, and the sender it returns is started.
      template <class State>
      static constexpr auto __complete(stop_request, State& state, set_value_t) noexcept
      {
        using started_t = __facade::__effects<__facade::__starts<stop_op>>;
        using factory_t = State::factory_t;
        if constexpr (State::no_env)
        {
          // Without an environment, the stop factory is not checked, and its
          // sender is not known (see __nested_sender).
          return started_t();
        }
        else if constexpr (State::walking)
        {
          using child_op_t =
            connect_result_t<typename State::child_t, typename State::child_rcvr_t>;
          using stop_rcvr_t = State::stop_rcvr_t;
          if constexpr (!__nothrow_invocable<factory_t, child_op_t&>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(STOP_FACTORY_MUST_BE_NOTHROW_INVOCABLE),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_FUNCTION_(factory_t),
                           _WITH_ARGUMENTS_(child_op_t&)>());
          }
          else if constexpr (!sender_in<__invoke_result_t<factory_t, child_op_t&>,
                                        env_of_t<stop_rcvr_t>>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(STOP_FACTORY_MUST_RETURN_A_SENDER),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_FUNCTION_(factory_t),
                           _WITH_TYPE_<__invoke_result_t<factory_t, child_op_t&>>>());
          }
          else if constexpr (!__nothrow_connectable<__invoke_result_t<factory_t, child_op_t&>,
                                                    stop_rcvr_t>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(STOP_SENDER_MUST_BE_NOTHROW_CONNECTABLE),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_SENDER_(__invoke_result_t<factory_t, child_op_t&>)>());
          }
          else if constexpr (!__same_as<
                               completion_signatures_of_t<__invoke_result_t<factory_t, child_op_t&>,
                                                          env_of_t<stop_rcvr_t>>,
                               completion_signatures<set_value_t()>>)
          {
            return __facade::__type_error(
              __mexception<_WHAT_(STOP_SENDER_MUST_SEND_EXACTLY_A_NULLARY_VALUE),
                           _WHERE_(_IN_ALGORITHM_, stopped_by_t),
                           _WITH_SENDER_(__invoke_result_t<factory_t, child_op_t&>)>());
          }
          else
          {
            return started_t();
          }
        }
        else
        {
          // If no participant is left, the completion has been claimed.
          // Destroying the callback synchronizes with this call, so it is
          // enough to return.
          return __facade::__when(state.outstanding_.fetch_add(1, __std::memory_order_relaxed) != 0,
                                  [&]() noexcept
                                  {
                                    auto& op = state.stop_op_.__construct_from(
                                      ::STDEXEC::connect,
                                      __invoke(static_cast<factory_t&&>(state.factory_),
                                               state.child_op_),
                                      typename State::stop_rcvr_t{&state});
                                    return __facade::__start_nested<stop_op>(op);
                                  });
        }
      }

      // The stop operation finished.
      template <class State>
      static constexpr auto __complete(stop_op, State& state, set_value_t) noexcept
      {
        state.stop_op_.__destroy();
        return algo::release(state);
      }

     private:
      // Drops a participant's reference. The last one sends the stored
      // completion.
      template <class State>
      static constexpr auto release(State& state) noexcept
      {
        return __facade::__when(state.release_ref(),
                                [&]() noexcept { return algo::complete_stored(state); });
      }

      // The participant with the last reference (which has acquired what the
      // others published: see release_ref) sends the stored completion.
      template <class State>
      static constexpr auto complete_stored(State& state) noexcept
      {
        if (state.has_callback_)
        {
          state.deregister_callback();
        }

        // (At run time, complete() says whether it sent a completion. This
        // returns the token of what it can send, as the other handlers do, so
        // that its type can be joined with theirs.)
        using sent_t =
          __mapply_q<__facade::__effects, typename State::storage_t::completion_signatures>;
        if constexpr (!State::walking)
        {
          (void) std::move(state.storage_).complete(state.__rcvr_);
        }
        return sent_t();
      }
    };
  }  // namespace detail::stopped_by

  //! @brief A sender adaptor that lets an asynchronous operation be stopped,
  //!        in response to a stop request, by a second asynchronous
  //!        operation.
  //!
  //! @c stopped_by adds stop support to an operation that is already running
  //! and cannot watch a stop token itself. This is most often an operation
  //! wrapped from a C-style API (see @ref started_by_t) whose cancellation
  //! primitive is a separate call that names the operation by its closure
  //! pointer. Handling a stop request correctly for such an operation is
  //! intricate: the request can race with the start of the operation and with
  //! its completion, and no machinery is wanted at all if the receiver's stop
  //! token can never be triggered. @c stopped_by does all of that once, so
  //! that a wrapper need only say how to ask the underlying API to stop.
  //!
  //! @code{.cpp}
  //! auto s1 = exec::stopped_by(sndr, factory);
  //! auto s2 = exec::stopped_by(sndr, factory, classifier);
  //! auto s3 = sndr | exec::stopped_by(factory);
  //! auto s4 = sndr | exec::stopped_by(factory, classifier);
  //! @endcode
  //!
  //! **The arguments.**
  //!
  //! @c sndr is the *main operation*: the sender to which stop support is
  //! added.
  //!
  //! @c factory is the *stop factory*. When a stop request arrives, it is
  //! invoked as an rvalue with an lvalue reference to the operation state of
  //! the main operation, and returns a sender: the *stop operation*, whose job
  //! is to make the main operation end soon. Because the stop factory is given
  //! the operation state, it can use the operation state's address as the
  //! closure pointer that identifies the operation to a C-style API. The stop
  //! operation is connected and started at most once, on the thread that
  //! requests stop, or, if stop had already been requested, from within the
  //! start of the operation.
  //!
  //! @c classifier, if present, is a predicate that tells @c stopped_by which
  //! completions of the main operation mean "I was stopped". A C-style API
  //! usually reports cancellation as an error (say, @c ECANCELED), and a
  //! faithful wrapper of it, such as one made with @c started_by, passes that
  //! error along. The classifier is where it is translated to
  //! @c set_stopped. See below.
  //!
  //! **How the operation runs.**
  //!
  //! Connecting a @c stopped_by sender connects @c sndr at once. Starting the
  //! operation then
  //!
  //! 1. starts the main operation, and
  //! 2. registers a stop callback with the stop token of the receiver's
  //!    environment.
  //!
  //! The order matters. If the callback were registered first and stop had
  //! already been requested, it would run inline, and the stop factory would
  //! be asked to stop an operation that has not started.
  //!
  //! If stop is requested, the callback invokes the stop factory, connects the
  //! sender it returns, and starts it. The operation completes only once
  //! every part that can still complete it is done: starting the operation
  //! (which is not finished until the callback is registered), the main
  //! operation, and, if there is one, the stop operation. These parts are
  //! counted, much as @c when_all counts its children. The last part to finish
  //! sends the main operation's completion to the receiver. The state of the
  //! stop operation is destroyed as soon as the stop operation completes, and
  //! the stop callback is destroyed before the operation completes.
  //!
  //! Usually no stop is requested, and no other part is outstanding when the
  //! main operation completes. The completion is then forwarded to the
  //! receiver directly, without being stored. Only a completion that has to
  //! wait for another part is stored, in an
  //! @c exec::storage_for_completion_signatures, and sent later. To be stored,
  //! the arguments of a completion must be decay-copyable.
  //!
  //! **The stop operation cannot fail.**
  //!
  //! The stop factory must be @c noexcept, the stop operation must be nothrow
  //! connectable, and it must complete with exactly <tt>set_value_t()</tt>.
  //! There is nothing sensible @c stopped_by could do with a failure.
  //! Completing the operation at once would let the state of the main
  //! operation be destroyed while the main operation is still running, and
  //! waiting for the main operation to finish gets no closer to stopping it.
  //! A stop operation that can fail, such as an asynchronous cancellation that
  //! can report an error, must handle its own failure (for example, by
  //! ignoring a cancellation that finds nothing to cancel).
  //!
  //! Likewise, the stop operation cannot suppress the completion of the main
  //! operation: that completes exactly once, as any asynchronous operation
  //! does. If the underlying API can only suppress an operation's completion,
  //! the stop operation must arrange for the main operation to complete
  //! through an interface that the two share.
  //!
  //! **Stop requests are not cancellation.**
  //!
  //! A stop request says that a degraded success, @c set_stopped, is
  //! acceptable and that the operation should end soon. It does not say that
  //! the operation must fail. @c stopped_by therefore never replaces a
  //! completion of the main operation merely because stop was requested. If
  //! the main operation completes with a value anyway, the value is sent: it
  //! may own a resource (an open file, an allocation) that the receiver is
  //! responsible for.
  //!
  //! **The classifier.**
  //!
  //! If there is a classifier, then for every completion <tt>Tag(Args...)</tt>
  //! of the main operation other than <tt>set_stopped_t()</tt>, it is invoked
  //! as an rvalue with @c Tag() and the arguments, each as an lvalue reference
  //! to @c const. It must be @c noexcept and must return something convertible
  //! to @c bool. If it returns @c true, the completion is discarded and the
  //! operation completes with <tt>set_stopped()</tt>.
  //!
  //! The classifier is invoked for every such completion, whether or not stop
  //! has been requested. Telling the two apart would require ordering the
  //! completion with the stop request, which costs more than calling a
  //! predicate, and it would not make classification safer: a completion that
  //! the classifier mistakes for a stop can be mistaken just as well after a
  //! stop request. The classifier should accept only completions that can be
  //! due to nothing but a stop request.
  //!
  //! @code{.cpp}
  //! struct classifier
  //! {
  //!   bool operator()(stdexec::set_value_t, auto const &...) && noexcept
  //!   {
  //!     return false;
  //!   }
  //!
  //!   bool operator()(stdexec::set_error_t, int status) && noexcept
  //!   {
  //!     return status == ECANCELED;
  //!   }
  //! };
  //! @endcode
  //!
  //! **Completion signatures.**
  //!
  //! The completion signatures of the @c stopped_by sender are those of
  //! @c sndr, plus <tt>set_stopped_t()</tt> if there is a classifier. Without
  //! a classifier, @c stopped_by sends @c set_stopped only if @c sndr does.
  //!
  //! If the stop token of the receiver's environment is an unstoppable token,
  //! so that no stop request can come, then <tt>stopped_by(sndr, ...)</tt>
  //! behaves as @c sndr: @c sndr is connected directly to the receiver, with
  //! no stop callback, no counting, no stored completion, no classifier call,
  //! and nothing added to the completion signatures.
  //!
  //! **Ill-formed uses.**
  //!
  //! Connecting the sender, or asking for its completion signatures, is
  //! ill-formed, with a diagnostic that says why, if
  //!
  //! - the stop factory is not nothrow invocable with an lvalue reference to
  //!   the operation state of the main operation;
  //! - the sender that it returns does not complete with exactly
  //!   <tt>set_value_t()</tt> in the receiver's environment, or is not
  //!   nothrow connectable;
  //! - the classifier is not nothrow invocable as above for some completion of
  //!   @c sndr; or
  //! - the completions of @c sndr cannot be stored (see
  //!   @c exec::storage_for_completion_signatures).
  //!
  //! **Example.**
  //!
  //! Adding stop support to an operation wrapped with @c started_by. The
  //! C-style API can cancel a single operation, identified by its closure
  //! pointer, and the canceled operation reports the status @c ECANCELED:
  //!
  //! @code{.cpp}
  //! #include <exec/started_by.hpp>
  //! #include <exec/stopped_by.hpp>
  //! #include <stdexec/execution.hpp>
  //! #include <cerrno>
  //! #include <memory>
  //! #include <utility>
  //!
  //! // The C-style API: both functions name the operation by `arg`.
  //! using read_callback = void (*)(void* arg, int status, int bytes);
  //! void async_read(int fd, read_callback done, void* arg);
  //! void async_read_cancel(void* arg); // `done` then runs with ECANCELED
  //!
  //! struct classifier
  //! {
  //!   bool operator()(stdexec::set_value_t, int) && noexcept
  //!   {
  //!     return false;
  //!   }
  //!
  //!   bool operator()(stdexec::set_error_t, int status) && noexcept
  //!   {
  //!     return status == ECANCELED;
  //!   }
  //! };
  //!
  //! auto read(int fd)
  //! {
  //!   using signatures =
  //!     stdexec::completion_signatures<stdexec::set_value_t(int),
  //!                                    stdexec::set_error_t(int)>;
  //!
  //!   // The operation itself knows nothing about stop requests:
  //!   auto op = exec::started_by<signatures>(
  //!     [fd]<class Op>(Op& op) noexcept
  //!     {
  //!       async_read(
  //!         fd,
  //!         [](void* arg, int status, int bytes) noexcept
  //!         {
  //!           auto& op = *static_cast<Op*>(arg);
  //!           if (status == 0)
  //!             op.complete(stdexec::set_value, std::move(bytes));
  //!           else
  //!             op.complete(stdexec::set_error, std::move(status));
  //!         },
  //!         std::addressof(op));
  //!     });
  //!
  //!   // Stop support. To stop the read, the stop operation cancels it by the
  //!   // same closure pointer. A read that was stopped now completes with
  //!   // set_stopped().
  //!   return exec::stopped_by(
  //!     std::move(op),
  //!     [](auto& op) noexcept
  //!     {
  //!       return stdexec::just()
  //!            | stdexec::then([&op]() noexcept
  //!                            { async_read_cancel(std::addressof(op)); });
  //!     },
  //!     classifier{});
  //! }
  //! @endcode
  //!
  //! @c stopped_by is proposed for standardization in P4390, "stopped_by".
  //!
  //! @see exec::started_by — describe an asynchronous operation by its
  //!                         completion signatures and a function that
  //!                         initiates it
  //! @see exec::storage_for_completion_signatures — where a completion that
  //!                         must wait is kept
  struct stopped_by_t
  {
    //! @brief Add stop support, with a classifier, to the sender @c sndr.
    //!
    //! @tparam Sender     A sender type.
    //! @tparam Factory    A decay-copyable type of the stop factory.
    //! @tparam Classifier A decay-copyable type of the classifier.
    //!
    //! @param sndr       The main operation.
    //! @param factory    The stop factory. A decayed copy is stored in the
    //!                   sender and, when a stop request arrives, invoked as an
    //!                   rvalue with an lvalue reference to the operation state
    //!                   of the main operation.
    //! @param classifier The classifier. A decayed copy is stored in the
    //!                   sender and invoked as an rvalue, once, for the
    //!                   completion of the main operation.
    //!
    //! @returns A sender that completes as @c sndr does, except that a
    //!          completion for which @c classifier returns @c true is sent as
    //!          <tt>set_stopped()</tt>. If the receiver's stop token is
    //!          unstoppable, it is @c sndr. See @ref stopped_by_t.
    //!
    //! @pre @c factory must be @c noexcept invocable with an lvalue reference
    //!      to the operation state of @c sndr, and return a sender that is
    //!      nothrow connectable and completes with exactly
    //!      <tt>set_value_t()</tt>.
    //! @pre @c classifier must be nothrow invocable as an rvalue for each
    //!      completion of @c sndr, as described in @ref stopped_by_t.
    template <::STDEXEC::sender          Sender,
              ::STDEXEC::__movable_value Factory,
              ::STDEXEC::__movable_value Classifier>
    [[nodiscard]]
    constexpr auto operator()(Sender&& sndr, Factory&& factory, Classifier&& classifier) const
      noexcept(::STDEXEC::__nothrow_decay_copyable<Sender, Factory, Classifier>)
        -> ::STDEXEC::__well_formed_sender auto
    {
      using data_t =
        detail::stopped_by::data<::STDEXEC::__decay_t<Factory>, ::STDEXEC::__decay_t<Classifier>>;
      return ::STDEXEC::__facade::__sender{
        stopped_by_t(),
        data_t{static_cast<Factory&&>(factory), static_cast<Classifier&&>(classifier)},
        static_cast<Sender&&>(sndr)
      };
    }

    //! @brief Add stop support to the sender @c sndr, with no classifier.
    //!
    //! Equivalent to
    //! <tt>stopped_by(sndr, factory, <i>no-classifier</i>{})</tt>: the
    //! completions of the result are those of @c sndr, and none is sent as
    //! <tt>set_stopped()</tt> unless @c sndr sends it.
    //!
    //! @param sndr    The main operation.
    //! @param factory The stop factory. See @ref stopped_by_t.
    //!
    //! @returns A sender that completes as @c sndr does, and in which a stop
    //!          request is acted on by the sender that @c factory returns. If
    //!          the receiver's stop token is unstoppable, it is @c sndr.
    template <::STDEXEC::sender Sender, ::STDEXEC::__movable_value Factory>
    [[nodiscard]]
    constexpr auto operator()(Sender&& sndr, Factory&& factory) const
      noexcept(::STDEXEC::__nothrow_decay_copyable<Sender, Factory>)
        -> ::STDEXEC::__well_formed_sender auto
    {
      return (*this)(static_cast<Sender&&>(sndr),
                     static_cast<Factory&&>(factory),
                     detail::stopped_by::no_classifier{});
    }

    //! @brief Make a pipeable closure that adds stop support, with no
    //!        classifier, to a sender.
    //!
    //! <tt>sndr | stopped_by(factory)</tt> is <tt>stopped_by(sndr,
    //! factory)</tt>.
    //!
    //! @param factory The stop factory. See @ref stopped_by_t.
    template <::STDEXEC::__movable_value Factory>
    [[nodiscard]]
    constexpr auto
    operator()(Factory&& factory) const noexcept(::STDEXEC::__nothrow_decay_copyable<Factory>)
    {
      return ::STDEXEC::__closure(*this, static_cast<Factory&&>(factory));
    }

    //! @brief Make a pipeable closure that adds stop support, with a
    //!        classifier, to a sender.
    //!
    //! <tt>sndr | stopped_by(factory, classifier)</tt> is
    //! <tt>stopped_by(sndr, factory, classifier)</tt>. (This overload does not
    //! participate if @c factory is a sender: that is the form that takes the
    //! main operation.)
    //!
    //! @param factory    The stop factory. See @ref stopped_by_t.
    //! @param classifier The classifier. See @ref stopped_by_t.
    template <::STDEXEC::__movable_value Factory, ::STDEXEC::__movable_value Classifier>
      requires(!::STDEXEC::sender<std::remove_cvref_t<Factory>>)
    [[nodiscard]]
    constexpr auto operator()(Factory&& factory, Classifier&& classifier) const
      noexcept(::STDEXEC::__nothrow_decay_copyable<Factory, Classifier>)
    {
      return ::STDEXEC::__closure(*this,
                                  static_cast<Factory&&>(factory),
                                  static_cast<Classifier&&>(classifier));
    }
  };

  //! @brief The customization point object for the @c stopped_by sender
  //!        adaptor.
  //!
  //! See @ref stopped_by_t for the full description, the completion
  //! signatures, the requirements on the stop factory and the classifier, and
  //! a usage example.
  //!
  //! @hideinitializer
  inline constexpr stopped_by_t stopped_by{};
}  // namespace experimental::execution

namespace exec = experimental::execution;

// NOLINTNEXTLINE(bugprone-std-namespace-modification, modernize-concat-nested-namespaces)
namespace STDEXEC
{
  template <>
  struct __facade::__algorithm<exec::stopped_by_t> : exec::detail::stopped_by::algo
  {};
}  // namespace STDEXEC

#include "../stdexec/__detail/__epilogue.hpp"
